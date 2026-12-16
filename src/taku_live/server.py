"""Loopback service. Physics, OpenGL rendering, and HTTP have separate owners."""

import atexit
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import mujoco as mj
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from .orchestration import Command, Goal, Orchestrator, Switch
from .planner import PlanningError
from .runtime import SKILLS, Rejected, Request, Runtime
from .scene import CAMERAS, compile_scene
from .servo import servo_view
from .sim import DT

PUBLIC = Path(__file__).with_name("dashboard")


def jpeg(rgb):
    output = BytesIO()
    Image.fromarray(rgb).save(output, "JPEG", quality=86)
    return output.getvalue()


def preview_setup(movable=False):
    """The preview process owns its own GL context and never drives physics."""
    global _preview
    model = compile_scene(movable=movable)
    renderer = mj.Renderer(model, height=540, width=960)
    _preview = (model, mj.MjData(model), renderer)
    atexit.register(renderer.close)


def preview(views, qpos, stamp, mocap_pos):
    model, data, renderer = _preview
    data.qpos[:] = qpos
    data.mocap_pos[:] = mocap_pos
    data.time = stamp
    mj.mj_forward(model, data)
    result = {}
    for camera in views:
        if camera == "servo":
            image = servo_view(renderer, data)
        else:
            renderer.update_scene(data, camera=camera)
            image = renderer.render()
        result[camera] = (jpeg(image), stamp)
    return result


def servo_loop(rt, frames, server_thread, stop, pool):
    """Capture immediately before each policy tick. Queue at most one preview."""
    deadline = next_preview = monotonic()
    pending = None
    while not stop.is_set() and server_thread.is_alive():
        rt.capture_if_needed()
        if rt.active and frames.views.get("servo", 0) > monotonic():
            # Display the exact sensor frame when tracking, even on slower hardware.
            with rt.lock:
                if rt.active and rt.active.policy.rgb is not None:
                    frames.latest["servo"] = (jpeg(rt.active.policy.rgb), rt.world.d.time)
        rt.tick()
        if pending is not None and pending.done():
            for name, frame in pending.result().items():
                if name not in frames.latest or frame[1] >= frames.latest[name][1]:
                    frames.latest[name] = frame
            pending = None
        now = monotonic()
        if pending is None and now >= next_preview:
            views = [
                name
                for name, until in tuple(frames.views.items())
                if until > now and (name != "servo" or not rt.active)
            ]
            if views:
                pending = pool.submit(preview, views, *rt.snapshot())
            next_preview = now + 0.05
        deadline = max(deadline + DT, monotonic() - 0.05)
        stop.wait(max(0, deadline - monotonic()))


class Frames:
    def __init__(self):
        self.latest = {}
        self.views = {}

    def fresh_table(self, stamp):
        deadline = monotonic() + 3
        self.views["table"] = deadline
        while monotonic() < deadline:
            latest = self.latest.get("table")
            if latest and latest[1] >= stamp:
                return latest[0]
            sleep(0.02)
        raise PlanningError("CAMERA_TIMEOUT")

    def render(self, rt, renderer, data):
        for camera, until in tuple(self.views.items()):
            if until < monotonic():
                continue
            qpos, stamp, mocap_pos = rt.snapshot()
            data.mocap_pos[:] = mocap_pos
            data.qpos[:] = qpos
            data.time = stamp
            mj.mj_forward(rt.world.m, data)
            renderer.update_scene(data, camera=camera)
            self.latest[camera] = (jpeg(renderer.render()), stamp)


def secure_loopback(app, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    if port == 80:
        hosts.update(["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_only(request: HttpRequest, call_next):
        host = request.headers.get("host")
        origin = request.headers.get("origin")
        if host not in hosts or (origin and origin != f"http://{host}"):
            return Response(status_code=403)
        if request.method == "POST" and request.headers.get("x-taku") != "dashboard":
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


def app_for(rt, frames, port=8000, developer=False, control=None):
    control = control or Orchestrator(rt)
    app = FastAPI(title="Taku Live", docs_url=None, redoc_url=None)
    secure_loopback(app, port)

    @app.exception_handler(Rejected)
    async def rejected(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    async def dashboard():
        return FileResponse(PUBLIC / "index.html")

    @app.get("/state")
    def state():
        with rt.lock:
            return {**rt.state(), "developer": developer, "controller": control.state()}

    @app.post("/controller")
    def switch(command: Switch):
        return control.switch(command)

    @app.post("/mission", status_code=202)
    def start(command: Goal):
        return control.start(command)

    @app.post("/mission/stop")
    def stop(command: Command):
        return control.stop(command)

    @app.get("/skills")
    def skills():
        return {"skills": SKILLS, "arm": "right", "timeout_s": 9, "backend": rt.backend}

    @app.post("/skills", status_code=202)
    def submit(req: Request):
        return control.manual(req)

    @app.post("/cancel/{execution_id}")
    def cancel(execution_id: str):
        return control.cancel(execution_id)

    @app.get("/camera/{camera}")
    async def image(camera: str):
        if camera not in CAMERAS:
            raise HTTPException(404, "Unknown camera")
        frames.views[camera] = monotonic() + 1.0
        if camera not in frames.latest:
            return Response(status_code=204)
        data, stamp = frames.latest[camera]
        return Response(data, media_type="image/jpeg", headers={"X-Sim-Time": str(stamp)})

    if developer:

        @app.post("/perturb/{obj}")
        def perturb(obj: str):
            rt.perturb(obj)
            return {"status": "INTERFERENCE"}

    @app.get("/static/{asset}")
    async def static_asset(asset: str):
        # Windows registry MIME associations can map JavaScript to text/plain.
        types = {"app.js": "text/javascript", "style.css": "text/css", "mark.svg": "image/svg+xml"}
        if asset not in types:
            raise HTTPException(404, "Unknown asset")
        return FileResponse(PUBLIC / asset, media_type=types[asset])

    return app


def serve(rt: Runtime, port=8000, developer=False, stop_event=None, control=None):
    frames = Frames()
    control = control or Orchestrator(rt)
    app = app_for(rt, frames, port, developer, control)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
    )
    stop = stop_event or Event()
    errors = []

    def physics():
        deadline = monotonic()
        try:
            while not stop.is_set():
                rt.tick()
                deadline = max(deadline + DT, monotonic() - 0.05)
                stop.wait(max(0, deadline - monotonic()))
        except Exception as exc:  # noqa: BLE001 - re-raised on the main thread
            errors.append(exc)
            stop.set()

    # Keep the OpenGL context on the main thread for macOS.
    with ExitStack() as stack:
        workers = [Thread(target=server.run, daemon=True)]
        if rt.encoder:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=get_context("spawn"),
                    initializer=preview_setup,
                    initargs=(rt.moving_trays,),
                )
            )
            stack.callback(rt.close)
        else:
            data = mj.MjData(rt.world.m)
            renderer = stack.enter_context(mj.Renderer(rt.world.m, height=540, width=960))
            workers.append(Thread(target=physics, daemon=True))
        if control.planner:
            workers.append(Thread(target=control.run, args=(stop, frames.fresh_table), daemon=True))
        for worker in workers:
            worker.start()
        try:
            if rt.encoder:
                servo_loop(rt, frames, workers[0], stop, pool)
            else:
                while not stop.is_set() and workers[0].is_alive():
                    start = monotonic()
                    rt.capture_if_needed(renderer)
                    frames.render(rt, renderer, data)
                    stop.wait(max(0, 1 / 20 - (monotonic() - start)))
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.should_exit = True
            control.shutdown()
            for worker in workers:
                worker.join(timeout=3)
        if errors:
            raise errors[0]
        if not server.started:
            raise RuntimeError("Could not start local server. Check the port.")
