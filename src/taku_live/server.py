"""Loopback service. Physics, OpenGL rendering, and HTTP have separate owners."""

from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import mujoco as mj
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from .runtime import SKILLS, Rejected, Request, Runtime
from .scene import CAMERAS
from .sim import DT

PUBLIC = Path(__file__).with_name("dashboard")


class Frames:
    def __init__(self):
        self.latest = {}
        self.views = {}

    def render(self, rt, renderer, data):
        for camera, until in tuple(self.views.items()):
            if until < monotonic():
                continue
            qpos, stamp = rt.snapshot()
            data.qpos[:] = qpos
            data.time = stamp
            mj.mj_forward(rt.world.m, data)
            renderer.update_scene(data, camera=camera)
            output = BytesIO()
            Image.fromarray(renderer.render()).save(output, "JPEG", quality=86)
            self.latest[camera] = (output.getvalue(), stamp)


def app_for(rt, frames, port=8000, developer=False):
    app = FastAPI(title="Taku Live", docs_url=None, redoc_url=None)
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

    @app.exception_handler(Rejected)
    async def rejected(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    async def dashboard():
        return FileResponse(PUBLIC / "index.html")

    @app.get("/state")
    def state():
        return {**rt.state(), "developer": developer}

    @app.get("/skills")
    def skills():
        return {"skills": SKILLS, "arm": "right", "timeout_s": 9, "backend": rt.backend}

    @app.post("/skills", status_code=202)
    def submit(req: Request):
        return rt.submit(req)

    @app.post("/cancel/{execution_id}")
    def cancel(execution_id: str):
        return rt.cancel(execution_id)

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


def serve(rt: Runtime, port=8000, developer=False, stop_event=None):
    frames = Frames()
    app = app_for(rt, frames, port, developer)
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
    data = mj.MjData(rt.world.m)
    with mj.Renderer(rt.world.m, height=540, width=960) as renderer:
        workers = [Thread(target=server.run, daemon=True), Thread(target=physics, daemon=True)]
        for worker in workers:
            worker.start()
        try:
            while not stop.is_set() and workers[0].is_alive():
                start = monotonic()
                frames.render(rt, renderer, data)
                stop.wait(max(0, 1 / 20 - (monotonic() - start)))
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            server.should_exit = True
            for worker in workers:
                worker.join(timeout=3)
            if rt.active:
                rt.cancel(rt.active.id)
        if errors:
            raise errors[0]
        if not server.started:
            raise RuntimeError("Could not start local server. Check the port.")
