"""Terminal and single-mission loopback dashboard for the stacking workcell."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace

import mujoco as mj
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .hanoi import PIECES, HanoiNet
from .hanoi_goals import code, configuration, interpret, length, route
from .hanoi_media import Film, preview
from .hanoi_scene import PROFILES, observe
from .hanoi_trials import laboratory, mission
from .planner import OpenAIPlanner, PlanningError
from .server import PUBLIC, jpeg, secure_loopback


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(ge=0, le=2147483647)
    start: str = Field(min_length=1, max_length=3)
    profile: str
    route: str = Field(max_length=32)
    goal: str = Field(default="", max_length=600)
    speed: int = Field(default=2, ge=1, le=4)


def decode(request, planner):
    if request.profile not in PROFILES:
        raise ValueError("Unknown workcell profile")
    start = configuration(request.start)
    if request.goal.strip():
        if not planner:
            raise ValueError("Natural language requires --controller openai")
        return start, lambda rgb: interpret(planner, request.goal, rgb)
    goals = route(request.route)
    if not length(start, goals):
        raise ValueError("Choose a goal different from the start")
    return start, goals


class Cancelled(Exception):
    pass


@contextmanager
def preview_stream(bench, publish):
    """Render copied poses on one GL thread. Never queue a backlog of stale frames."""
    # The model is read-only after episode setup. Physics and preview have separate data.
    view = SimpleNamespace(m=bench.m, d=mj.MjData(bench.m))
    with ThreadPoolExecutor(max_workers=1) as worker:
        camera = worker.submit(mj.Renderer, bench.m, height=450, width=800).result()
        pending = None

        def render(qpos, pads, stamp):
            view.d.qpos[:] = qpos
            view.d.mocap_pos[:] = pads
            view.d.time = stamp
            mj.mj_forward(view.m, view.d)
            publish(view, camera)

        def submit(wait=False):
            nonlocal pending
            if pending is not None:
                if not wait and not pending.done():
                    return
                pending.result()
            d = bench.d
            pending = worker.submit(render, d.qpos.copy(), d.mocap_pos.copy(), d.time)
            if wait:
                pending.result()

        try:
            yield submit
        finally:
            worker.submit(camera.close).result()


class Desk:
    def __init__(self, defaults, planner):
        self.defaults = defaults
        self.planner = planner
        self.net = HanoiNet()
        self.lock = Lock()
        self.cancel = Event()
        self.image = self.eye = b""
        self.info = {"status": "Ready", "busy": False, "verified": 0, "total": 0, "moves": []}

    def snapshot(self, b, cam):
        buf = BytesIO()
        preview(b, cam).save(buf, "JPEG", quality=88)
        self.image = buf.getvalue()

    def initial(self):
        req = self.defaults
        with laboratory(req.profile) as (b, r), mj.Renderer(b.m, height=450, width=800) as cam:
            b.reset(req.seed, configuration(req.start))
            rgb = observe(r, b.d)
            self.eye = jpeg(rgb)
            try:
                self.info["observed"] = code(self.net.board(rgb)[0])
            except ValueError:
                self.info["status"] = "Board unclear. Try a different seed."
            self.snapshot(b, cam)

    def start(self, req):
        start, goals = decode(req, self.planner)
        with self.lock:
            if self.info["busy"]:
                raise RuntimeError("There is an active episode")
            self.cancel.clear()
            self.info = {
                "status": "Setting up",
                "busy": True,
                "verified": 0,
                "total": 0,
                "moves": [],
            }
            Thread(target=self.execute, args=(req, start, goals), daemon=True).start()

    def execute(self, req, start, goals):
        def update(**fields):
            with self.lock:
                self.info.update(fields)

        def check():
            if self.cancel.is_set():
                raise Cancelled

        status = "Simulation error"
        try:
            with (
                laboratory(req.profile) as lab,
                preview_stream(lab[0], self.snapshot) as show,
            ):
                b, _ = lab
                check()

                def ask(rgb):
                    self.eye = jpeg(rgb)
                    show()
                    update(status="Reading instruction")
                    check()
                    result = goals(rgb)
                    check()
                    if not length(start, result):
                        raise PlanningError("ALREADY_AT_GOAL")
                    return result

                active = None
                deadline = last = 0.0

                def board(row, rgb):
                    nonlocal active, deadline, last
                    check()
                    active = row
                    self.eye = jpeg(rgb)
                    show()
                    update(
                        observed=code(self.net.board(rgb)[0]),
                        total=2 * length(start, row["goals"]),
                        route=[code(v) for v in row["goals"]],
                        verified=2 * len(row["moves"]),
                        moves=[f"{m['piece']}  {m['from']} → {m['to']}" for m in row["moves"]],
                    )
                    deadline = monotonic() - b.d.time / req.speed
                    last = 0.0

                def frame(b, actor):
                    nonlocal last
                    check()
                    if actor.rgb is not None:
                        self.eye = jpeg(actor.rgb)
                    now = monotonic()
                    if now - last >= 0.065:
                        show()
                        last = now
                    m = active["moves"][-1]
                    update(
                        status=f"{actor.skill.title()} {PIECES[actor.piece]} · {m['from']} → {m['to']}",
                        verified=2 * (len(active["moves"]) - 1) + len(m["calls"]),
                        time=round(b.d.time - 0.14, 1),
                    )
                    self.cancel.wait(max(0, deadline + b.d.time / req.speed - monotonic()))
                    check()

                row = mission(
                    lab,
                    self.net,
                    req.seed,
                    start,
                    ask if callable(goals) else goals,
                    record=frame,
                    observe_board=board,
                )
                status = "Complete" if row["success"] else row["failure"]
                show(wait=True)
        except Cancelled:
            status = "Stopped"
        except PlanningError as exc:
            status = str(exc)
        except Exception:
            import logging

            logging.getLogger(__name__).exception("Stacking simulation stopped")
        finally:
            update(status=status, busy=False)


def app_for(desk, port):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    secure_loopback(app, port)

    @app.get("/")
    def index():
        return FileResponse(PUBLIC / "hanoi.html")

    @app.get("/hanoi.js")
    def script():
        return FileResponse(PUBLIC / "hanoi.js", media_type="text/javascript")

    @app.get("/hanoi.css")
    def style():
        return FileResponse(PUBLIC / "hanoi.css", media_type="text/css")

    @app.get("/config")
    def config():
        return {
            "defaults": desk.defaults.model_dump(),
            "profiles": list(PROFILES),
            "model": desk.planner.model if desk.planner else None,
        }

    @app.get("/state")
    def state():
        with desk.lock:
            return desk.info.copy()

    @app.get("/view")
    def view(eye: bool = False):
        return Response(desk.eye if eye else desk.image, media_type="image/jpeg")

    @app.post("/start")
    def start(req: Request):
        try:
            desk.start(req)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True}

    @app.post("/stop")
    def stop():
        desk.cancel.set()
        return {"ok": True}

    return app


def run(args):
    if args.serve and args.video:
        raise SystemExit("Use --video for a terminal mission")
    if args.goal and args.controller != "openai":
        raise SystemExit("Add --controller openai to enable paid prompt planning")
    if not args.serve and args.controller == "openai" and not args.goal:
        raise SystemExit("Supply --goal with --controller openai")
    planner = OpenAIPlanner.connect(args.model) if args.controller == "openai" else None
    try:
        req = Request(
            start=args.start.upper(),
            route=args.route.upper(),
            seed=args.seed,
            profile=args.profile,
            goal=args.goal or "",
        )
        start, goals = decode(req, planner)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.serve:
        desk = Desk(req, planner)
        desk.initial()
        uvicorn.run(
            app_for(desk, args.port),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
            proxy_headers=False,
        )
        return
    film = Film() if args.video else None
    with laboratory(req.profile) as lab:
        try:
            row = mission(
                lab, HanoiNet(), req.seed, start, goals, record=film.record if film else None
            )
        except PlanningError as exc:
            raise SystemExit(str(exc)) from None
        print(json.dumps(row))
        if not row["success"]:
            raise SystemExit(1)
        if not row["moves"]:
            raise SystemExit("Already at the requested goal")
        if film:
            film.write(lab[0], row, args.video)
