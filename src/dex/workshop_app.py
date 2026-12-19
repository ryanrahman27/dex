"""Single-episode workshop with local or language-scheduled control."""

import json
import logging
from threading import Event, Lock, Thread
from time import monotonic

import mujoco as mj
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .planner import OpenAIPlanner, PlanningError
from .preview import Cancelled, preview_stream
from .server import PUBLIC, jpeg, secure_loopback
from .workshop import PHASES, Policy
from .workshop_language import interpret
from .workshop_media import Film, view
from .workshop_orders import installed, layout, plan
from .workshop_scene import PROFILES, observe
from .workshop_trials import laboratory, mission


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str
    seed: int = Field(ge=0, le=2147483647)
    start: str = Field(min_length=3, max_length=3)
    goal: str = Field(min_length=3, max_length=3)
    prompt: str = Field(max_length=640, default="")
    speed: int = Field(default=2, ge=1, le=4)


def decode(req, planner):
    if req.profile not in PROFILES:
        raise ValueError("Unknown scene")
    start = layout(req.start)
    if req.prompt.strip():
        if not planner:
            raise ValueError("Enable the OpenAI controller to use a prompt")
        return start, lambda rgb: interpret(planner, req.prompt, rgb)
    return start, plan(start, req.goal)


class Desk:
    def __init__(self, defaults, planner=None):
        self.defaults = defaults
        self.planner = planner
        self.net = Policy()
        self.lock = Lock()
        self.stop = Event()
        self.image = self.eye = b""
        self.info = {"busy": False, "status": "Ready", "count": 0, "plan": []}

    def photo(self, b, cam):
        self.image = jpeg(view(b, cam))

    def prepare(self):
        with (
            laboratory(self.defaults.profile) as (b, r),
            mj.Renderer(b.m, height=450, width=800) as cam,
        ):
            b.reset(self.defaults.seed, installed=installed(self.defaults.start))
            self.eye = jpeg(observe(r, b.d))
            self.photo(b, cam)

    def start(self, req):
        start, order = decode(req, self.planner)
        with self.lock:
            if self.info["busy"]:
                raise ValueError("A mission is running")
            self.stop.clear()
            self.info = {
                "busy": True,
                "status": "Setting up",
                "plan": [],
                "count": 0,
                "source": self.planner.model if callable(order) else "Local planner",
            }
            Thread(target=self.execute, args=(req, start, order), daemon=True).start()

    def execute(self, req, start, order):
        def update(**fields):
            with self.lock:
                self.info.update(fields)

        def check():
            if self.stop.is_set():
                raise Cancelled

        status = "Simulation error"
        try:
            with laboratory(req.profile) as lab, preview_stream(lab[0], self.photo) as show:
                check()

                def ask(rgb):
                    update(status="Planning with " + self.planner.model)
                    self.eye = jpeg(rgb)
                    show()
                    check()
                    result = order(rgb)
                    check()
                    return result

                epoch = None
                previous = 0.0

                def event(row, rgb):
                    nonlocal epoch
                    check()
                    if rgb is not None:
                        self.eye = jpeg(rgb)
                    if epoch is None:
                        epoch = monotonic() - 0.18 / req.speed
                    update(plan=row["plan"], count=len(row["steps"]), goal=row["goal"])
                    show()

                def record(b, actor):
                    nonlocal previous
                    check()
                    if actor.rgb is not None:
                        self.eye = jpeg(actor.rgb)
                    now = monotonic()
                    if now - previous > 0.055:
                        show()
                        previous = now
                    update(
                        status=actor.action.replace("_", " ").capitalize(),
                        phase=PHASES[actor.phase],
                        seconds=round(b.d.time - 0.18, 1),
                    )
                    self.stop.wait(max(0, epoch + b.d.time / req.speed - monotonic()))
                    check()

                row = mission(
                    lab,
                    self.net,
                    req.seed,
                    start,
                    ask if callable(order) else order,
                    record=record,
                    event=event,
                )
                status = "Complete" if row["success"] else row["failure"]
                show(wait=True)
        except PlanningError as exc:
            status = str(exc)
        except Cancelled:
            status = "Stopped"
        except Exception:
            logging.getLogger(__name__).exception("Workshop stopped")
        finally:
            update(busy=False, status=status, phase="")


def app_for(desk, port, *, page="workshop", profiles=PROFILES, request_type=Request):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    secure_loopback(app, port)

    @app.get("/")
    def index():
        return FileResponse(PUBLIC / (page + ".html"))

    @app.get("/workshop.css")
    def css():
        return FileResponse(PUBLIC / "workshop.css", media_type="text/css")

    @app.get("/" + page + ".js")
    def script():
        return FileResponse(PUBLIC / (page + ".js"), media_type="text/javascript")

    @app.get("/config")
    def config():
        return {
            "model": desk.planner.model if desk.planner else None,
            "profiles": list(profiles),
            "defaults": desk.defaults.model_dump(),
        }

    @app.get("/state")
    def state():
        with desk.lock:
            return desk.info.copy()

    @app.get("/view")
    def image(eye: bool = False):
        return Response(desk.eye if eye else desk.image, media_type="image/jpeg")

    @app.post("/start")
    def start(req: request_type):
        try:
            desk.start(req)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"ok": True}

    @app.post("/stop")
    def stop():
        desk.stop.set()
        return {"ok": True}

    return app


def run(args):
    if args.serve and args.video:
        raise SystemExit("Use --video on a terminal run")
    if args.prompt and args.controller != "openai":
        raise SystemExit("Use --controller openai for paid prompts")
    if args.controller == "openai" and not args.serve and not args.prompt:
        raise SystemExit("Provide a --prompt or use local planning")
    planner = OpenAIPlanner.connect(args.model) if args.controller == "openai" else None
    try:
        req = Request(
            profile=args.profile,
            seed=args.seed,
            start=layout(args.start),
            goal=layout(args.goal),
            prompt=args.prompt or "",
        )
        start, order = decode(req, planner)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.serve:
        desk = Desk(req, planner)
        desk.prepare()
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
                lab, Policy(), req.seed, start, order, record=film.record if film else None
            )
        except PlanningError as exc:
            raise SystemExit(str(exc)) from None
        print(json.dumps(row), flush=True)
        if not row["success"]:
            raise SystemExit(1)
        if film:
            film.write(lab[0], row, args.video)
