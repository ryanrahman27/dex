"""Local dashboard and CLI for the contact bench."""

import json
import logging
from threading import Event, Lock, Thread
from time import monotonic

import mujoco as mj
import uvicorn
from pydantic import BaseModel, ConfigDict, Field

from .instrument import Policy
from .instrument_orders import interpret, label, parse
from .instrument_scene import PROFILES
from .instrument_trials import lab, mission
from .planner import OpenAIPlanner, PlanningError
from .preview import Cancelled, preview_stream
from .server import jpeg
from .workshop_app import app_for
from .workshop_media import view


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str
    seed: int = Field(ge=0, le=2147483647)
    sequence: str = Field(max_length=320)
    prompt: str = Field(default="", max_length=640)
    speed: int = Field(default=2, ge=1, le=4)
    stress: bool = False


def decode(req, planner):
    if req.profile not in PROFILES:
        raise ValueError("Unknown fixture")
    if req.prompt.strip():
        if planner is None:
            raise ValueError("Enable the OpenAI controller for natural language")
        return lambda rgb: interpret(planner, req.prompt, rgb)
    return parse(req.sequence)


class Bench:
    def __init__(self, defaults, planner=None):
        self.defaults = defaults
        self.planner = planner
        self.net = Policy()
        self.lock = Lock()
        self.stop = Event()
        self.info = {"busy": False, "status": "Ready", "plan": [], "count": 0}
        self.image = self.eye = b""
        self.closeup = None

    def photo(self, b, cam):
        name = self.closeup
        if not name:
            self.image = jpeg(view(b, cam))
            return
        # Spectator only. Keep the policy camera and the shared model untouched.
        focus = {"plug": "port", "dial": "dial_plate", "fader": "track"}[name]
        shot = mj.MjvCamera()
        mj.mjv_defaultCamera(shot)
        shot.lookat[:] = b.d.body(focus).xpos
        shot.lookat[2] += 0.035
        if name == "plug":
            shot.lookat[0] -= 0.055
        shot.azimuth = 116 if name == "plug" else 143
        shot.elevation = -39 if name == "plug" else -50
        shot.distance = 0.332
        self.image = jpeg(view(b, cam, shot))

    def prepare(self):
        with lab(self.defaults.profile) as (b, r), mj.Renderer(b.m, 450, 800) as cam:
            b.reset(self.defaults.seed)
            self.eye = jpeg(b.image(r))
            self.photo(b, cam)

    def start(self, req):
        goals = decode(req, self.planner)
        with self.lock:
            if self.info["busy"]:
                raise ValueError("A sequence is running")
            self.stop.clear()
            self.info = {"busy": True, "status": "Setting up", "plan": [], "count": 0}
            Thread(target=self.execute, args=(req, goals), daemon=True).start()

    def execute(self, req, goals):
        def update(**data):
            with self.lock:
                self.info.update(data)

        def check():
            if self.stop.is_set():
                raise Cancelled

        status = "Simulation error"
        try:
            with lab(req.profile) as env, preview_stream(env[0], self.photo) as show:
                epoch = None
                last = 0.0

                def ask(rgb):
                    update(status="Planning with " + self.planner.model)
                    self.eye = jpeg(rgb)
                    show()
                    check()
                    return goals(rgb)

                def event(row, rgb):
                    nonlocal epoch
                    check()
                    if epoch is None:
                        epoch = monotonic()
                    if rgb is not None:
                        self.eye = jpeg(rgb)
                    update(
                        plan=[label(*g) for g in row["plan"]],
                        count=sum(s.get("passed", False) for s in row["steps"]),
                        reading=[s.get("seen") for s in row["steps"]],
                    )
                    show()

                def record(b, actor):
                    nonlocal last
                    check()
                    now = monotonic()
                    self.closeup = None if actor.phase in ("reach", "park") else actor.name
                    if now - last > 0.05:
                        show()
                        last = now
                    if actor.rgb is not None:
                        self.eye = jpeg(actor.rgb)
                    update(
                        status=label(actor.name, actor.target),
                        phase=actor.phase.replace("_", " "),
                        attempt=actor.retry + 1,
                        seconds=round(b.d.time - 0.16, 1),
                        path=[step.kind for step in actor.steps],
                        index=actor.index,
                    )
                    self.stop.wait(max(0, epoch + (b.d.time - 0.16) / req.speed - monotonic()))
                    check()

                row = mission(
                    env,
                    self.net,
                    req.seed,
                    ask if callable(goals) else goals,
                    stress=req.stress,
                    record=record,
                    event=event,
                )
                status = "Complete" if row["success"] else row["failure"]
                event(row, None)
                update(result=row)
                show(wait=True)
        except PlanningError as e:
            status = str(e)
        except Cancelled:
            status = "Stopped"
        except Exception:
            logging.getLogger(__name__).exception("Instrument stopped")
        finally:
            self.closeup = None
            update(busy=False, phase="", status=status)


def run(args):
    if args.serve and args.video:
        raise SystemExit("Use --video on terminal runs")
    if args.prompt and args.controller != "openai":
        raise SystemExit("Use --controller openai for prompts")
    if args.controller == "openai" and not args.serve and not args.prompt:
        raise SystemExit("Provide --prompt or use local control")
    planner = OpenAIPlanner.connect(args.model) if args.controller == "openai" else None
    try:
        req = Order(
            profile=args.profile,
            seed=args.seed,
            sequence=args.sequence,
            prompt=args.prompt or "",
            stress=args.stress,
        )
        order = decode(req, planner)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    if args.serve:
        desk = Bench(req, planner)
        desk.prepare()
        app = app_for(desk, args.port, page="instrument", profiles=PROFILES, request_type=Order)
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)
        return
    from .instrument_media import Film

    film = Film() if args.video else None
    with lab(req.profile) as env:
        try:
            row = mission(
                env,
                Policy(),
                req.seed,
                order,
                stress=req.stress,
                record=film.record if film else None,
            )
        except PlanningError as e:
            raise SystemExit(str(e)) from None
        print(json.dumps(row))
        if film:
            film.write(env[0], row, args.video)
    if not row["success"]:
        raise SystemExit(1)
