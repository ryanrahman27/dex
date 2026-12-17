"""Local visual manipulation lab. Each stream owns a single rendering thread."""

import base64
import json
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread
from typing import Literal

import mujoco as mj
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .arm_media import Film, detail, measure
from .joint_dial import JointTrial
from .joint_policy import Actor
from .joint_scene import Station
from .server import jpeg
from .workshop_media import view


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seed: int = Field(default=1134, ge=0, le=2147483647)
    design: Literal["graphite", "ceramic", "brass", "nickel"] = "graphite"
    start: float | None = Field(default=None, ge=-90, le=90)
    goal: float | None = Field(default=None, ge=-90, le=90)
    kick: bool = False
    noise: float = Field(default=8.0, ge=0, le=30)
    blind: Literal["", "survey", "palm"] = ""

    def make(self, b, frame=None):
        return JointTrial(
            b,
            Actor(),
            self.seed,
            goal=self.goal,
            start=self.start,
            frame=frame,
            noise=self.noise,
            kick=self.kick,
            blind=self.blind,
        )


def encode(rgb):
    return base64.b64encode(jpeg(rgb)).decode()


def simulate(req, send, stop):
    with (
        Station(req.design) as b,
        mj.Renderer(b.m, 408, 600) as main,
        mj.Renderer(b.m, 260, 372) as zoom,
    ):

        def stream(t):
            if stop.is_set():
                raise InterruptedError
            row = measure(t)
            if row["step"] % 2 and t.stage not in ("turn", "hold"):
                return
            row.update(
                view=encode(view(b, main, "cell", shadows=False)),
                close=encode(view(b, zoom, detail(t), shadows=False)),
            )
            if row["step"] == 0:
                row["survey"] = encode(t.eye)
                row["fixture"] = {
                    k: t.row[k]
                    for k in ("lift_mm", "tilt_deg", "view", "overview", "side", "palm_mm")
                }
            row["palm_updates"] = t.row["palm_updates"]
            if t.camera == "palm":
                row["palm"] = encode(t.eye)
            send(row)

        result = req.make(b, stream).run()
        send({"result": result})


def app_for(defaults):
    app = FastAPI()
    lock = Lock()

    @app.get("/", response_class=HTMLResponse)
    def home():
        html = (Path(__file__).parent / "dashboard" / "arm.html").read_text(encoding="utf-8")
        return html.replace("__DEFAULTS__", defaults.model_dump_json())

    @app.post("/run")
    def run_trial(req: Run):
        queue = SimpleQueue()
        stop = Event()

        def worker():
            try:
                with lock:
                    if not stop.is_set():
                        simulate(req, queue.put, stop)
            except InterruptedError:
                pass
            except (ValueError, RuntimeError, OSError, mj.FatalError, FloatingPointError) as exc:
                queue.put({"error": str(exc)})
            finally:
                queue.put(None)

        def rows():
            Thread(target=worker, daemon=True).start()
            try:
                while (message := queue.get()) is not None:
                    yield json.dumps(message, allow_nan=False) + "\n"
            finally:
                stop.set()

        return StreamingResponse(rows(), media_type="application/x-ndjson")

    return app


def run(args):
    req = Run(
        **{key: getattr(args, key) for key in ("design", "seed", "start", "goal", "kick", "noise")}
    )
    if args.serve:
        uvicorn.run(app_for(req), host="127.0.0.1", port=args.port)
        return
    with Station(req.design) as b:
        t = req.make(b)
        if args.video:
            with Film(args.video) as film:
                result = film.clip(b, t, 1)
        else:
            result = t.run()
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
