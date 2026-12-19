"""Loopback viewer for complete measured MuJoCo 4 dial trajectories."""

import base64
import json
from pathlib import Path
from threading import Lock

import mujoco as mj
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .rotary_scene import DESIGNS, rollout
from .server import jpeg


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    design: str = "graphite"
    start: float = Field(default=-32.0, ge=-90, le=90)
    goal: float = Field(default=41.0, ge=-90, le=90)
    noise: int = Field(default=6, ge=0, le=32)
    seed: int = Field(default=42, ge=0, le=2147483647)
    kick: bool = False
    blind: bool = False
    shift: bool = False
    locate: bool = False

    @field_validator("design")
    @classmethod
    def known(cls, value):
        if value not in DESIGNS:
            raise ValueError("Unknown selector")
        return value


def record(req):
    frames = []
    cam = None

    def save(m, d, rgb, t, angle, gap):
        nonlocal cam
        if cam is None:
            cam = mj.Renderer(m, 432, 648)
        cam.update_scene(d, camera="view")
        frames.append(
            {
                "view": base64.b64encode(jpeg(cam.render())).decode(),
                "eye": base64.b64encode(jpeg(rgb)).decode(),
                "estimate": round(angle, 2) if t < 42 else None,
                "actual": round(float(np.rad2deg(d.qpos[3])), 2),
                "width": round(2000 * float(gap), 1),
                "yaw": round(float(np.rad2deg(d.ctrl[0])), 1),
                "inward": round(float(d.ctrl[2] * 1000), 1),
            }
        )

    try:
        result = rollout(
            req.design,
            req.start,
            req.goal,
            req.noise,
            req.seed,
            save,
            req.blind,
            7.5 if req.kick else 0.0,
            req.shift,
            req.locate,
        )
    finally:
        if cam is not None:
            cam.close()
    return {"frames": frames, "result": result}


def app_for(defaults):
    app = FastAPI()
    lock = Lock()

    @app.get("/", response_class=HTMLResponse)
    def home():
        page = (Path(__file__).parent / "dashboard" / "rotary.html").read_text(encoding="utf8")
        return page.replace("__DEFAULTS__", defaults.model_dump_json())

    @app.post("/rollout")
    def simulate(req: Request):
        with lock:
            return record(req)

    return app


def run(args):
    req = Request(
        design=args.design,
        start=args.start,
        goal=args.goal,
        noise=args.noise,
        kick=args.kick,
        shift=args.shift,
        locate=args.locate,
        seed=args.seed,
    )
    if args.serve:
        uvicorn.run(app_for(req), host="127.0.0.1", port=args.port)
    else:
        result = rollout(
            req.design,
            req.start,
            req.goal,
            req.noise,
            req.seed,
            kick=7.5 if req.kick else 0.0,
            shift=req.shift,
            locate=req.locate,
        )
        print(json.dumps(result, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
