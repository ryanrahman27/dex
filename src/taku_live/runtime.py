"""Serialized skill lifecycle shared by desktop, API, scripted runs and grading."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

import mujoco as mj
from pydantic import BaseModel, ConfigDict, Field

from .policy import Motion, load_policy
from .scene import BINS, COLORS
from .sim import World

BUNDLED = Path(__file__).with_name("checkpoints")
SKILLS = {"pick": list(COLORS), "place": list(BINS)}


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    request_id: str = Field(pattern="^[a-zA-Z0-9_-]{1,80}$")
    expected_scene_revision: int = Field(ge=0)
    skill: str = Field(max_length=16)
    target: str = Field(max_length=16)


class Rejected(Exception):
    pass


@dataclass
class Active:
    id: str
    request: Request
    policy: Motion
    ticks: int = 0


class Runtime:
    def __init__(self, seed=42, checkpoints=BUNDLED, world=None, recorder=None):
        self.lock = RLock()
        self.world = world if world is not None else World(seed)
        self.params = {
            s: load_policy(Path(checkpoints) / f"{s}.json" if checkpoints else None, s)
            for s in SKILLS
        }
        self.backend = "cem" if checkpoints else "classical"
        self.revision = 0
        self.active = None
        self.history = deque(maxlen=100)
        self.cache = OrderedDict()
        self.recorder = recorder
        self.steps = 0
        if recorder:
            recorder.start(self)
        self.emit("READY")

    def emit(self, status, reason=None, req=None, execution_id=None, **extra):
        w = self.world
        event = {
            "status": status,
            "reason": reason,
            "sim_time": round(w.d.time, 5),
            "wall_ns": monotonic_ns(),
            "execution_id": execution_id,
            "backend": self.backend,
            "revision": self.revision,
            "held": w.held,
            **(req.model_dump() if req else {}),
            **extra,
        }
        self.history.append(event)
        if self.recorder:
            self.recorder.event(event)
        return event

    def validate(self, req):
        w = self.world
        if req.expected_scene_revision != self.revision:
            return "STALE_SCENE"
        if self.active:
            return "BUSY"
        if req.skill not in SKILLS or req.target not in SKILLS[req.skill]:
            return "INVALID_TARGET"
        if req.skill == "pick":
            if w.held or w.location(req.target) not in ("table", *BINS):
                return "PRECONDITION"
            x, y, _ = w.pos(req.target)
            if not (0.145 < x < 0.345 and -0.335 < y < -0.045):
                return "OUT_OF_BOUNDS"
        else:
            if not w.held:
                return "PRECONDITION"
            if w.free_slot(req.target) is None:
                return "BIN_FULL"

    def submit(self, req):
        with self.lock:
            if req.request_id in self.cache:
                old, response = self.cache[req.request_id]
                if old != req:
                    raise Rejected("ID_CONFLICT")
                if response["status"] == "REJECTED":
                    raise Rejected(response["reason"])
                return response
            reason = self.validate(req)
            if reason:
                response = self.emit("REJECTED", reason, req)
            else:
                policy = Motion(self.world, req.skill, req.target, self.params[req.skill])
                self.active = Active(uuid4().hex, req, policy)
                self.revision += 1
                response = self.emit("RUNNING", None, req, self.active.id)
            self.cache[req.request_id] = (req, response)
            if len(self.cache) > 2048:
                self.cache.popitem(last=False)
            if reason:
                raise Rejected(reason)
            return response

    def finish(self, status, reason=None, **extra):
        a = self.active
        self.world.hold()
        self.active = None
        self.revision += 1
        return self.emit(status, reason, a.request, a.id, phase=a.policy.phase, **extra)

    def cancel(self, execution_id):
        start = monotonic_ns()
        with self.lock:
            if not self.active or self.active.id != execution_id:
                raise Rejected("STALE_EXECUTION")
            event = self.finish("CANCELED", "USER_HOLD", requested_ns=start)
            return event

    def perturb(self, obj, sign=1):
        """Labeled external impulse, only for the developer harness."""
        with self.lock:
            w = self.world
            if obj not in COLORS or w.location(obj) != "table":
                raise Rejected("PRECONDITION")
            w.d.joint(obj).qvel[0] = 0.65 * sign
            self.revision += 1
            self.emit("INTERFERENCE", "EXTERNAL_IMPULSE", object=obj, velocity_x=0.65 * sign)

    def tick(self):
        with self.lock:
            a = self.active
            if a:
                if a.ticks % 4 == 0:
                    result = a.policy.update(self.world)
                    if result:
                        self.finish(
                            "SUCCEEDED" if result == "SUCCESS" else "FAILED",
                            None if result == "SUCCESS" else result,
                        )
                a.ticks += 1
            self.world.step()
            self.steps += 1
            if self.recorder and self.steps % 4 == 0:
                self.recorder.sample(self)

    def state(self):
        with self.lock:
            w, a = self.world, self.active
            return {
                "seed": w.seed,
                "sim_time": round(w.d.time, 3),
                "backend": self.backend,
                "mode": "sim-state-assisted",
                "engine": mj.mj_versionString(),
                "revision": self.revision,
                "held": w.held,
                "tip": w.tip.tolist(),
                "locations": {n: w.location(n) for n in COLORS},
                "active": (
                    {
                        "execution_id": a.id,
                        "skill": a.request.skill,
                        "target": a.request.target,
                        "phase": a.policy.phase,
                    }
                    if a
                    else None
                ),
                "available": {
                    s: [
                        t
                        for t in targets
                        if not self.validate(
                            Request(
                                request_id="probe",
                                expected_scene_revision=self.revision,
                                skill=s,
                                target=t,
                            )
                        )
                    ]
                    for s, targets in SKILLS.items()
                },
                "events": list(self.history)[-16:],
            }

    def execute(self, skill, target, hook=None):
        req = Request(
            request_id=uuid4().hex,
            expected_scene_revision=self.revision,
            skill=skill,
            target=target,
        )
        self.submit(req)
        while self.active:
            if hook:
                hook(self)
            self.tick()
        return self.history[-1]

    def snapshot(self):
        with self.lock:
            return self.world.d.qpos.copy(), self.world.d.time
