"""Serialized skill lifecycle shared by desktop, API, scripted runs and grading."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

import mujoco as mj
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .adaptive import AdaptiveNet, AdaptivePick
from .eyes import capture
from .neural import DirectMotion, DirectNet
from .policy import Motion, load_policy
from .scene import BINS, COLORS
from .sensors import Camera, drive_direct, drive_visual, gripper_width
from .servo import SIZE as FRAME_SIZE
from .servo import ServoMotion, ServoNet, servo_view
from .sim import World
from .transfer import ReactivePlace, TransferNet
from .trays import SlidingWorld
from .vision import SIZE, VisualMotion, load_visual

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
    policy: Motion | VisualMotion | DirectMotion | AdaptivePick | ReactivePlace
    ticks: int = 0


class Runtime:
    def __init__(
        self,
        seed=42,
        checkpoints=BUNDLED,
        world=None,
        recorder=None,
        vision=False,
        servo=False,
        direct=False,
        adaptive=False,
        reactive=False,
        moving_trays=False,
    ):
        self.lock = RLock()
        if moving_trays and (world is not None or not reactive):
            raise ValueError("Moving trays require a reactive runtime with its own workcell")
        self.world = (
            world if world is not None else SlidingWorld(seed) if moving_trays else World(seed)
        )
        self.moving_trays = moving_trays
        self.vision = vision or servo or direct or adaptive or reactive
        self.direct = direct or adaptive or reactive
        self.reactive = reactive
        self.adaptive = None
        self.encoder = None
        self.camera = None
        self.mode = "rgb-proprioception" if self.vision else "sim-state-assisted"
        if reactive:
            if not checkpoints or direct or servo or adaptive:
                raise ValueError("Select one reactive checkpoint")
            folder = BUNDLED / "reactive" if checkpoints == BUNDLED else Path(checkpoints)
            self.adaptive = AdaptiveNet()
            self.encoder = TransferNet(folder / "transfer.npz")
            self.params = {}
            self.backend = "rgb-reactive"
        elif adaptive:
            if not checkpoints or direct or servo:
                raise ValueError("Select one adaptive pick checkpoint")
            folder = BUNDLED / "adaptive" if checkpoints == BUNDLED else Path(checkpoints)
            self.adaptive = AdaptiveNet(folder / "pick.npz")
            self.encoder = DirectNet(BUNDLED / "direct" / "direct.npz")
            self.params = {}
            self.backend = "rgb-adaptive"
        elif direct:
            if not checkpoints or servo:
                raise ValueError("Direct control needs one direct checkpoint")
            folder = BUNDLED / "direct" if checkpoints == BUNDLED else Path(checkpoints)
            self.encoder = DirectNet(folder / "direct.npz")
            self.params = {}
            self.backend = "rgb-direct"
        elif self.vision:
            if checkpoints == BUNDLED:
                checkpoints = BUNDLED / "vision"
            self.params = {
                s: load_visual(Path(checkpoints) / f"{s}.json", s)
                if checkpoints
                else np.zeros(SIZE)
                for s in SKILLS
            }
            self.backend = "rgb-mlp" if checkpoints else "rgb-prior"
            if servo:
                if not checkpoints:
                    raise ValueError("Servo mode needs the trained encoder and skill weights")
                self.encoder = ServoNet(Path(checkpoints) / "servo.json")
                self.backend = "rgb-servo"
        else:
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
            **({} if self.vision else {"held": w.held}),
            **(req.model_dump() if req else {}),
            **extra,
        }
        self.history.append(event)
        if self.recorder:
            self.recorder.event(event)
            if status == "REPORTED":
                self.recorder.claim(event, w.d)
        return event

    def validate(self, req):
        w = self.world
        if req.expected_scene_revision != self.revision:
            return "STALE_SCENE"
        if self.active:
            return "BUSY"
        if req.skill not in SKILLS or req.target not in SKILLS[req.skill]:
            return "INVALID_TARGET"
        if self.vision:
            return None  # A state-dependent action mask would leak the answer.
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
                if self.adaptive and req.skill == "pick":
                    policy = AdaptivePick(
                        self.adaptive,
                        np.fromstring(COLORS[req.target], sep=" "),
                        retry=True,
                        recovery=self.encoder if self.reactive else None,
                    )
                elif self.reactive:
                    policy = ReactivePlace(self.encoder, req.target)
                elif self.direct:
                    policy = DirectMotion(req.skill, req.target, self.encoder)
                elif self.encoder:
                    policy = ServoMotion(
                        req.skill, req.target, self.params[req.skill], self.encoder
                    )
                elif self.vision:
                    policy = VisualMotion(req.skill, req.target, self.params[req.skill])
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
        if self.encoder:
            extra.update(
                frames=a.policy.frames,
                updates=a.policy.updates,
                inference_ms=round(a.policy.inference_ms, 2),
            )
            if self.direct:
                extra.update(stop_score=a.policy.stop_score, gate=a.policy.gate)
                if isinstance(a.policy, AdaptivePick):
                    extra["retry_frame"] = a.policy.retry_frame
                    extra["withdrawals"] = a.policy.withdrawals
                if isinstance(a.policy, ReactivePlace):
                    extra["slot"] = a.policy.slot
                    extra["adjustment_mm"] = round(a.policy.adjustment * 1000, 2)
        if self.moving_trays and a.request.skill == "place" and a.ticks > 12:
            self.world.stop(a.request.target)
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

    def capture_if_needed(self, renderer=None):
        """Render on the GL owner thread. Servo mode consumes each frame only once."""
        with self.lock:
            if not self.vision or not self.active:
                return
            actor = self.active.policy
            if self.encoder:
                if actor.rgb is not None or (renderer is None and self.active.ticks % 4):
                    return
                if renderer is None:
                    if self.camera is None:
                        self.camera = Camera(self.world.m, FRAME_SIZE)
                    renderer = self.camera.renderer
                if isinstance(actor, AdaptivePick):
                    actor.rgb, actor.wrist = capture(renderer, self.world.d)
                else:
                    actor.rgb = servo_view(renderer, self.world.d)
                return
            if actor.phase != "observe" or actor.rgb is not None:
                return
            if renderer is None:
                if self.camera is None:
                    self.camera = Camera(self.world.m)
                actor.rgb = self.camera.capture(self.world.d)
            else:
                renderer.update_scene(self.world.d, camera="overhead")
                actor.rgb = renderer.render()

    def close(self):
        if self.camera:
            self.camera.close()
            self.camera = None

    def tick(self):
        with self.lock:
            a = self.active
            if a:
                if a.ticks % 4 == 0:
                    if self.direct:
                        result = drive_direct(self.world, a.policy)
                    elif self.vision:
                        result = drive_visual(self.world, a.policy)
                    else:
                        result = a.policy.update(self.world)
                    if result:
                        self.finish(
                            "SUCCEEDED" if result == "SUCCESS" else "FAILED",
                            None if result == "SUCCESS" else result,
                        )
                if self.moving_trays and self.active and a.request.skill == "place":
                    self.world.advance(a.request.target, a.ticks)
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
                "moving_trays": self.moving_trays,
                "mode": self.mode,
                "engine": mj.mj_versionString(),
                "revision": self.revision,
                **(
                    {"width_mm": round(gripper_width(w) * 1000, 1)}
                    if self.vision
                    else {
                        "held": w.held,
                        "tip": w.tip.tolist(),
                        "locations": {n: w.location(n) for n in COLORS},
                    }
                ),
                "active": (
                    {
                        "execution_id": a.id,
                        "skill": a.request.skill,
                        "target": a.request.target,
                        "phase": a.policy.phase,
                        **(
                            {"gate": a.policy.gate, "stop_score": a.policy.stop_score}
                            if self.direct
                            else {}
                        ),
                        **(
                            {
                                "frames": a.policy.frames,
                                "updates": a.policy.updates,
                                "tracking": a.policy.tracking,
                                "inference_ms": round(a.policy.inference_ms, 2),
                            }
                            if self.encoder
                            else {}
                        ),
                    }
                    if a
                    else None
                ),
                "available": {k: list(v) for k, v in SKILLS.items()}
                if self.vision
                else {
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
            self.capture_if_needed()
            self.tick()
        return self.history[-1]

    def snapshot(self):
        with self.lock:
            d = self.world.d
            return d.qpos.copy(), d.time, d.mocap_pos.copy()
