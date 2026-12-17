"""Learned joint controller, independent of the reference arm solver."""

import math

import numpy as np

from .arm_dial import Trial, wrap
from .arm_scene import OPEN, Motor
from .joint_vision import Lens, reconstruct


def mono(rgb, name):
    x = rgb.mean(-1, dtype=np.float32) / 255
    if x.std() < 0.025:
        raise ValueError(f"no {name} image")
    return x


class JointTrial(Trial):
    def __init__(
        self, b, eyes, seed, goal=None, start=None, noise=8, blind="", frame=None, kick=False
    ):
        self.b = b
        self.eyes = eyes
        self.row = b.reset(seed, eyes.starts, start, goal)
        self.goal = math.radians(self.row["goal"])
        self.row.update(
            approach_mm=None, survey_mm=None, refined_mm=None, grasp_ticks=0, passed=False
        )
        self.blind = blind
        self.frame = frame
        self.kick = kick
        self.noise = noise
        self.rng = np.random.default_rng(seed + 1337)
        self.cycle = self.bilateral = self.unsafe = 0
        self.travel = self.peak = 0.0
        self.stage = "search"
        self.xy = self.face = self.estimate = self.eye = None
        self.err = []
        self.stale = 0
        self.motor = Motor(b, self.contact_sample)
        self.yaw = 0.0
        self.row.update(palm_updates=0, rejected_angles=0)

    def observe(self):
        arm = self.b.arm
        p, r = arm.pose(self.b.d.qpos[arm.q])
        mount = self.b.palm
        lens = Lens(p + r @ mount.origin, r @ mount.rotation, mount.tangent)
        rgb = self.snap("palm")
        mono(rgb, "palm")
        return lens, rgb, p, r

    def refine(self, tracking=False):
        # Project the learned palm heatmap onto the observed face plane.
        centers = []
        normal = self.face.axes[:, 2]
        for _ in range(1 if tracking else 3):
            lens, rgb, _, _ = self.observe()
            top = self.face.top + 0.00365 * normal
            if tracking and np.linalg.norm(lens.project(top)) > 0.108:
                return
            offset = self.eyes.palm(mono(rgb, "palm")) / 96
            ray = lens.rotation @ np.r_[offset * [1, -1] * 2 * lens.tangent, -1]
            centers.append(lens.origin + ray * ((top - lens.origin) @ normal) / (ray @ normal))
        delta = np.mean(centers, axis=0) - top
        if np.linalg.norm(delta) > 0.009:
            if tracking:
                return
            raise ValueError("inconsistent palm center")
        self.face.top += delta * (0.5 if tracking else 1.0)
        self.xy = self.face.grasp[:2]
        self.row["palm_updates"] += 1
        self.row["refined_mm"] = self.distance(self.face.grasp)

    def read(self):
        lens, rgb, _, r = self.observe()
        face = self.face
        target = face.top + face.axes[:, 2] * 0.00365
        offset = lens.project(target) * 96
        depth = (lens.origin - target) @ lens.rotation[:, 2]
        if np.linalg.norm(offset) > 18 or depth < 0.014:
            raise ValueError("lost palm view")
        local = self.eyes.policy.read(rgb, offset, 0.0385 / (depth * lens.tangent))
        direction = face.axes.T @ lens.rotation[:, 0]
        angle = float(wrap(local + np.arctan2(direction[1], direction[0])))
        if self.stage == "turn" and abs(wrap(angle - self.estimate)) > 0.38:
            self.row["rejected_angles"] += 1
            self.stale += 1
            if self.stale > 6:
                raise ValueError("lost angular tracking")
        else:
            self.stale = 0
            self.estimate = angle
        self.err.append(abs(wrap(self.estimate - self.b.d.joint("dial").qpos[0])))
        relative = face.axes.T @ r
        return np.arctan2(relative[1, 0], relative[0, 0]), self.b.sensors()[2]

    def drive_hand(self, drive):
        arm = self.b.arm
        q = self.motor.q
        p, r = arm.pose(q)
        dq, ready = self.eyes.act(q, p, r, self.face, self.yaw, self.stage == "withdraw")
        self.motor.apply(np.clip(q + dq, *arm.limits[:7].T), drive)
        return ready

    def reach(self, stage, yaw):
        self.stage = stage
        self.yaw = yaw
        consecutive = 0
        for tick in range(95):
            if stage == "approach" and tick % 3 == 2:
                self.refine(tracking=True)
            reached = self.drive_hand(OPEN)
            self.log()
            consecutive = consecutive + 1 if reached else 0
            if consecutive == 3:
                return
        raise ValueError(f"{stage} policy timeout")

    def distance(self, xyz):
        # Recorded only for evaluation. The actor never receives the fixture transform.
        panel = self.b.d.body("panel")
        gt = panel.xpos + panel.xmat.reshape(3, 3)[:, 2] * 0.025
        return round(float(np.linalg.norm(gt - xyz) * 1000), 3)

    def locate(self, cam, lens):
        view = mono(self.snap(cam), "survey")
        center = self.eyes.wide(view.reshape(96, 2, 96, 2).mean((1, 3))) / 96
        depth = self.b.range_image(self.rng, self.noise, cam)
        self.row["view"] = cam
        self.camera = "survey"
        return reconstruct(depth, lens, center)

    def act(self):
        try:
            self.face = self.locate("survey", self.b.lens)
        except ValueError:
            if self.blind == "survey":
                raise
            self.face = self.locate("side", self.b.side)
        self.xy = self.face.grasp[:2]
        self.row["survey_mm"] = self.distance(self.face.grasp)
        self.log()
        self.reach("approach", 0.0)
        self.refine()
        self.read()
        for _ in range(4):
            remaining = self.goal - self.estimate
            if abs(remaining) < math.radians(3.6):
                break
            self.local = self.estimate + remaining / math.ceil(abs(remaining) / math.radians(86))
            self.cycle += 1
            origin = float(np.clip((self.estimate - self.local) * 0.55, -0.84, 0.84))
            self.reach("orient", origin)
            self.row["approach_mm"] = self.distance(self.b.sensors()[0])
            if not self.rotate(origin, self.read()[0]):
                break
        clear = self.b.sensors()[2] > 0.028
        self.row["released"] = bool(clear and self.b.contacts() == 0)
        if clear:
            self.reach("withdraw", 0.0)
        # Independently grade actual withdrawal after the actor has stopped.
        panel = self.b.d.body("panel")
        lift = (self.b.sensors()[0] - panel.xpos) @ panel.xmat.reshape(3, 3)[:, 2] - 0.025
        self.row["withdraw_mm"] = round(float(lift * 1000), 3)
        self.row["complete"] = bool(clear and lift >= 0.040 and self.b.contacts() == 0)
