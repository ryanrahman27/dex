"""Shared visual and proprioceptive skills. No USD, simulator object IDs or IK."""

import numpy as np
from PIL import Image
from taku import OPEN

from taku_live.console_contact import Contact
from taku_live.console_scene import CENTERS, TRAVEL
from taku_live.console_vision import measure_handle, pointer
from taku_live.joint_policy import rz
from taku_live.joint_vision import Face, Lens


class Controller:
    def __init__(self, arm, brain, origin, axes, lenses, cam, step, enc, gap, args):
        self.arm, self.brain, self.contact = arm, brain, Contact()
        self.origin, self.axes, self.lenses = origin, axes, lenses
        self.cam, self.step, self.args = cam, step, args
        self.q, self.gap = enc, gap
        self.rng = np.random.default_rng(args.seed + 2431)
        self.mount = np.r_[self.rng.uniform(-0.002, 0.002, 2), self.rng.uniform(0.063, 0.068)]
        self.spin = rz(self.rng.uniform(-0.09, 0.09))
        self.count = 0

    def observe(self, lens):
        rgb, d = self.cam.read(lens)
        self.count += 1
        valid = np.isfinite(d)
        d[valid] += self.rng.normal(0, 0.000065, valid.sum())
        return rgb, d

    def locate(self):
        candidates = []
        for lens in self.lenses:
            _, d = self.observe(lens)
            try:
                face, n = measure_handle(d, lens, self.origin, self.axes, self.task)
                candidates.append((n, face))
            except ValueError:
                continue
        if not candidates:
            raise ValueError(f"{self.task} occluded in all survey views")
        self.face = max(candidates, key=lambda x: x[0])[1]
        print(
            "OBSERVED",
            self.task,
            ((self.face.top - self.origin) @ self.axes * 1000).round(2),
            self.face.radius * 1000,
        )

    def palm(self):
        p, r = self.arm.pose(self.q)
        lens = Lens(p + r @ self.mount, r @ self.spin, 1.16)
        rgb, d = self.observe(lens)
        if not self.saved:
            Image.fromarray(rgb).save(self.args.out / f"{self.task}.jpg", quality=95)
            self.saved = True
        return lens, d

    def refine(self):
        lens, d = self.palm()
        try:
            f, _ = measure_handle(d, lens, self.origin, self.axes, self.task, palm=True)
        except ValueError:
            return False
        if np.linalg.norm(f.top - self.face.top) > 0.007:
            return False
        self.face.top = 0.4 * self.face.top + 0.6 * f.top
        self.face.radius = 0.4 * self.face.radius + 0.6 * f.radius
        return True

    def send(self, dq, effort, skill):
        command = np.clip(self.q + dq, *self.arm.limits[:7].T)
        self.q, self.gap = self.step(command, effort, self.task, skill)

    def reach(self, withdraw=False):
        steady = 0
        for tick in range(110):
            p, r = self.arm.pose(self.q)
            f = self.face
            offset = self.axes.T @ (p - f.top)
            if (
                not withdraw
                and np.linalg.norm(offset[:2]) < 0.014
                and offset[2] < 0.055
                and tick % 3 == 0
                and self.refine()
            ):
                self.updates += 1
            if self.task == "key":
                f = Face(f.top + self.axes[:, 2] * 0.041, self.axes, f.radius)
            dq, done = self.brain.act(self.q, p, r, f, self.yaw, withdraw)
            self.send(dq, OPEN, "retract" if withdraw else "reach")
            steady = steady + 1 if done else 0
            if steady == 3:
                return
        raise ValueError("Learned reach timed out")

    def grip(self, open_hand=False):
        if open_hand:
            self.effort = self.width = OPEN
        elif self.task == "key":
            self.effort = self.width = 0.004
        else:
            self.width = self.face.radius - 0.0004
            self.effort = self.width - 0.008
        for tick in range(22):
            _, jaw, ready = self.contact(0.0, self.gap, self.effort, self.width)
            self.send(np.zeros(7), jaw, "release" if open_hand else "grasp")
            if ready and tick >= 4:
                return
        if abs(self.width - self.gap) > 0.003:
            raise ValueError(f"Unexpected gripper opening {self.gap} for {self.width}")

    def translate(self, axis, goal, label):
        direction = self.axes[:, axis]
        steady = 0
        for tick in range(80):
            p, r = self.arm.pose(self.q)
            error = goal - (p - self.origin) @ direction
            delta, jaw, _ = self.contact(error, self.gap, self.effort, self.width)
            dq, _ = self.brain.motion(self.q, r, self.axes, direction * (5 * delta), False)
            self.send(dq, jaw, label)
            steady = steady + 1 if abs(error) < 0.00055 else 0
            if steady == 4:
                return
        raise ValueError(f"{label} timed out")

    def rotate(self):
        goal = np.deg2rad(self.args.angle)
        steady = 0
        for tick in range(78):
            lens, d = self.palm()
            angle = pointer(d, lens, self.face)
            error = goal - angle
            _, r = self.arm.pose(self.q)
            u = self.axes.T @ r[:, 0]
            yaw = np.arctan2(u[1], u[0])
            delta, jaw, _ = self.contact(0.034 * error, self.gap, self.effort, self.width)
            self.yaw = yaw + delta / 0.034
            dq, _ = self.brain.motion(self.q, r, self.axes @ rz(self.yaw), np.zeros(3), False)
            self.send(dq, jaw, "rotate")
            if tick % 6 == 0:
                print(
                    "DIAL",
                    tick,
                    "observed",
                    round(np.rad2deg(angle), 2),
                    "wrist",
                    round(np.rad2deg(yaw), 2),
                )
            steady = steady + 1 if abs(error) < np.deg2rad(1.4) else 0
            if steady == 4:
                return
        raise ValueError("Rotation timed out")

    def perform(self, task):
        self.task = task
        self.yaw = 0.0
        self.saved = False
        self.updates = 0
        self.locate()
        self.reach()
        print("ALIGNED", task, self.face.radius, "visual refinements", self.updates)
        self.grip()
        if task in ("patch", "level"):
            level = 1 if task == "patch" else self.args.level / 100
            goal = CENTERS[task][1] + (level - 0.5) * TRAVEL[task]
            self.translate(1, goal, "insert" if task == "patch" else "slide")
            self.face.top += self.axes[:, 1] * (
                goal - (self.face.top - self.origin) @ self.axes[:, 1]
            )
        elif task == "dial":
            self.rotate()
        else:
            h = (self.face.top - self.origin) @ self.axes[:, 2]
            self.translate(2, h - 0.009, "press")
            self.translate(2, h + 0.009, "lift")
        self.grip(open_hand=True)
        self.reach(withdraw=True)
        print("FINISHED", task, self.count, "camera frames")
