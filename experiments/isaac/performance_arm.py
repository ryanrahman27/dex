"""A DJ score addresses a control. The RGB and contact policies drive the joints."""

import numpy as np
from rgb_control import RGBController
from taku import OPEN

from taku_live.console_performance import PANEL, PARTS, SLIDE, kind
from taku_live.joint_policy import rz


class DeckArm(RGBController):
    def configure(self, doc):
        self.offsets = {"cross": -SLIDE, "pitchA": 0.0, "pitchB": 0.0}
        self.bpm = doc["bpm"][0]

    def send(self, dq, gap, stage):
        command = np.clip(self.q + dq, *self.arm.limits[:7].T)
        self.q, self.gap = self.step(command, float(gap), self.part, stage)

    def refine(self, point):
        # A wrist image may contain a neighboring key or the deck rim.
        # Keep the estimates in the selected control's capture region.
        bound = np.array([0.011, 0.014 if self.task == "level" else 0.011, 0.0035])
        return self.address + np.clip(point - self.address, -bound, bound)

    def slide(self, amount, ticks):
        # Feed a moving target to the same learned contact and motor heads.
        start = self.arm.pose(self.q)[0]
        for tick in range(1, ticks + 18):
            p, r = self.arm.pose(self.q)
            u = min(tick / ticks, 1.0)
            progress = 0.5 - 0.5 * np.cos(np.pi * u)
            error = amount * progress - (p[1] - start[1])
            delta, jaw, _ = self.contact(error, self.gap, self.effort, self.width)
            dq, _ = self.brain.motion(self.q, r, self.axes, np.array([0.0, 5 * delta, 0.0]), False)
            self.send(dq, jaw, "blend" if self.part == "cross" else "pitch")
            if tick > ticks + 2 and abs(error) < 0.0009:
                break
        self.goal_point = self.arm.pose(self.q)[0]
        self.offsets[self.part] = np.clip(
            self.offsets[self.part] + self.goal_point[1] - start[1], -SLIDE, SLIDE
        )

    def scratch(self, cycles):
        from taku_live.console_listen import wrist

        # One policy rollout per requested stroke. The learned action directly
        # sets wrist velocity, including its direction and reversal times.
        for _ in range(cycles):
            speed = travel = 0.0
            for tick in range(32):
                _, r = self.arm.pose(self.q)
                yaw = np.arctan2(r[1, 0], r[0, 0])
                if not 0.010 < self.gap < 0.030 or abs(yaw) > 0.83:
                    raise ValueError("Unsafe spindle grasp")
                if tick % 8 == 0 and self.see("hand")[3] < 0.010:
                    raise ValueError("Lost the jog spindle")
                delta = wrist(yaw, speed, travel, tick, self.gap)
                _, jaw, _ = self.contact(0, self.gap, self.effort, self.width)
                self.yaw = yaw + delta
                dq, _ = self.brain.motion(self.q, r, rz(self.yaw), np.zeros(3), False)
                self.send(dq, jaw, "scratch" if delta < 0 else "return")
                _, after = self.arm.pose(self.q)
                speed = np.arctan2(after[1, 0], after[0, 0]) - yaw
                travel += abs(speed)
        self.goal_point = self.arm.pose(self.q)[0]

    def play(self, item):
        self.part = item["control"]
        action = kind(self.part)
        value = item["value"]
        if action == "wait":
            for _ in range(round(value * 30 * 60 / self.bpm)):
                self.send(np.zeros(7), OPEN, "wait")
            return
        self.acquire(self.part)
        self.actuate(action, value)
        self.release()

    def acquire(self, part):
        self.part = part
        action = kind(part)
        self.task = {"jog": "dial", "filter": "dial", "cross": "level", "pitch": "level"}.get(
            action, "key"
        )
        self.widths, self.readings, self.orientations, self.rechecks = [], [], [], []
        self.centers, self.slopes = [], []
        self.heading = self.yaw = 0.0
        self.updates = 0
        self.axes = np.eye(3)
        x, y = PARTS[self.part]
        # A coarse, fixed address on the faceplate. No simulator poses or score access.
        self.goal_point = np.array(getattr(self, "panel", PANEL)) + [
            x,
            y + self.offsets.get(self.part, 0),
            0.05 if self.task == "key" else 0.025,
        ]
        self.address = self.goal_point.copy()
        self.survey_height = self.goal_point[2]
        self.reach()
        print("LOCK", self.part, self.updates, self.arm.pose(self.q)[0].round(4))
        self.grip()

    def actuate(self, action, value):
        if action == "jog":
            self.scratch(int(value))
        elif action == "filter":
            self.goal = np.deg2rad(value)
            self.rotate()
        elif self.task == "level":
            dest = SLIDE * (value / 50 - 1 if action == "cross" else value / 10)
            self.slide(
                dest - self.offsets[self.part],
                round(4 * 30 * 60 / self.bpm) if action == "cross" else 22,
            )
        else:
            self.translate(2, -0.021, "press")
            self.translate(2, 0.021, "lift")

    def release(self):
        self.grip(release=True)
        self.goal_point += np.array([0.0, 0.0, 0.009])
        self.reach(retreat=True)
