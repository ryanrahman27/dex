"""Closed-loop RGB actions. Inputs are the skill, user goal, pixels and robot encoders."""

import numpy as np
from taku import OPEN

from taku_live.console_contact import Contact
from taku_live.joint_policy import rz
from taku_live.joint_vision import frame


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def stable_grasp(gaps, jaw):
    """Infer resistance to the commanded squeeze from jaw encoder readings."""
    return (
        len(gaps) >= 3
        and 0.009 < gaps[-1] < 0.030
        and gaps[-1] - jaw > 0.001
        and np.ptp(gaps[-3:]) < 0.00055
    )


class RGBController:
    recoverable = ("patch", "level")

    def __init__(self, arm, brain, vision, snap, step, q, gap, angle, level, profile="adaptive"):
        self.arm = arm
        self.brain = brain
        self.contact = Contact()
        self.vision = vision
        self.snap = snap
        self.step = step
        self.q, self.gap = q, gap
        self.goal = np.deg2rad(angle)
        self.level = level / 100
        self.heading = 0.0
        self.can_retry = False
        self.fuse_rail = False
        self.guarded = profile != "film"
        self.adaptive = profile == "adaptive"

    def see(self, kind):
        pixels = self.snap("survey" if kind == "survey" else "hand", self.q)
        return self.vision.infer(kind, pixels, self.task)

    def send(self, dq, gap, stage):
        q = np.clip(self.q + dq, *self.arm.limits[:7].T)
        self.q, self.gap = self.step(q, float(gap), self.task, stage)

    def refine(self, point):
        return point

    def reach(self, retreat=False, reacquiring=False):
        steady = 0
        close = 0
        blocked = 0
        for tick in range(105):
            p, r = self.arm.pose(self.q)
            diff = self.goal_point - p
            if (
                retreat
                and self.task == "level"
                and 0.026 < p[2] - self.goal_point[2] + (0.009 if self.guarded else 0.0) < 0.056
                and tick % 2 == 0
            ):
                self.rechecks.append(self.see("rail")[0])
            if (
                not retreat
                and np.linalg.norm(diff[:2]) < 0.030
                and abs(diff[2]) < 0.073
                and tick % 2 == 0
            ):
                pixels = self.snap("hand", self.q)
                out = self.vision.infer("hand", pixels, self.task)
                correction = r @ out[:3]
                if np.linalg.norm(correction - diff) >= 0.038:
                    close = 0
                if np.linalg.norm(correction - diff) < 0.038:
                    self.updates += 1
                    gain = 0.70 if self.updates < 4 else 0.48
                    self.goal_point = p + (1 - gain) * diff + gain * correction
                    self.goal_point = self.refine(self.goal_point)
                    if abs(correction[2]) < 0.038:
                        self.widths.append(out[3])
                        self.slopes.append((r @ np.r_[out[6:8], 1.0])[1])
                    if (
                        self.task == "level"
                        and -0.060 < correction[2] < -0.019
                        and np.linalg.norm(correction[:2]) < 0.018
                    ):
                        rail = self.vision.infer("rail", pixels, self.task)
                        self.readings.append(float(rail[0]))
                        self.centers.append(float(p[1] + (r @ np.array([0.0, rail[1], 0.0]))[1]))
                        self.orientations.append(np.arctan2(r[1, 0], r[0, 0]) + rail[2])
                    # Avoid pushing a raised handle along its track while
                    # waiting for submillimeter convergence on an unfamiliar cap.
                    if self.guarded and self.task in ("patch", "level"):
                        aligned = (
                            np.linalg.norm(correction[:2]) < 0.0035 and abs(correction[2]) < 0.005
                        )
                        close = close + 1 if aligned else 0
                        if close >= 3:
                            self.goal_point = p
                            return
                    if reacquiring:
                        # Retain the survey height when a cap fills the wrist
                        # view. It bounds further descent after early contact.
                        self.goal_point[2] = max(self.goal_point[2], self.survey_height + 0.002)
                    diff = self.goal_point - p
                    if self.updates % 3 == 1:
                        print(
                            "CORRECT",
                            self.task,
                            (correction * 1000).round(2),
                            "grip",
                            round(out[3] * 1000, 2),
                            "level",
                            round(out[4] * 1000, 2),
                        )
            # A persistently narrowed jaw during open approach is evidence
            # of early contact. Reacquire from above at most once per take.
            obstructed = not retreat and self.gap < OPEN - 0.005 and diff[2] < -0.010
            blocked = blocked + 1 if obstructed else 0
            if (
                self.can_retry
                and blocked >= 4
                and self.updates >= 2
                and self.task in self.recoverable
            ):
                self.can_retry = False
                target = self.goal_point.copy()
                target[2] = self.survey_height
                self.width = self.effort = OPEN
                lift = float(np.clip(self.survey_height + 0.055 - p[2], 0.023, 0.070))
                self.translate(2, lift, "unblock")
                if self.gap < OPEN - 0.003:
                    raise ValueError("Gripper remains obstructed")
                self.goal_point = target
                self.widths, self.slopes, self.centers, self.readings = [], [], [], []
                self.orientations = []
                self.updates = 0
                return self.reach(reacquiring=True)
            offset = self.axes.T @ diff
            latent = self.brain.reach(np.r_[np.arcsinh(offset / 0.003), float(retreat)])
            dq, ready = self.brain.motion(
                self.q,
                r,
                self.axes @ rz(self.yaw),
                self.axes @ latent[:3] * 0.0375,
                latent[3] > 0,
                retreat,
            )
            self.send(dq, OPEN, "retract" if retreat else "reach")
            steady = steady + 1 if ready else 0
            if steady >= 3:
                if not retreat and self.updates < 2:
                    raise ValueError("Insufficient hand observations")
                return
        raise ValueError("Visual reach timed out")

    def grip(self, release=False):
        if release:
            self.width = self.effort = OPEN
        elif self.task == "key":
            self.width = self.effort = 0.004
        else:
            if not self.widths:
                raise ValueError("No gripper estimate")
            self.width = float(np.clip(np.median(self.widths[-4:]) - 0.0004, 0.011, 0.026))
            self.effort = self.width - 0.008
        gaps = []
        for i in range(12):
            _, jaw, ready = self.contact(0.0, self.gap, self.effort, self.width)
            self.send(np.zeros(7), jaw, "release" if release else "grasp")
            gaps.append(self.gap)
            if self.adaptive and not release and self.task != "key":
                if i >= 4 and stable_grasp(gaps, jaw):
                    self.width = float(np.median(gaps[-3:]))
                    self.effort = self.width - 0.008
                    return
                continue
            if i >= 4 and ready:
                return
        if self.adaptive and not release and self.task != "key":
            raise ValueError("No stable grasp under load")
        if abs(self.gap - self.width) > 0.005:
            raise ValueError("Grip check failed")

    def translate(self, axis, distance, stage):
        direction = self.axes[:, axis]
        start = self.arm.pose(self.q)[0]
        steady = 0
        history = []
        for _ in range(65):
            p, r = self.arm.pose(self.q)
            error = distance - (p - start) @ direction
            delta, jaw, _ = self.contact(error, self.gap, self.effort, self.width)
            dq, _ = self.brain.motion(self.q, r, self.axes, direction * (5 * delta), False)
            self.send(dq, jaw, stage)
            history.append(error)
            steady = steady + 1 if abs(error) < 0.0009 else 0
            stopped = len(history) >= 8 and np.ptp(history[-7:]) < 0.0003
            if steady == 4 or (stopped and (stage in ("insert", "press") or abs(error) < 0.002)):
                self.goal_point = self.arm.pose(self.q)[0]
                return
        raise ValueError("Linear motion timed out")

    def rotate(self, adjust=None):
        for dq, jaw in self.turn_actions(adjust):
            self.send(dq, jaw, "rotate")

    def turn_actions(self, adjust=None, max_step=None):
        """One wrist inference per command, also usable on a shared physics tick."""
        estimated = None
        last = 0
        steady = 0
        for tick in range(120 if max_step else 70):
            if adjust:
                target = np.deg2rad(adjust("rotate"))
                if target != self.goal:
                    steady = 0
                    self.goal = target
            _, r = self.arm.pose(self.q)
            yaw = np.arctan2(r[1, 0], r[0, 0])
            xy = self.see("turn")
            if np.linalg.norm(xy) < 0.45:
                raise ValueError("No pointer estimate")
            measured = wrap(np.arctan2(xy[1], xy[0]) + yaw - self.heading)
            if estimated is None:
                estimated = measured
            else:
                predicted = estimated + wrap(yaw - last)
                estimated = predicted + 0.27 * np.clip(wrap(measured - predicted), -0.18, 0.18)
            last = yaw
            error = self.goal - estimated
            delta, jaw, _ = self.contact(0.034 * error, self.gap, self.effort, self.width)
            angle = delta / 0.034
            if max_step:
                angle = np.clip(angle, -max_step, max_step)
            self.yaw = yaw + angle
            dq, _ = self.brain.motion(self.q, r, self.axes @ rz(self.yaw), np.zeros(3), False)
            yield dq, jaw
            if tick % 4 == 0:
                print("TURN", tick, np.degrees([yaw, measured, estimated]).round(2))
            steady = steady + 1 if abs(error) < np.deg2rad(1.8) else 0
            if steady >= 4:
                return
        raise ValueError("RGB rotation timed out")

    def perform(self, task, retry=True):
        self.task = task
        self.widths, self.readings, self.orientations, self.rechecks = [], [], [], []
        self.centers = []
        self.slopes = []
        self.goal_point = self.see("survey")
        self.survey_height = self.goal_point[2]
        self.axes = frame(np.array([0.0, 0.0, 1.0]))
        self.yaw = 0.0
        self.updates = 0
        print("RGB TARGET", task, self.goal_point.round(4))
        self.reach()
        print(
            "RGB LOCK", task, self.goal_point.round(4), np.round(np.array(self.readings) * 1000, 1)
        )
        if task == "level" and not self.readings:
            raise ValueError("Level not observed")
        self.grip()
        if task in ("patch", "level"):
            distance = 0.048
            if task == "level":
                self.heading = float(np.clip(np.median(self.orientations), -0.08, 0.08))
                # The encoder reports wrist displacement from the last
                # visual estimate, including any motion during closure.
                # Shift the tool-tip reference to the contact surface 31 mm
                # up the fingers, using the panel normal predicted from RGB.
                slope = np.clip(np.median(self.slopes[-5:]), -0.06, 0.06)
                center = np.median(self.centers[-4:]) + 0.031 * slope
                if not retry and self.fuse_rail:
                    center = 0.5 * (center + self.first_center)
                self.first_center = center
                distance = center + (self.level - 0.5) * 0.066 - self.arm.pose(self.q)[0][1]
                print(
                    "AXIS",
                    round(center * 1000, 2),
                    round(distance * 1000, 2),
                    np.degrees(self.heading),
                )
            self.translate(1, distance, "insert" if task == "patch" else "slide")
        elif task == "dial":
            self.rotate()
        else:
            self.translate(2, -0.021, "press")
            self.translate(2, 0.021, "lift")
        self.grip(release=True)
        if self.guarded:
            self.goal_point = self.goal_point + np.array([0.0, 0.0, 0.009])
        self.reach(retreat=True)
        if task == "level":
            after = np.median(self.rechecks + [self.see("rail")[0]])
            residual = (self.level - 0.5) * 0.066 - after
            print("RECHECK", round(after * 1000, 2), round(residual * 1000, 2))
            if retry and 0.0025 < abs(residual) < 0.025:
                self.perform(task, retry=False)
