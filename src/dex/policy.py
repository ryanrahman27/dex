"""Goal-conditioned feedback policies. One parameter vector per skill."""

import json
from pathlib import Path

import numpy as np

from .control import CLOSE, OPEN
from .sim import HOVER, TABLE

# Gain, speed, depth, switching radius, dwell, jaw reference, feedback weights.
LOW = np.array([3.0, 0.09, 0.003, 0.002, 0.14, -0.005, *([-2.0] * 8)])
HIGH = np.array([12.0, 0.33, 0.033, 0.013, 0.48, 0.017, *([2.0] * 8)])
EXPERT = np.array([7.0, 0.195, 0.009, 0.003, 0.30, -0.004, *([0.0] * 8)])
SCHEMA = "taku-feedback-v1"


def load_policy(path, skill):
    if path is None:
        return EXPERT.copy()
    config = json.loads(Path(path).read_text())
    if (config["schema"], config["skill"], config["hz"]) != (SCHEMA, skill, 25):
        raise ValueError("Checkpoint does not match this skill and controller")
    params = np.asarray(config["parameters"], dtype=float)
    if params.shape != LOW.shape or not np.all((params >= LOW) & (params <= HIGH)):
        raise ValueError("Invalid policy bounds")
    return params


class Motion:
    """One interrupted motion can never produce commands for a later execution."""

    def __init__(self, world, skill, target, params=EXPERT):
        self.skill, self.target = skill, target
        self.obj = target if skill == "pick" else world.held
        self.xy = world.pos(target)[:2] if skill == "pick" else world.free_slot(target)
        self.phase = "clear"
        self.elapsed = 0
        self.ticks = 0
        self.command = world.tip.copy()
        self.initial_xy = self.command[:2].copy()
        self.gain, self.speed, self.depth, self.radius, self.dwell, self.grip = params[:6]
        self.weights = params[6:].reshape(2, 4)
        self.carry = world.d.ctrl[world.c.a[-1]]

    def update(self, w):
        """25 Hz inference, action is a bounded displacement and jaw reference."""
        self.ticks += 1
        if self.ticks > 225:
            return "TIMEOUT"
        pick = self.skill == "pick"
        if (
            pick
            and self.phase in ("clear", "align", "lower")
            and np.linalg.norm(w.pos(self.obj)[:2] - self.xy) > 0.018
        ):
            return "TARGET_MOVED"
        if not pick and self.phase in ("clear", "align", "lower") and w.held != self.obj:
            return "SLIP"
        goal = np.r_[self.initial_xy if self.phase == "clear" else self.xy, HOVER]
        if self.phase in ("lower", "grip"):
            goal[2] = TABLE + self.depth + (0 if pick else 0.008)
        before = OPEN if pick else self.carry
        features = np.array(
            [
                np.linalg.norm(goal[:2] - w.tip[:2]) / 0.20,
                (goal[2] - w.tip[2]) / 0.09,
                (w.tip[2] - TABLE) / 0.09,
                w.contacts(self.obj) / 2,
            ]
        )
        velocity, jaws = np.tanh(self.weights @ features)
        grip = (
            before
            if self.phase in ("clear", "align", "lower")
            else (
                np.clip(self.grip + 0.006 * jaws, -0.005, 0.018)
                if pick
                else np.clip(OPEN - 0.3 * (self.grip - CLOSE) + 0.004 * jaws, 0.024, 0.0345)
            )
        )
        # Limit lead over the measured wrist to avoid winding up against a contact.
        delta = self.gain * (goal - self.command)
        speed = np.clip(self.speed * (1 + 0.5 * velocity), 0.06, 0.35)
        # Unequal joint tracking lag during a fast descent can clip a block edge.
        if self.phase in ("lower", "grip"):
            speed = min(speed, 0.115)
        advance = 0.04 * delta / max(1, np.linalg.norm(delta) / speed)
        self.command = np.clip(self.command + advance, w.tip - 0.025, w.tip + 0.025)
        try:
            q = w.c.solve(self.command, w.desired[:7])
        except ValueError:
            return "UNREACHABLE"
        w.desired = np.r_[q, grip]
        self.elapsed += 0.04
        # With 42 mm blocks, less than 12 mm per side remains at full opening.
        # Require lateral alignment before descent and closure even at high speed.
        near = np.linalg.norm(w.tip - goal) < self.radius
        if self.phase in ("align", "lower"):
            near = near and np.linalg.norm(w.tip[:2] - self.xy) < 0.003
        if self.phase == "grip":
            if self.elapsed >= self.dwell:
                if pick and w.held != self.obj and self.elapsed < self.dwell + 0.16:
                    return None
                if pick and w.held != self.obj:
                    return "GRASP_FAILED"
                self.next_phase("lift")
        elif self.phase == "verify":
            if self.elapsed >= 0.24:
                if pick:
                    return (
                        "SUCCESS"
                        if w.held == self.obj and w.pos(self.obj)[2] > TABLE + 0.065
                        else "SLIP"
                    )
                return "SUCCESS" if w.location(self.obj) == self.target else "MISPLACED"
        elif near:
            self.next_phase(
                {"clear": "align", "align": "lower", "lower": "grip", "lift": "verify"}[self.phase]
            )

    def next_phase(self, phase):
        self.phase = phase
        self.elapsed = 0
