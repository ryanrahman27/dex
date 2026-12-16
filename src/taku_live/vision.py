"""RGB localization and a goal-conditioned neural residual controller.

The actor accepts only color pixels, arm proprioception and a symbolic request.
The simulator adapter, inverse kinematics and outcome grading live outside it.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .control import OPEN
from .scene import EYE, FOV, TABLE

SCHEMA = "taku-rgb-residual-v1"
SHAPES = ((22, 8), (8,), (8, 4), (4,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)
HOVER = TABLE + 0.092
LOOK = np.array([0.123, -0.38, HOVER])


def load_visual(path, skill):
    spec = json.loads(Path(path).read_text())
    params = np.asarray(spec["parameters"], dtype=float)
    if (spec["schema"], spec["skill"], spec["hz"]) != (SCHEMA, skill, 25):
        raise ValueError("Incompatible visual checkpoint")
    if params.shape != (SIZE,) or not np.isfinite(params).all() or np.any(abs(params) > 3):
        raise ValueError("Invalid visual weights")
    return params


@dataclass(frozen=True)
class Encoders:
    q: np.ndarray
    dq: np.ndarray
    width: float
    tip: np.ndarray  # forward kinematics from the seven encoders


class Unseen(Exception):
    pass


def color_masks(rgb):
    """Weak labels for training and the single-frame baseline only."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return {
        "blue": (b - g > 60) & (b - r > 100),
        "red": (r - g > 95) & (g - b < 60),
        "green": (g - b > 36) & (g - r > 80),
        "left": (b - g > 6) & (b - g < 55) & (g - r > 55),
        "right": (r - b > 95) & (g - b > 64) & (r > g),
    }


def locate(rgb, target):
    """Project color regions onto calibrated horizontal planes, in meters."""
    h, w, _ = rgb.shape
    masks = color_masks(rgb)
    tray = target in ("left", "right")
    row, col = np.nonzero(masks[target])
    scale = 2 * np.tan(np.deg2rad(FOV / 2)) / h
    plane = TABLE + (0.024 if tray else 0.042)
    pitch = (EYE[2] - plane) * scale
    # Reject missing, occluded or fragmented targets instead of guessing a coordinate.
    if row.size * pitch**2 < (0.010 if tray else 0.0012):
        raise Unseen("TARGET_NOT_VISIBLE")
    lo, hi = np.percentile(np.column_stack([col, row]), [1, 99], axis=0)
    extent = (hi - lo + 1) * pitch
    nominal = np.array([0.128, 0.176] if tray else [0.042, 0.042])
    if np.any(abs(extent - nominal) > (0.016 if tray else 0.007)):
        raise Unseen("UNCERTAIN_TARGET")
    xy = np.array(EYE[:2]) + ((lo + hi + 1 - [w, h]) / 2) * [pitch, -pitch]
    if tray:
        blocks = masks["red"] | masks["green"] | masks["blue"]
        by, bx = np.nonzero(blocks)
        pixels = np.column_stack([bx + 0.5 - w / 2, h / 2 - by - 0.5])
        centers = np.array(EYE[:2]) + pixels * scale * (EYE[2] - TABLE - 0.046)
        for dx in (0.028, -0.028):
            slot = xy + [dx, 0]
            if not np.any(np.all(abs(centers - slot) < 0.026, axis=1)):
                xy = slot
                break
        else:
            raise Unseen("NO_VISIBLE_SLOT")
    if not (0.145 < xy[0] < 0.345 and -0.335 < xy[1] < -0.045):
        raise Unseen("OUT_OF_BOUNDS")
    return xy


class VisualMotion:
    """One RGB fixation per skill, then 25 Hz proprioceptive feedback."""

    def __init__(self, skill, target, params):
        self.skill, self.target = skill, target
        self.phase, self.ticks, self.elapsed = "clear", 0, 0
        self.command = self.xy = None
        self.rgb = None
        self.layers = []
        offset = 0
        for shape in SHAPES:
            end = offset + int(np.prod(shape))
            self.layers.append(params[offset:end].reshape(shape))
            offset = end

    def network(self, enc, goal):
        # Fixed image encoder supplies target XY, recurrent state holds it through occlusion.
        x = np.concatenate(
            (
                enc.q / np.pi,
                enc.dq / 3,
                [enc.width / 0.066],
                (self.xy - EYE[:2]) / 0.2,
                (goal - enc.tip) / [0.25, 0.25, 0.09],
                [(enc.tip[2] - TABLE) / 0.09, float(self.phase in ("grip", "lift", "settle"))],
            )
        )
        w1, b1, w2, b2 = self.layers
        return np.tanh(np.tanh(x @ w1 + b1) @ w2 + b2)

    def transition(self, phase):
        self.phase, self.elapsed = phase, 0

    def feedback(self, enc):
        if self.phase == "observe" and self.rgb is not None:
            self.xy = locate(self.rgb, self.target)
            self.transition("align")

    def step(self, enc):
        """Return (terminal status, Cartesian reference, finger reference)."""
        self.ticks += 1
        if self.ticks > 225:
            return "TIMEOUT", None, None
        pick = self.skill == "pick"
        if self.command is None:
            self.command = enc.tip.copy()
            self.initial = np.r_[enc.tip[:2], HOVER]
            if (0.032 < enc.width < 0.052) == pick:
                return "CHECK_GRIPPER", None, None
        try:
            self.feedback(enc)
        except Unseen as error:
            return str(error), None, None
        finally:
            self.rgb = None
        if self.phase == "observe":
            return None, None, None
        speed, jaw = 0.25, OPEN if pick else None
        if self.phase in ("clear", "look"):
            goal = self.initial if self.phase == "clear" else LOOK
        else:
            low = self.phase in ("lower", "grip")
            height = TABLE + (0.010 if pick else 0.026) if low else HOVER
            goal = np.r_[self.xy, height]
            v, close, dx, dy = self.network(enc, goal)
            goal[:2] += 0.0018 * np.array([dx, dy])
            speed = (0.094 if low else 0.225) + (0.020 if low else 0.095) * v
            if self.phase in ("grip", "lift", "settle"):
                jaw = 0.004 + 0.008 * close if pick else 0.031 + 0.003 * close
        delta = 9 * (goal - self.command)
        advance = 0.04 * delta / max(1, np.linalg.norm(delta) / speed)
        self.command = np.clip(self.command + advance, enc.tip - 0.025, enc.tip + 0.025)
        self.elapsed += 1
        near = np.linalg.norm(enc.tip - goal) < 0.004
        if self.phase == "grip":
            if self.elapsed >= 10:
                self.transition("lift")
        elif self.phase == "settle":
            if self.elapsed >= 6:
                ok = 0.032 < enc.width < 0.052 if pick else enc.width > 0.054
                return ("SUCCESS" if ok else "CHECK_GRIPPER"), None, None
        elif near and np.linalg.norm(enc.tip[:2] - goal[:2]) < 0.0025:
            self.transition(
                {
                    "clear": "look",
                    "look": "observe",
                    "align": "lower",
                    "lower": "grip",
                    "lift": "settle",
                }[self.phase]
            )
        return None, self.command, jaw
