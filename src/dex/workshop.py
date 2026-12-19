"""Reusable sensor-only workshop policies. No privileged state or online IK."""

from dataclasses import dataclass

import numpy as np

from .hanoi import HanoiNet
from .workshop_scene import PARTS, PITCH, REST, ROW, SLOTS
from .workshop_vision import SCHEMA, WEIGHTS, locate

SKILLS = ("slide", "lift", "seat", "press")
PHASES = ("approach", "descend", "contact", "actuate", "withdraw", "park")
SHAPES = {
    "conv": (3, 16),
    "bias": (16,),
    "classes": (16, 6),
    "prior": (6,),
    "map": (8, 2),
    "offset": (4, 2),
    **{k: (6, 10, 4) for k in SKILLS},
}
ACTIONS = (
    "open_drawer",
    "close_drawer",
    "test_panel",
    *(f"pick_{p}" for p in PARTS),
    *(f"insert_{s}" for s in SLOTS),
    *(f"store_{s}" for s in SLOTS),
)


def station(points, slot):
    if slot < 3:
        return points[3] + [0.079, (slot - 1) * ROW]
    return points[4] + [(slot - 4) * PITCH, 0.068]


@dataclass
class Board:
    points: np.ndarray
    opened: bool
    locations: tuple


class Policy:
    def __init__(self, path=WEIGHTS):
        self.joint = HanoiNet()
        with np.load(path, allow_pickle=False) as f:
            if f["schema"].item() != SCHEMA:
                raise ValueError("Unknown workshop weights")
            self.p = {}
            for k, shape in SHAPES.items():
                v = f[k]
                if v.shape != shape or not np.isfinite(v).all() or abs(v).max() > 1.0e4:
                    raise ValueError(f"Invalid policy tensor {k}")
                self.p[k] = v

    def read(self, rgb):
        pts = locate(rgb, self.p)
        if not np.isfinite(pts[3:]).all():
            raise ValueError("FIXTURE_OCCLUDED")
        opened = pts[3, 0] < 0.21
        if not opened and pts[3, 0] < 0.264:
            raise ValueError("PARTLY_OPEN")
        taken = []
        for xy in pts[:3]:
            if not np.isfinite(xy).all():
                if opened:
                    raise ValueError("PART_OCCLUDED")
                taken.append(None)
                continue
            distances = [np.linalg.norm(xy - station(pts, s)) for s in range(6)]
            s = int(np.argmin(distances))
            if distances[s] > 0.018 or s in taken or (not opened and s < 3):
                raise ValueError("UNCERTAIN_BOARD")
            taken.append(s)
        return Board(pts, opened, tuple(taken))


class Actor:
    def __init__(self, net, action, board, held):
        self.net, self.action = net, action
        self.index = None
        self.direction = 0
        if action not in ACTIONS:
            raise ValueError("UNKNOWN_ACTION")
        if action in ("open_drawer", "close_drawer"):
            self.skill = "slide"
            self.index = 3
            self.direction = -1 if action == "open_drawer" else 1
        elif action == "test_panel":
            self.skill = "press"
            self.index = 4
        elif action.startswith("pick_"):
            self.skill = "lift"
            self.index = PARTS.index(action[5:])
        else:
            self.skill = "seat"
            self.index = SLOTS.index(action.split("_")[1]) + (
                3 if action.startswith("insert") else 0
            )
        self.held = held
        self.xy = self.target(board.points).copy()
        self.original = self.xy.copy()
        self.offset = self.net.p["offset"][SKILLS.index(self.skill)]
        self.shift = np.array([self.direction * 0.103, 0.0, 0.0])
        self.ref = None
        self.frames = self.phase = self.wait = self.used = 0
        self.rgb = None

    def target(self, points):
        return station(points, self.index) if self.skill == "seat" else points[self.index]

    def wants_image(self):
        return self.phase == 0 and self.frames % 4 == 0

    def step(self, s):
        kind = self.skill
        tip = self.net.joint.pose(s[:7])
        speed = np.linalg.norm(s[7:14])
        gap = s[14] * 0.066
        if self.ref is None:
            self.ref = tip.copy()
            if not (0.021 < gap < 0.054 if kind == "seat" else gap > 0.055):
                return "WRONG_GRIP", None
        if self.wants_image():
            if self.rgb is None:
                return "NO_IMAGE", None
            update = self.target(locate(self.rgb, self.net.p))
            self.rgb = None
            if np.linalg.norm(update - self.original) < 0.004:
                self.xy += 0.23 * (update - self.xy)
                self.used += 1
        goal = self.xy + self.offset
        if not (0.126 < goal[0] < 0.31 and -0.378 < goal[1] < -0.015):
            return "OUT_OF_VIEW", None
        err = np.linalg.norm(tip[:2] - goal)
        self.frames += 1
        if self.frames > 190:
            return "TIMEOUT", None
        if kind == "seat" and self.phase < 2 and gap < 0.018:
            return "DROPPED", None
        if self.phase == 0:
            if err < 0.0048 and speed < 0.34 and abs(tip[2] - 0.778) < 0.006:
                self.phase = 1
        elif self.phase == 1:
            z = {"slide": 0.694, "lift": 0.6875, "seat": 0.691, "press": 0.705}[kind]
            if tip[2] < z and err < 0.007 and speed < 0.25:
                self.wait += 1
                if kind != "seat" or self.wait >= 6:
                    self.phase = 2
                    self.wait = 0
            else:
                self.wait = 0
        elif self.phase == 2:
            self.wait += 1
            if kind in ("slide", "lift") and gap < 0.016:
                return "MISSED_GRASP", None
            if self.wait >= 10 and (
                kind == "press" or (gap > 0.059 if kind == "seat" else 0.021 < gap < 0.055)
            ):
                self.phase = 3 if kind == "slide" else 4
                self.wait = 0
        elif self.phase == 3:
            if not self.wait and gap < 0.017:
                return "HANDLE_SLIP", None
            if self.wait or (
                np.linalg.norm(tip[:2] - goal - self.shift[:2]) < 0.004 and speed < 0.29
            ):
                self.wait += 1
                if self.wait >= 8 and gap > 0.059:
                    self.phase = 4
        elif self.phase == 4:
            if kind == "lift" and gap < 0.018:
                return "DROPPED", None
            if tip[2] > 0.773 and speed < 0.30:
                if kind == "lift":
                    return ("SUCCESS" if 0.021 < gap < 0.055 else "WRONG_GRIP"), None
                self.phase = 5
        elif np.linalg.norm(tip - REST) < 0.005 and speed < 0.23:
            return ("SUCCESS" if gap > 0.058 else "WRONG_GRIP"), None
        feat = np.r_[np.r_[goal, 0.0] - self.ref, REST - self.ref, self.shift, 1.0]
        command = feat @ self.net.p[kind][self.phase]
        if self.phase == 3 and self.wait:
            command[3] = 0.033
        v = command[:3]
        limit = 0.003 if self.phase == 3 else 0.008
        # Slow the last 22 mm to keep a stem from catching the lip during release.
        if kind == "seat" and self.phase == 1 and tip[2] < 0.71:
            limit = 0.0017
        self.ref += v / max(1.0, np.linalg.norm(v) / limit, abs(v[2]) / 0.0042)
        self.ref = np.clip(self.ref, tip - 0.018, tip + 0.018)
        result = np.r_[self.net.joint.joints(self.ref), command[3]]
        if not np.isfinite(result).all():
            return "INVALID_OUTPUT", None
        return None, result
