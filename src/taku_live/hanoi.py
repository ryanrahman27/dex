"""Legal move search and sensor-only control for three-piece stacking."""

from collections import deque
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from .adaptive import basis

PIECES = ("red", "green", "blue")
PADS = ("A", "B", "C")
HEIGHT = 0.030
LEVEL = 0.654
REST = np.array([0.14, -0.122, 0.778])
ORIGIN = np.array([0.21, -0.19, 0.72])
SPAN = np.array([0.09, 0.18, 0.08])
DECODE = np.array(list(combinations_with_replacement(range(4), 6)))
ENCODE = np.array(list(combinations_with_replacement(range(8), 3)))
WEIGHTS = Path(__file__).with_name("checkpoints") / "hanoi" / "skills.npz"
SCHEMA = "taku-hanoi-v1"


def top(state, col):
    return next((i for i, x in enumerate(state) if x == col), 3)


def legal(state):
    for i, src in enumerate(state):
        if top(state, src) != i:
            continue
        for dst in range(3):
            if i < top(state, dst):
                yield i, dst


def moved(state, i, dst):
    if (i, dst) not in legal(state):
        raise ValueError("Illegal transfer")
    return state[:i] + (dst,) + state[i + 1 :]


def plan(state, goal):
    """Shortest legal sequence for any observed three-station configuration."""
    queue = deque([(state, [])])
    seen = {state}
    while queue:
        current, path = queue.popleft()
        if current == goal:
            return path
        for action in legal(current):
            nxt = moved(current, *action)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, [*path, action]))
    raise ValueError("Invalid goal")


def features(rgb):
    """Color support in an overhead image, including the exposed ends of buried bars."""
    if rgb.shape != (160, 160, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 160x160 RGB")
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    masks = [
        (r > g + 45) & (r > b + 35),
        (g > r + 40) & (g > b + 30),
        (b > r + 38) & (b > g + 32) & (r < g + 15),
    ]
    mark = (np.minimum(r, b) > g + 45) & (r > 100) & (b > 110)
    rows = np.arange(160)[:, None]
    masks += [mark & (rows >= a) & (rows < b) for a, b in ((0, 56), (56, 104), (104, 160))]
    points = []
    for index, mask in enumerate(masks):
        if index >= 3:
            # Antialiased edges can contain isolated violet pixels. Only the
            # station strips have a sustained vertical run of this color.
            mask = mask & (mask.sum(axis=0) >= 8)
        y, x = np.nonzero(mask)
        if len(x) < (7 if index < 3 else 20):
            points.append([np.nan, np.nan])
        else:
            points.append([0.5 * (x.max() + x.min() + 1), 0.5 * (y.max() + y.min() + 1)])
    return np.array(points)


def image_basis(uv, level):
    u, v = (uv - 80) / 60
    return np.array([1, u, v, level, level * u, level * v, u * v, u * u, v * v])


class HanoiNet:
    def __init__(self, path=WEIGHTS):
        self.p = {}
        shapes = {
            "piece": (9, 2),
            "pad": (9, 2),
            "q0": (7,),
            "decode": (len(DECODE), 7),
            "encode": (len(ENCODE), 3),
            "lift": (5, 7, 4),
            "stack": (5, 7, 4),
            "offset": (2, 2),
        }
        with np.load(path, allow_pickle=False) as f:
            if f["schema"].item() != SCHEMA:
                raise ValueError("Unknown stacking checkpoint")
            for key, shape in shapes.items():
                w = f[key]
                if w.shape != shape or not np.isfinite(w).all() or abs(w).max() > 1e4:
                    raise ValueError(f"Invalid stacking layer {key}")
                self.p[key] = w

    def joints(self, xyz):
        return self.p["q0"] + basis((xyz - ORIGIN) / SPAN, DECODE) @ self.p["decode"]

    def pose(self, q):
        return ORIGIN + SPAN * (basis(q - self.p["q0"], ENCODE) @ self.p["encode"])

    def station(self, uv):
        return image_basis(uv, 0) @ self.p["pad"]

    def piece(self, uv, level):
        return image_basis(uv, level) @ self.p["piece"]

    def board(self, rgb):
        uv = features(rgb)
        if not np.all(np.isfinite(uv)):
            raise ValueError("BOARD_OCCLUDED")
        pads = np.stack([self.station(u) for u in uv[3:]])
        state = tuple(int(np.argmin(abs(uv[3:, 1] - v))) for _, v in uv[:3])
        xy = np.stack([self.piece(u, state[i + 1 :].count(state[i])) for i, u in enumerate(uv[:3])])
        if np.any(abs(xy - pads[list(state)]) > [0.039, 0.027]):
            raise ValueError("BOARD_UNCERTAIN")
        return state, pads, xy


class StackSkill:
    """One grasp or one placement. Only RGB, encoder values and symbolic goals enter."""

    def __init__(self, net, skill, piece, col, layer, xy):
        if (
            skill not in ("lift", "stack")
            or piece not in range(3)
            or col not in range(3)
            or layer not in range(3)
        ):
            raise ValueError("Invalid stacking request")
        self.net, self.skill, self.piece, self.col, self.layer = net, skill, piece, col, layer
        self.xy = np.asarray(xy, dtype=float).copy()
        self.ref = None
        self.rgb = None
        self.phase = self.frames = self.locked = self.used = self.missing = 0
        self.track = self.xy.copy()
        self.approach = 0

    def wants_image(self):
        return self.phase == 0 and self.frames % 3 == 0

    def step(self, s):
        lift = self.skill == "lift"
        tip = self.net.pose(s[:7])
        gap = s[14] * 0.066
        speed = np.linalg.norm(s[7:14])
        if self.ref is None:
            if (lift and gap < 0.055) or (not lift and not 0.022 < gap < 0.055):
                return "CHECK_GRIPPER", None
            self.ref = tip.copy()
        if self.wants_image():
            if self.rgb is None:
                self.missing += 1
                return ("CAMERA_TIMEOUT" if self.missing >= 5 else None), None
            self.missing = 0
            pixels = features(self.rgb)
            self.rgb = None
            update = (
                self.net.piece(pixels[self.piece], self.layer)
                if lift
                else self.net.station(pixels[3 + self.col])
            )
            # Ignore partial detections when the closing hand hides the target.
            if np.linalg.norm(update - self.track) < (0.006 if lift else 0.009):
                self.xy += 0.35 * (update - self.xy)
                self.used += 1
        self.frames += 1
        if self.frames > 148:
            return "TIMEOUT", None
        if not (0.207 < self.xy[0] < 0.301 and -0.36 < self.xy[1] < -0.02):
            return "OUT_OF_BOUNDS", None
        goal = np.r_[self.xy + self.net.p["offset"][int(not lift)], LEVEL + self.layer * HEIGHT]
        err = np.linalg.norm(tip[:2] - goal[:2])
        if self.phase == 0:
            if not lift and gap < 0.019:
                return "DROPPED", None
            if err < 0.004 and speed < 0.30 and abs(tip[2] - REST[2]) < 0.005:
                self.phase = 1
        elif self.phase == 1:
            if tip[2] < goal[2] + (0.0125 if lift else 0.0185) and err < 0.006 and speed < 0.25:
                self.phase = 2
        elif self.phase == 2:
            self.locked += 1
            if lift and gap < 0.016:
                return "EMPTY_GRASP", None
            if self.locked >= 9 and ((0.022 < gap < 0.054) if lift else gap > 0.059):
                self.phase = 3
        elif self.phase == 3:
            if lift and gap < 0.019:
                return "DROPPED", None
            if tip[2] > 0.774 and speed < 0.25:
                if lift:
                    return ("SUCCESS" if 0.022 < gap < 0.054 else "CHECK_GRIPPER"), None
                self.phase = 4
        elif np.linalg.norm(tip - REST) < 0.005 and speed < 0.18:
            return ("SUCCESS" if gap > 0.058 else "CHECK_GRIPPER"), None
        feat = np.r_[goal - self.ref, REST - self.ref, 1.0]
        delta = feat @ self.net.p[self.skill][self.phase]
        move = delta[:3]
        self.ref += move / max(1.0, np.linalg.norm(move) / 0.008, abs(move[2]) / 0.0045)
        self.ref = np.clip(self.ref, tip - 0.020, tip + 0.020)
        cmd = np.r_[self.net.joints(self.ref), delta[3]]
        if not np.isfinite(cmd).all():
            return "NONFINITE_ACTION", None
        return None, cmd
