"""Task-space primitives. Only camera landmarks and joint encoders enter this module."""

from dataclasses import dataclass

import numpy as np

from .hanoi import HanoiNet
from .instrument_scene import PARK, SPAN, STROKE
from .instrument_vision import SCHEMA, WEIGHTS, detect

SHAPES = {
    "conv": (3, 24),
    "bias": (24,),
    "classes": (24, 8),
    "prior": (8,),
    "map": (14, 2),
    "motor": (4, 7, 4),
    "params": (8,),
}
NAMES = ("dial", "fader", "plug")
OPEN = 0.033


def check(goals):
    if not isinstance(goals, (list, tuple)) or not 1 <= len(goals) <= 12:
        raise ValueError("Expected one to twelve operations")
    for name, value in goals:
        if (
            name not in NAMES
            or type(value) is not int
            or not 0 <= value <= 100
            or (name == "plug" and value not in (0, 100))
        ):
            raise ValueError("Expected dial or fader 0–100, plug 0 or 100")
    return goals


class Policy:
    def __init__(self, path=WEIGHTS):
        self.joint = HanoiNet()
        self.p = {}
        with np.load(path, allow_pickle=False) as f:
            if f["schema"].item() != SCHEMA:
                raise ValueError("Unknown instrument checkpoint")
            for k, shape in SHAPES.items():
                w = f[k]
                if w.shape != shape or not np.isfinite(w).all() or abs(w).max() > 1e4:
                    raise ValueError(f"Invalid tensor {k}")
                self.p[k] = w

    def see(self, rgb):
        return detect(rgb, self.p)

    def control(self, stroke, reference, s):
        """Execute one 40 ms tick of an arbitrary primitive. Carry reference to the next tick."""
        validate([stroke])
        if s.shape != (15,) or not np.isfinite(s).all():
            raise ValueError("INVALID_SENSORS")
        tip = self.joint.pose(s[:7])
        ref = tip.copy() if reference is None else reference.copy()
        goal = stroke.waypoint(ref)
        head = HEAD[stroke.kind]
        x = np.r_[goal - ref, tip - ref, stroke.aperture]
        u = x @ self.p["motor"][head]
        limit = (0.008, 0.004, 0.0027, 0.00165)[head]
        ref += u[:3] / max(1, np.linalg.norm(u[:3]) / limit)
        ref = np.clip(ref, tip - 0.017, tip + 0.017)
        command = np.r_[self.joint.joints(ref), u[3]]
        if not np.isfinite(command).all():
            raise ValueError("INVALID_OUTPUT")
        return ref, command


def pair(points, name):
    i = NAMES.index(name) * 2
    a, b = points[i : i + 2]
    if not np.isfinite([a, b]).all():
        raise ValueError("OCCLUDED")
    if name == "dial":
        u = b - a
        if not 0.034 < np.linalg.norm(u) < 0.05:
            raise ValueError("DIAL_UNCERTAIN")
        return b, a
    if name == "fader":
        distance = np.linalg.norm(a - b)
        if not 0.018 < distance < 0.134 or a[0] - b[0] < 0.87 * distance:
            raise ValueError("TRACK_UNCERTAIN")
        return b, a
    if abs(a[1] - b[1]) > 0.054:
        raise ValueError("LEAD_UNCERTAIN")
    return a, b - [0.026, 0]


def reading(points, name):
    a, b = pair(points, name)
    if name == "dial":
        return 50 + 100 * np.arctan2(*(a - b)[::-1]) / SPAN
    if name == "fader":
        return 50 + 100 * (0.076 - np.linalg.norm(a - b)) / STROKE
    if a[0] - b[0] > -0.0235 and abs(a[1] - b[1]) < 0.005:
        return 100
    return 0 if a[0] - b[0] < -0.075 else 50


def radial(angle):
    return np.array([np.cos(angle), np.sin(angle)])


@dataclass
class Stroke:
    kind: str
    end: np.ndarray
    aperture: float
    pivot: np.ndarray | None = None
    turn: float = 0.0

    def waypoint(self, ref):
        if self.pivot is None:
            return self.end
        vec = ref[:2] - self.pivot
        theta = np.arctan2(vec[1], vec[0])
        diff = (self.turn - theta + np.pi) % (2 * np.pi) - np.pi
        # Each arc in the program is shorter than a half turn.
        angle = theta + np.clip(diff, -0.122, 0.122)
        r = np.linalg.norm(self.end[:2] - self.pivot)
        return np.r_[self.pivot + r * radial(angle), self.end[2]]


def program(points, name, target, p, retry=0):
    """Compile the same small vocabulary against different observed mechanisms."""
    check([(name, target)])
    start, pivot = pair(points, name)
    z, pz, close, pclose, arc_bias, line_bias, push, trim = p
    if name == "plug":
        z, close = pz, pclose
        # If the blade has already passed the entrance guides, a straight
        # retry preserves alignment. Rock only when stuck near the lip.
        rock = retry >= 2 and target and pivot[0] - 0.056 < start[0] < pivot[0] - 0.032
        if rock:
            close = -0.002
    down = np.r_[start, z]
    seq = [
        Stroke("reach", np.r_[start, PARK[2]], OPEN),
        Stroke("lower", down, OPEN),
        Stroke("pinch", down, close),
    ]
    if name == "dial":
        a0 = np.arctan2(*(start - pivot)[::-1])
        r = np.linalg.norm(start - pivot)
        a1 = (target / 100 - 0.5) * SPAN
        a1 += np.sign(a1 - a0) * arc_bias / r
        for a in np.linspace(a0, a1, 1 + max(1, int(np.ceil(abs(a1 - a0) / 1.6))))[1:]:
            seq.append(Stroke("arc", np.r_[pivot + r * radial(a), z], close, pivot, a))
    elif name == "fader":
        axis = (pivot - start) / np.linalg.norm(pivot - start)
        foot = pivot + axis * ((target / 100 - 0.5) * STROKE - 0.076)
        if retry:
            # Taper travel compensation during fine corrections.
            line_bias *= min(1.0, abs(reading(points, name) - target) / 5)
        seq.append(
            Stroke(
                "translate",
                np.r_[foot + axis * np.sign((foot - start) @ axis) * line_bias, z],
                close,
            )
        )
    elif target:
        # A skewed blade can wedge against a cheek. Clear the throat before
        # trying a different lateral approach on the next visual correction.
        side = [0, 0.0024, -0.0024][min(retry, 2)]
        carry = z + (0.002 if rock else 0.0)
        if start[0] > pivot[0] - 0.056:
            seq.append(Stroke("back_out", np.r_[pivot[0] - 0.066, start[1], carry], close))
            if rock:
                # Unload the housing and rock it between the flat jaw faces.
                # The blade has already cleared the port.
                for offset in (0.010, -0.010):
                    seq.append(
                        Stroke(
                            "translate", np.r_[pivot[0] - 0.066, start[1] + offset, carry], close
                        )
                    )
        seq.extend(
            [
                Stroke("translate", np.r_[seq[-1].end[0], pivot[1] + side + trim, carry], close),
                Stroke("translate", np.r_[pivot + [-0.052, side + trim], carry], close),
                Stroke("advance", np.r_[pivot + [-0.020 + push, side * 0.50 + trim], z], close),
            ]
        )
    else:
        seq.append(Stroke("translate", np.r_[pivot + [-0.099, 0], z], close))
    dest = seq[-1].end.copy()
    seq.extend(
        [
            Stroke("open", dest, OPEN),
            Stroke("withdraw", np.r_[dest[:2], PARK[2]], OPEN),
            Stroke("park", PARK, OPEN),
        ]
    )
    return validate(seq)


HEAD = {
    "reach": 0,
    "park": 0,
    "lower": 1,
    "withdraw": 1,
    "pinch": 1,
    "open": 1,
    "arc": 2,
    "translate": 2,
    "advance": 3,
    "back_out": 2,
}


def validate(seq):
    if not 1 <= len(seq) <= 32:
        raise ValueError("INVALID_LENGTH")
    for step in seq:
        if step.kind not in HEAD or not -0.004 <= step.aperture <= OPEN:
            raise ValueError("INVALID_PRIMITIVE")
        if step.end.shape != (3,) or not np.all(
            (step.end >= [0.123, -0.38, 0.66]) & (step.end <= [0.313, -0.005, 0.79])
        ):
            raise ValueError("OUT_OF_REACH")
        if step.kind == "arc" and (
            step.pivot is None or not np.isfinite(step.pivot).all() or not np.isfinite(step.turn)
        ):
            raise ValueError("INVALID_ARC")
    return seq


class Actor:
    def __init__(self, net, points, name, target, retry=0):
        self.net, self.name, self.target = net, name, target
        self.action = f"{name} {target}"
        self.points = points.copy()
        self.retry = retry
        self.steps = program(points, name, target, net.p["params"], retry)
        self.index = self.count = self.frames = self.used = 0
        self.settled = 0
        self.tracked = 0
        self.ref = self.rgb = None
        self.abort = None

    @property
    def phase(self):
        return self.steps[self.index].kind

    def step(self, s):
        tip = self.net.joint.pose(s[:7])
        gap = s[14] * 0.066
        if self.ref is None:
            self.ref = tip.copy()
            if gap < 0.056:
                return "NOT_OPEN", None
        if self.rgb is not None:
            fresh = self.net.see(self.rgb)
            self.rgb = None
            if self.phase == "translate" and self.name == "plug" and self.target == 100:
                diff = fresh[5] - self.points[5]
                if 0.0017 < abs(diff[1]) < 0.014 and abs(diff[0]) < 0.002:
                    # Update the approach corridor, insertion and withdrawal together.
                    for step in self.steps[self.index : -1]:
                        step.end[1] += diff[1]
                    self.points[5] = fresh[5]
                    self.tracked += 1
            try:
                a, _ = pair(fresh, self.name)
                if self.index == 0 and np.linalg.norm(a - self.steps[0].end[:2]) < 0.003:
                    updated = 0.65 * self.points + 0.35 * fresh
                    self.steps = program(
                        updated, self.name, self.target, self.net.p["params"], self.retry
                    )
                    self.points = updated
                    self.used += 1
            except ValueError:
                pass
        self.frames += 1
        self.count += 1
        cur = self.steps[self.index]
        kind = cur.kind
        if self.frames > 320:
            return "TIMEOUT", None
        delta = cur.end - self.ref
        reached = np.linalg.norm(delta) < 0.00125
        if kind in ("pinch", "open"):
            done = self.count >= (15 if kind == "pinch" else 10)
        elif kind in ("arc", "translate", "advance", "back_out"):
            self.settled = self.settled + 1 if reached else 0
            done = self.settled >= 5
            if self.count >= 78 or gap < 0.010:
                self.abort = "SLIP" if gap < 0.010 else "JAM"
        else:
            done = (
                reached and np.linalg.norm(cur.end - tip) < 0.005 and np.linalg.norm(s[7:14]) < 0.38
            )
            if self.count > 72:
                return "BLOCKED", None
        if kind == "pinch" and done and not 0.013 < gap < 0.05:
            self.abort = "MISSED"
        if self.abort and kind in ("pinch", "arc", "translate", "advance", "back_out"):
            self.index = len(self.steps) - 3
            self.steps[-3].end = self.ref.copy()
            self.steps[-2].end[:2] = self.ref[:2]
            self.count = 0
        elif done:
            if self.index == len(self.steps) - 1:
                return self.abort or "DONE", None
            self.index += 1
            self.count = 0
            self.settled = 0
        self.ref, command = self.net.control(self.steps[self.index], self.ref, s)
        return None, command
