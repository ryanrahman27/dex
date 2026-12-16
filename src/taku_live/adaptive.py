"""Dual-camera, swatch-conditioned pick actor. No clock or simulator handle."""

from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter

import numpy as np

from .servo import SIZE

SCHEMA = "taku-adaptive-v1"
CHECKPOINT = Path(__file__).with_name("checkpoints") / "adaptive" / "pick.npz"
ORIGIN = np.array([0.225, -0.19, 0.742])
SPAN = np.array([0.09, 0.16, 0.09])
CUBIC = np.array(list(combinations_with_replacement(range(4), 3)))
QUARTIC = np.array(list(combinations_with_replacement(range(4), 4)))
QUADRATIC = np.array(list(combinations_with_replacement(range(8), 2)))
AX = (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE - 0.5
MODES = 6
SHAPES = {
    "matcher": (3,),
    "external": (20, 2),
    "wrist": (20, 2),
    "q0": (7,),
    "decode": (35, 7),
    "encode": (36, 3),
    "w1": (12, 48),
    "b1": (48,),
    "w2": (48, 48),
    "b2": (48,),
    "w3": (48, MODES),
    "b3": (MODES,),
    "heads": (MODES, 6, 5),
}


def basis(x, indices):
    x = np.asarray(x)
    return np.prod(np.concatenate([np.ones((*x.shape[:-1], 1)), x], -1)[..., indices], -1)


def swatch(crop):
    """A full rectangular crop or single RGB swatch is a legitimate appearance prompt."""
    crop = np.asarray(crop, dtype=np.float32)
    if (
        crop.ndim not in (1, 3)
        or crop.shape[-1] != 3
        or not crop.size
        or not np.isfinite(crop).all()
    ):
        raise ValueError("Expected an RGB swatch or crop")
    rows = crop.reshape(-1, 3)
    use = rows[np.ptp(rows, axis=-1) >= np.percentile(np.ptp(rows, axis=-1), 65)]
    color = np.median(use, axis=0)
    if color.max() > 1:
        color = color / 255
    if np.ptp(color) < 0.17 or color.min() < 0 or color.max() > 1:
        raise ValueError("Select a distinctive, saturated object")
    return color


def chroma(rgb):
    x = rgb.astype(np.float32)
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt(np.sum(x * x, -1, keepdims=True) + 1e-8)


def pixel_features(rgb, goal):
    color = chroma(goal)
    sim = np.sum(chroma(rgb) * color, -1)
    saturation = np.ptp(rgb, axis=-1).astype(np.float32) / np.maximum(rgb.max(-1), 1)
    return (sim - 1) * 30, saturation


def attention(rgb, goal, p):
    a, b = pixel_features(rgb, goal)
    score = p[0] * a + p[1] * b + p[2]
    weights = 1 / (1 + np.exp(-np.clip(score, -30, 30)))
    weights = weights**2
    mass = weights.sum((-2, -1))
    uv = np.stack([weights.sum(-2) @ AX, weights.sum(-1) @ AX], -1)
    return uv / np.maximum(1, mass[..., None]), mass


def view_features(uv, height):
    return basis(np.concatenate([uv * 4, np.asarray(height)[..., None]], -1), CUBIC)


def policy_features(tip, xy, width, closing, previous, speed):
    return np.r_[
        (tip[2] - 0.66) / 0.09,
        min(np.linalg.norm(tip[:2] - xy) / 0.03, 2),
        min(np.linalg.norm(tip - ORIGIN) / 0.04, 2),
        width / 0.066,
        closing,
        min(speed, 2),
        np.eye(MODES)[previous],
    ]


class AdaptiveNet:
    def __init__(self, path=CHECKPOINT):
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != SCHEMA:
                raise ValueError("Unknown adaptive policy")
            self.p = {}
            for key, shape in SHAPES.items():
                value = data[key]
                if value.shape != shape or not np.isfinite(value).all() or np.max(abs(value)) > 1e4:
                    raise ValueError(f"Invalid adaptive layer {key}")
                self.p[key] = value

    def pose(self, q):
        return ORIGIN + SPAN * (basis((q - self.p["q0"]) * 3, QUADRATIC) @ self.p["encode"])

    def joints(self, xyz):
        return self.p["q0"] + basis((xyz - ORIGIN) / SPAN, QUARTIC) @ self.p["decode"]

    def locate(self, rgb, goal, tip):
        p = self.p
        uv, mass = attention(rgb, goal, p["matcher"])
        z = (tip[2] - 0.71) / 0.06
        wide = view_features(uv[0], z) @ p["external"]
        close = tip[:2] + view_features(uv[1], z) @ p["wrist"]
        return wide, close, mass

    def infer(self, features):
        p = self.p
        a = np.maximum(0, features @ p["w1"] + p["b1"])
        b = np.maximum(0, a @ p["w2"] + p["b2"])
        return b @ p["w3"] + p["b3"]


class AdaptivePick:
    """Recurrent mixture of feedback controllers with a bounded joint decoder."""

    phase = "policy"
    command = None
    skill = "pick"

    def __init__(self, net, goal, *, retry=False, recovery=None):
        self.net = net
        self.goal = swatch(goal)
        self.allow_retry = retry
        self.recovery = recovery
        self.withdrawing = False
        self.withdrawals = 0
        self.retry_frame = None
        self.mode = self.frames = self.missing = self.updates = self.lost = 0
        self.closing = self.stop_score = self.inference_ms = self.gate = 0.0
        self.rgb = self.wrist = self.xy = self.ref = None
        self.tracking = "ready"

    def step(self, sensors):
        if self.rgb is None or self.wrist is None:
            self.rgb = self.wrist = None
            self.missing += 1
            return ("CAMERA_TIMEOUT" if self.missing >= 5 else None), None
        start = perf_counter()
        self.missing = 0
        rgb = np.stack([self.rgb, self.wrist])
        self.rgb = self.wrist = None
        q = sensors[:7]
        width = sensors[14] * 0.066
        tip = self.net.pose(q)
        if self.ref is None:
            self.ref = tip.copy()
            if width < 0.056 and not (self.retry_frame is not None and width < 0.015):
                return "CHECK_GRIPPER", None
        wide, close, mass = self.net.locate(rgb, self.goal, tip)
        self.frames += 1
        old_xy = None if self.xy is None else self.xy.copy()
        if self.xy is None:
            if mass[0] < 40:
                return "TARGET_NOT_VISIBLE", None
            self.xy = wide
        # The wrist loses spatial context at long range. The table view loses the
        # object between the fingers. Fuse only measurements consistent with the track.
        if self.closing < 0.1:
            reliable = mass[0] > 42 and np.linalg.norm(wide - self.xy) < 0.057 and tip[2] > 0.69
            if reliable:
                self.xy += 0.72 * (wide - self.xy)
            use_wrist = (
                mass[1] > 105
                and np.linalg.norm(self.xy - tip[:2]) < 0.044
                and np.linalg.norm(close - self.xy) < 0.034
            )
            self.gate = float(use_wrist)
            if use_wrist:
                # A second approach can be to a toppled object, with a new
                # height. Rely more on the close view after withdrawing.
                wrist_x = 0.55 if self.withdrawals else 0.28
                self.xy += np.array([wrist_x, 0.82]) * (close - self.xy)
            self.lost = 0 if reliable or use_wrist else self.lost + 1
            if self.lost >= 8:
                return "TRACK_LOST", None
        self.tracking = "wrist" if self.gate else "external"
        self.updates += 1
        if not (0.125 < self.xy[0] < 0.236 and -0.373 < self.xy[1] < -0.007):
            return "OUT_OF_BOUNDS", None
        f = policy_features(
            tip, self.xy, width, self.closing, self.mode, np.linalg.norm(sensors[7:14])
        )
        logits = self.net.infer(f)
        self.mode = int(logits.argmax())
        features = np.r_[self.xy - self.ref[:2], ORIGIN - self.ref, 1.0]
        delta = self.net.p["heads"][self.mode].T @ features
        # Bound the escape maneuver. A toppled object can deflect the open
        # fingers on every approach even after it has stopped moving.
        if self.recovery is not None and (self.withdrawing or not self.withdrawals):
            jump = 0.0 if old_xy is None else np.linalg.norm(self.xy - old_xy)
            retreat = self.recovery.withdraw(tip[2], width, jump, self.closing, self.withdrawing)
            if retreat and self.closing < 0.1:
                self.withdrawals += int(not self.withdrawing)
                self.mode = 0
                self.tracking = "withdrawing"
                delta = features @ self.recovery.params["retreat"]
            self.withdrawing = retreat and self.closing < 0.1
        jaw, self.stop_score = map(float, delta[3:])
        self.closing = 0.75 * self.closing + 0.25 * np.clip((0.033 - jaw) / 0.029, 0, 1)
        advance = delta[:3]
        self.ref += advance / max(1.0, np.linalg.norm(advance) / 0.009, abs(advance[2]) / 0.0048)
        self.ref = np.clip(self.ref, tip - 0.022, tip + 0.022)
        cmd = np.r_[self.net.joints(self.ref), jaw]
        self.inference_ms = (perf_counter() - start) * 1e3
        if not np.isfinite(cmd).all():
            return "NONFINITE_ACTION", None
        if self.stop_score > 0.5:
            # One bounded re-observation after an unmistakably empty close.
            # No simulator state, object teleport or arm reset between attempts.
            if self.allow_retry and self.retry_frame is None and width < 0.015:
                self.retry_frame = self.frames
                self.mode = self.lost = 0
                self.closing = self.gate = self.stop_score = 0.0
                self.xy = self.ref = None
                self.tracking = "retry"
                return None, None
            return ("SUCCESS" if 0.023 < width < 0.054 else "CHECK_GRIPPER"), None
        if self.frames >= self.frame_limit(width):
            return "TIMEOUT", None
        return None, cmd

    def frame_limit(self, width):
        # An ongoing lift can finish within the existing hard retry cap.
        # Never extend the search just because the fingers are still open.
        lifting = self.mode in (3, 4) and self.closing > 0.8 and 0.023 < width < 0.054
        if self.retry_frame is not None or (self.withdrawals and lifting):
            return 220
        return 185 if self.withdrawals else 155
