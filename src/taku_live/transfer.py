"""Learned destination tracking, release and obstruction response for one transfer."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .adaptive import ORIGIN, QUADRATIC, QUARTIC, SPAN, basis, pixel_features, policy_features
from .servo import SIZE

SCHEMA = "taku-transfer-v1"
TRANSFER = Path(__file__).with_name("checkpoints") / "reactive" / "transfer.npz"
TRAYS = {"left": np.array([0.10, 0.50, 0.57]), "right": np.array([0.86, 0.46, 0.12])}
OFFSET = 0.034
SHAPES = {
    "mapping": (2, 6, 2),
    "occupancy": (73, 2),
    "q0": (7,),
    "encode": (36, 3),
    "decode": (35, 7),
    "heads": (6, 6, 5),
    "retreat": (6, 5),
    "w1": (12, 48),
    "b1": (48,),
    "w2": (48, 48),
    "b2": (48,),
    "w3": (48, 6),
    "b3": (6,),
    "aw": (5, 24),
    "ab": (24,),
    "bw": (24,),
    "bb": (1,),
}


def tray_descriptor(rgb, name):
    """Extract robust rim extents and a normalized visibility grid from RGB alone."""
    if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 128 x 128 RGB image")
    hue, sat = pixel_features(rgb, TRAYS[name])
    mask = (hue > -0.58) & (sat > 0.39)
    rows = np.flatnonzero(mask.sum(1) >= 12)
    cols = np.flatnonzero(mask.sum(0) >= 6)
    if len(rows) < 15 or len(cols) < 34:
        return None
    t, b = rows[0], rows[-1] + 1
    l, r = cols[0], cols[-1] + 1
    if not (19 <= b - t <= 36 and 44 <= r - l <= 58):
        return None
    u = (l + r - 128) / 128
    v = (t + b - 128) / 128
    spatial = np.array([1, u, v, u * v, u * u, v * v])
    # Integrate through the rim and interior. Occlusion by a settled object
    # changes the pattern of visible tray pixels in one half of this grid.
    integral = np.pad(mask.astype(np.int32).cumsum(1).cumsum(0), ((1, 0), (1, 0)))
    y = np.linspace(t, b, 7).round().astype(int)
    x = np.linspace(l, r, 13).round().astype(int)
    corners = integral[np.ix_(y, x)]
    coverage = np.diff(np.diff(corners, axis=1), axis=0) / np.outer(np.diff(y), np.diff(x))
    return spatial, np.r_[coverage.ravel(), 1.0]


class TransferNet:
    def __init__(self, path=TRANSFER):
        self.params = {}
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != SCHEMA:
                raise ValueError("Invalid transfer schema")
            for key, shape in SHAPES.items():
                v = data[key]
                if v.shape != shape or not np.isfinite(v).all() or np.max(np.abs(v)) > 1e4:
                    raise ValueError(f"Invalid transfer layer {key}")
                self.params[key] = v

    def locate(self, rgb, name):
        features = tray_descriptor(rgb, name)
        if features is None:
            return None
        s, o = features
        p = self.params
        center = s @ p["mapping"][int(name == "right")]
        occ = o @ p["occupancy"]
        return center, 1 / (1 + np.exp(-np.clip(occ, -30, 30)))

    def pose(self, q):
        p = self.params
        return ORIGIN + SPAN * (basis((q - p["q0"]) * 3, QUADRATIC) @ p["encode"])

    def joints(self, xyz):
        p = self.params
        return p["q0"] + basis((xyz - ORIGIN) / SPAN, QUARTIC) @ p["decode"]

    def release_point(self, xy, *, radial=False):
        """Use cycle consistency of the two fitted maps near the reach boundary."""
        goal = np.array([min(xy[0], 0.345), xy[1], 0.692])
        # Keep the requested slot whenever its decoded joint vector predicts
        # a descent below the release gate. Search only within that half-tray.
        direction = ORIGIN[:2] - goal[:2]
        # The fingers spread along the long axis. Preserve clearance from
        # the neighboring slot by favoring depth over lateral corrections.
        if not radial:
            direction[1] *= 0.25
        direction /= max(np.linalg.norm(direction), 1e-6)
        points = np.tile(goal, (11, 1))
        points[:, :2] += np.arange(11)[:, None] * 0.002 * direction
        estimate = self.pose(self.joints(points))
        feasible = (estimate[:, 2] < 0.6945) & (
            np.linalg.norm(estimate[:, :2] - points[:, :2], axis=1) < 0.007
        )
        ids = np.flatnonzero(feasible)
        return points[ids[0], :2].copy() if len(ids) else None

    def infer(self, f):
        p = self.params
        h = np.maximum(f @ p["w1"] + p["b1"], 0)
        h = np.maximum(h @ p["w2"] + p["b2"], 0)
        return int(np.argmax(h @ p["w3"] + p["b3"]))

    def withdraw(self, height, gap, jump, closing, active):
        p = self.params
        f = np.array(
            [
                (height - 0.7) / 0.045,
                (gap - 0.066) / 0.004,
                min(jump / 0.02, 2),
                closing,
                float(active),
            ]
        )
        return bool(np.maximum(f @ p["aw"] + p["ab"], 0) @ p["bw"] + p["bb"][0] > 0)


class ReactivePlace:
    """A recurrent six-head policy. Each invocation emits at most one joint target."""

    phase = "policy"
    command = None
    skill = "place"

    def __init__(self, net, target, *, track=True, projection="clearance"):
        if target not in TRAYS:
            raise ValueError("Unknown tray")
        self.net, self.target = net, target
        self.track = track
        if projection not in ("off", "radial", "clearance"):
            raise ValueError("Unknown release projection")
        self.projection = projection
        self.adjustment = 0.0
        self.mode = self.frames = self.updates = self.missing = self.lost = 0
        self.rgb = self.xy = self.ref = self.slot = self.center = None
        self.gate = self.stop_score = self.opening = self.inference_ms = 0.0
        self.tracking = "ready"

    def step(self, sensors):
        if self.rgb is None:
            self.missing += 1
            return ("CAMERA_TIMEOUT" if self.missing >= 5 else None), None
        start = perf_counter()
        self.missing = 0
        rgb, self.rgb = self.rgb, None
        self.frames += 1
        width = sensors[14] * 0.066
        tip = self.net.pose(sensors[:7])
        if self.ref is None:
            if not 0.023 < width < 0.054:
                return "CHECK_GRIPPER", None
            self.ref = tip.copy()
        if self.opening < 0.1 and self.mode < 2 and width < 0.017:
            return "LOST_GRASP", None
        detection = self.net.locate(rgb, self.target)
        if self.center is None:
            if detection is None:
                return "TARGET_NOT_VISIBLE", None
            self.center, occupied = detection
            if min(occupied) > 0.5:
                return "NO_VISIBLE_SLOT", None
            self.slot = int(occupied[0] > 0.5 or (occupied[1] < 0.5 and self.center[1] < -0.19))
        self.gate = float(self.mode < 2 and tip[2] > 0.713 and detection is not None)
        if self.gate:
            # The ablation freezes only the location. Occupancy and visibility
            # must remain live for the same admission and release criteria.
            if self.track:
                self.center += 0.8 * (detection[0] - self.center)
            self.lost = 0
        elif self.mode < 2 and tip[2] > 0.713:
            self.lost += 1
            if self.lost >= 5:
                return "TRACK_LOST", None
        self.xy = self.center + [0, (self.slot * 2 - 1) * OFFSET]
        if not (0.264 < self.xy[0] < 0.385 and -0.38 < self.xy[1] < -0.003):
            return "OUT_OF_BOUNDS", None
        self.xy[0] = min(self.xy[0], 0.345)
        if self.projection != "off":
            reachable = self.net.release_point(self.xy, radial=self.projection == "radial")
            if reachable is None:
                return "UNREACHABLE", None
            self.adjustment = float(np.linalg.norm(reachable - self.xy))
            self.xy = reachable
        self.tracking = "tray" if self.gate else "release"
        f = policy_features(
            tip, self.xy, width, self.opening, self.mode, np.linalg.norm(sensors[7:14])
        )
        self.mode = self.net.infer(f)
        features = np.r_[self.xy - self.ref[:2], ORIGIN - self.ref, 1.0]
        delta = features @ self.net.params["heads"][self.mode]
        jaw, self.stop_score = map(float, delta[3:])
        self.opening = 0.75 * self.opening + 0.25 * np.clip((jaw - 0.004) / 0.029, 0, 1)
        step = delta[:3]
        self.ref += step / max(1.0, np.linalg.norm(step) / 0.008, abs(step[2]) / 0.004)
        self.ref = np.clip(self.ref, tip - 0.022, tip + 0.022)
        command = np.r_[self.net.joints(self.ref), jaw]
        self.inference_ms = (perf_counter() - start) * 1e3
        self.updates += 1
        if not np.isfinite(command).all():
            return "NONFINITE_ACTION", None
        if self.stop_score > 0.5:
            if width < 0.056:
                return "CHECK_GRIPPER", None
            if detection is None or detection[1][self.slot] < 0.5:
                return "UNCONFIRMED_RELEASE", None
            return "SUCCESS", None
        if self.frames >= 165:
            return "TIMEOUT", None
        return None, command
