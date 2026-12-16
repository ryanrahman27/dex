"""Compact differentiable visual servo, exported for dependency-free NumPy inference."""

import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from PIL import Image

from .vision import TABLE, Unseen, VisualMotion

SIZE = 128
LABELS = ("blue", "green", "red", "left", "right")
SCHEMA = "taku-servo-v1"
SHAPES = {"conv": (27, 16), "bias": (16,), "head": (16, 6), "offset": (6,), "action": (2, 5, 2)}
AXIS = (np.arange(SIZE, dtype=np.float32) + 0.5) / SIZE - 0.5


def servo_view(renderer, data):
    """Rasterize the low-poly robot, including finger occlusions. RGB only."""
    option = mj.MjvOption()
    option.geomgroup[2] = 0
    option.geomgroup[3] = 1
    renderer.update_scene(data, camera="servo", scene_option=option)
    flags = renderer.scene.flags
    shadow = mj.mjtRndFlag.mjRND_SHADOW
    previous = flags[shadow]
    try:
        flags[shadow] = 0
        image = renderer.render()
    finally:
        flags[shadow] = previous
    h, w = image.shape[:2]
    if (h, w) == (SIZE, SIZE):
        return image
    start = (w - h) // 2
    return np.asarray(
        Image.fromarray(image[:, start : start + h]).resize((SIZE, SIZE), Image.Resampling.BOX)
    )


class ServoNet:
    """3x3 CNN, spatial attention and continuous XY action head."""

    def __init__(self, path):
        spec = json.loads(Path(path).read_text())
        if spec["schema"] != SCHEMA or tuple(spec["labels"]) != LABELS or spec["size"] != SIZE:
            raise ValueError("Incompatible servo network")
        self.params = {}
        for name, shape in SHAPES.items():
            x = np.asarray(spec["weights"][name], dtype=np.float32)
            if x.shape != shape or not np.isfinite(x).all() or np.max(abs(x)) > 100:
                raise ValueError("Invalid servo weights")
            self.params[name] = x

    def encode(self, rgb):
        if rgb.shape != (SIZE, SIZE, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected a 128 x 128 RGB frame")
        p = self.params
        x = np.pad(rgb.astype(np.float32) / 255, ((1, 1), (1, 1), (0, 0)))
        # Flatten the small receptive fields in HWC order, as in the training export.
        grid = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(0, 1))
        patches = grid.transpose(0, 1, 3, 4, 2).reshape(-1, 27)
        pre = patches @ p["conv"] + p["bias"]
        hidden = np.maximum(pre, 0.1 * pre)
        scores = hidden @ p["head"] + p["offset"]
        probs = np.exp(scores - scores.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        attention = (probs[:, :5] ** 2).reshape(SIZE, SIZE, 5)
        rows, cols = attention.sum(1), attention.sum(0)
        mass = rows.sum(0)
        uv = np.stack([AXIS @ cols, AXIS @ rows], axis=-1) / np.maximum(mass[:, None], 1)
        u, v = uv.T
        features = np.stack([u, v, u * v, v * v, np.ones_like(u)], axis=1)
        xy = np.concatenate([features[:3] @ p["action"][0], features[3:] @ p["action"][1]])
        return xy, mass, attention

    def predict(self, rgb, tip):
        xy, mass, _ = self.encode(rgb)
        return xy - tip[:2], mass


class ServoMotion(VisualMotion):
    """Track during approach, latch the last reliable command for contact."""

    def __init__(self, skill, target, params, encoder):
        super().__init__(skill, target, params)
        self.encoder = encoder
        self.frames = self.updates = self.missing = 0
        self.inference_ms = 0.0
        self.slot = None
        self.tracking = "waiting"

    def transition(self, phase):
        # A wrist over a tray can hide the next block. At the starting hover
        # the approach is unobstructed and we can acquire immediately.
        if phase == "look" and self.skill == "pick" and self.initial[0] < 0.24:
            phase = "observe"
        super().transition(phase)

    def step(self, enc):
        if self.rgb is None:
            self.missing += 1
            return ("CAMERA_TIMEOUT" if self.missing >= 5 else None), None, None
        self.missing = 0
        return super().step(enc)

    def feedback(self, enc):
        start = perf_counter()
        delta, mass = self.encoder.predict(self.rgb, enc.tip)
        self.inference_ms = (perf_counter() - start) * 1000
        self.frames += 1
        if self.phase in ("clear", "look"):
            self.tracking = "positioning"
            return
        if self.phase in ("grip", "lift", "settle") or (
            self.phase == "lower" and enc.tip[2] < TABLE + 0.047
        ):
            # The fingers and carried block now occlude the reference surface.
            self.tracking = "contact"
            return
        index = LABELS.index(self.target)
        pick = self.skill == "pick"
        threshold = 120 if pick else 750
        if mass[index] < threshold:
            raise Unseen("TARGET_NOT_VISIBLE")
        reference = enc.tip[:2] + delta[index]
        if not pick:
            if self.slot is None:
                for offset in (0.028, -0.028):
                    distance = np.linalg.norm(delta[:3] - (delta[index] + [offset, 0]), axis=1)
                    if not np.any((mass[:3] > 85) & (distance < 0.038)):
                        self.slot = offset
                        break
                if self.slot is None:
                    raise Unseen("NO_VISIBLE_SLOT")
            reference[0] += self.slot
        if not (0.145 < reference[0] < 0.345 and -0.335 < reference[1] < -0.045):
            raise Unseen("OUT_OF_BOUNDS")
        if self.xy is None:
            self.xy = reference
            self.transition("align")
        elif pick:
            if self.phase == "lower" and np.linalg.norm(reference - self.xy) > 0.012:
                self.transition("align")
            self.xy = reference
        elif (
            np.linalg.norm(enc.tip[:2] - self.xy) > 0.065
            and np.linalg.norm(reference - self.xy) < 0.006
        ):
            # Once above the tray the carried block skews its visible center.
            # Keep the last unobstructed estimate for the final approach.
            self.xy += 0.1 * (reference - self.xy)
        else:
            self.tracking = "occluded"
            return
        self.tracking = "tracking"
        self.updates += 1
