"""Direct, recurrent RGB-to-joint policy. Inference has no simulator or IK handle."""

from pathlib import Path
from time import perf_counter

import numpy as np

from .servo import LABELS, SHAPES, ServoNet

BASIS = 37
CLOCK = np.linspace(0, 108, BASIS)
HORIZON = int(CLOCK[-1]) + 1
POWERS = np.array([(i, j) for i in range(5) for j in range(5 - i)])
SCHEMA = "taku-direct-v1"
LAYERS = {
    **SHAPES,
    "readout": (2, 65, 2),
    "memory": (2, 17),
    "motor": (2, BASIS, len(POWERS), 9),
    "feedback": (2, 16, 9),
}


def clock_features(t):
    phi = np.exp(-0.5 * ((np.asarray(t)[..., None] - CLOCK) / 1.8) ** 2)
    return phi / phi.sum(-1, keepdims=True).clip(1e-20)


def features(code):
    return np.prod(np.asarray(code)[..., None, :] ** POWERS, axis=-1)


def pooled(attention):
    objects = attention[:, :, :3].sum(-1)
    return np.r_[objects.reshape(8, 16, 8, 16).mean((1, 3)).ravel(), 1.0]


def sensor_vector(q, dq, width):
    return np.r_[q, dq, width / 0.066]


class DirectNet(ServoNet):
    """Learned visual memory and two sensor-conditioned radial basis motor heads."""

    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if data["schema"].item() != SCHEMA or tuple(data["labels"]) != LABELS:
                raise ValueError("Incompatible direct policy")
            self.params = {}
            for name, shape in LAYERS.items():
                x = data[name].astype(np.float32)
                if x.shape != shape or not np.isfinite(x).all() or np.max(abs(x)) > 1000:
                    raise ValueError(f"Invalid direct policy layer {name}")
                self.params[name] = x

    def forward(self, rgb, sensors, target, t, previous):
        index = LABELS.index(target)
        s = int(index >= 3)
        p = self.params
        coords, mass, heat = self.encode(rgb)
        if s:
            estimate = pooled(heat) @ p["readout"][index - 3]
            code = np.array([np.tanh(estimate[0]), 1.0 if index == 3 else -1.0])
            invalid = estimate[1] > 0
        else:
            code = (coords[index] - [0.18, -0.19]) / [0.04, 0.12]
            invalid = False
        code = np.clip(code, -1.4, 1.4)
        gate_input = np.r_[1.0, t / 100, sensors]
        gate = 1 / (1 + np.exp(-np.clip(gate_input @ p["memory"][s], -40, 40)))
        state = code if previous is None else previous + gate * (code - previous)
        weights = clock_features(t) @ p["motor"][s].reshape(BASIS, -1)
        nominal = features(state) @ weights.reshape(len(POWERS), 9)
        feedback = np.r_[nominal[:7] - sensors[:7], sensors[7:], 1.0]
        action = nominal + feedback @ p["feedback"][s]
        return action, state, float(gate), float(mass[index]), invalid


class DirectMotion:
    """One policy forward pass per command, with only generic runtime watchdogs."""

    phase = "policy"
    command = xy = None

    def __init__(self, skill, target, encoder):
        self.skill, self.target, self.encoder = skill, target, encoder
        self.frames = self.updates = self.missing = 0
        self.tracking = "ready"
        self.rgb = self.memory = None
        self.inference_ms = 0.0
        self.stop_score = self.gate = 0.0

    def step(self, sensors):
        if self.rgb is None:
            self.missing += 1
            return ("CAMERA_TIMEOUT" if self.missing >= 5 else None), None
        self.missing = 0
        start = perf_counter()
        action, self.memory, self.gate, mass, full = self.encoder.forward(
            self.rgb, sensors, self.target, self.frames, self.memory
        )
        self.rgb = None
        self.inference_ms = (perf_counter() - start) * 1000
        self.frames += 1
        self.updates += 1
        self.tracking = "inference"
        width = sensors[-1] * 0.066
        if self.frames == 1:
            if (0.032 < width < 0.052) == (self.skill == "pick"):
                return "CHECK_GRIPPER", None
            if mass < 70:
                return "TARGET_NOT_VISIBLE", None
            if self.skill == "pick" and abs(self.memory[0]) >= 1.4:
                return "OUT_OF_BOUNDS", None
            if full:
                return "NO_VISIBLE_SLOT", None
        if not np.isfinite(action).all():
            return "NONFINITE_ACTION", None
        self.stop_score = float(action[8])
        if self.stop_score > 0.5:
            # Postcondition check can flag a failed claim. It cannot issue a motion.
            ok = 0.032 < width < 0.052 if self.skill == "pick" else width > 0.054
            return ("SUCCESS" if ok else "CHECK_GRIPPER"), None
        if self.frames >= HORIZON:
            return "TIMEOUT", None
        return None, action[:8]
