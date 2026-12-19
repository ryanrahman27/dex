"""Direct joint actions from learned visual feedback and arm encoders."""

from pathlib import Path

import numpy as np

from .rotary import WEIGHTS, Locator, Rotary

DIRECT = Path(__file__).parent / "checkpoints" / "joint"


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Network:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.layers = [(d[f"w{i}"], d[f"b{i}"]) for i in range(int(d["n"]))]
            self.center = d["center"]
            self.scale = d["scale"]

    def __call__(self, x):
        x = ((x - self.center) * self.scale).astype(np.float32)
        for w, b in self.layers[:-1]:
            x = w @ x + b
            x /= 1 + np.exp(np.clip(-x, -50, 50))
        w, b = self.layers[-1]
        return w @ x + b


class Actor:
    """Factorized joint policy. Only sensors and visual estimates enter act()."""

    def __init__(self, root=DIRECT):
        self.reach = Network(root / "reach.npz")
        self.joints = Network(root / "motor.npz")
        self.wide = Locator(root / "survey.npz")
        self.palm = Locator(WEIGHTS.with_name("palm.npz"))
        self.policy = Rotary()
        with np.load(root / "reader.npz", allow_pickle=False) as z:
            self.policy.weights.update({k: z[k] for k in z if k.startswith("reader.")})
        with np.load(root / "starts.npz", allow_pickle=False) as z:
            self.starts = z["q"]

    def act(self, q, position, rotation, face, yaw, withdraw=False):
        offset = face.axes.T @ (face.grasp - position)
        features = np.r_[np.arcsinh(offset / 0.003), float(withdraw)]
        latent = self.reach(features)
        return self.motion(
            q,
            rotation,
            face.axes @ rz(yaw),
            face.axes @ latent[:3] * 0.0375,
            latent[3] > 0,
            withdraw,
        )

    def motion(self, q, rotation, desired, translation, ready, withdraw=False):
        """Shared learned seven-joint head for reaching and in-contact motion."""
        relative = desired @ rotation.T
        angle = np.arccos(np.clip((np.trace(relative) - 1) * 0.5, -1.0, 1.0))
        omega = (relative - relative.T)[[2, 0, 1], [1, 2, 0]] * 0.5
        omega *= min(0.105, angle) / max(np.sin(angle), 1.0e-8)
        features = np.r_[translation, omega]
        initial = self.joints(q).reshape(7, 6) @ features
        # Midpoint integration of the learned velocity field reduces curvature
        # error during fast wrist rotation.
        change = self.joints(q + 0.5 * initial).reshape(7, 6) @ features
        return change * min(1.0, 0.14 / max(np.max(np.abs(change)), 1.0e-8)), bool(
            ready and (withdraw or angle < 0.025)
        )
