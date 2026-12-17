"""NumPy inference for the frozen Isaac Lab selector policy. Inputs are RGB and hand sensors."""

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).parent / "checkpoints" / "rotary" / "weights.npz"
LOCATOR = WEIGHTS.with_name("locator.npz")


class Locator:
    """Run the small heatmap network on CPU with folded batch normalization."""

    def __init__(self, path=LOCATOR):
        with np.load(path, allow_pickle=False) as data:
            w = dict(data)
        self.coords = w["locator.coords"]
        self.layers = []
        for i in range(0, 24, 3):
            key = f"locator.net.{i + 1}."
            gain = w[key + "weight"] / np.sqrt(w[key + "running_var"] + 1.0e-5)
            bias = w[key + "bias"] - gain * w[key + "running_mean"]
            kernel = w[f"locator.net.{i}.weight"] * gain[:, None, None, None]
            self.layers.append((kernel.reshape(len(gain), -1).T.copy(), bias, 4 if i < 6 else 3))
        self.output = w["locator.net.24.weight"].ravel()

    def __call__(self, x):
        h = ((x - x.mean()) / max(x.std(ddof=1), 0.05))[:, :, None]
        for weights, bias, width in self.layers:
            stride = 2 if width == 4 else 1
            padded = np.pad(h, ((1, 1), (1, 1), (0, 0)))
            regions = np.lib.stride_tricks.sliding_window_view(padded, (width, width), axis=(0, 1))[
                ::stride, ::stride
            ]
            rows, cols = regions.shape[:2]
            h = (regions.reshape(rows * cols, -1) @ weights + bias).reshape(rows, cols, -1)
            h /= 1 + np.exp(-h.clip(-60, 60))
        logits = h.reshape(-1, len(self.output)) @ self.output
        p = np.exp(logits - logits.max())
        return p @ self.coords / p.sum()


class Rotary:
    def __init__(self, path=WEIGHTS, locate=False):
        with np.load(path, allow_pickle=False) as data:
            self.weights = dict(data)
        self.locator = Locator() if locate else None
        if locate:
            # Keep the outer samples clear of the reflective rim under parallax.
            self.weights["reader.grid"] *= 0.94
        self.reset()

    def reset(self):
        self.ref = 0.0
        self.prev = np.zeros(2, np.float32)
        self.inward = 0.0

    def read(self, rgb, center=None, scale=1.0):
        if rgb.shape != (96, 96, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected one 96 × 96 uint8 RGB image")
        w = self.weights
        x = rgb.mean(axis=-1, dtype=np.float32) / 255
        # Bilinear sample with the same half-pixel convention as torch.grid_sample.
        uv = (w["reader.grid"] * scale + 1) * 48 - 0.5
        if center is not None:
            uv += center
            np.clip(uv, 0, 94.999, out=uv)
        if self.locator:
            uv += self.locator(x)
            np.clip(uv, 0, 94.999, out=uv)
        i, j = uv.astype(int).transpose(2, 0, 1)
        u, v = (uv - np.floor(uv)).transpose(2, 0, 1)
        signal = (1 - v) * ((1 - u) * x[j, i] + u * x[j, i + 1]) + v * (
            (1 - u) * x[j + 1, i] + u * x[j + 1, i + 1]
        )
        signal -= signal.mean(-1, keepdims=True)
        signal /= np.sqrt(np.mean(signal**2) + 0.0003)
        h = np.vstack([signal, abs(signal)])
        for k, d in ((0, 1), (2, 1), (4, 2), (6, 1)):
            key = f"reader.conv.{k}."
            weight = w[key + "weight"]
            width = weight.shape[-1]
            indexes = (np.arange(128)[:, None] + d * (np.arange(width) - width // 2)) % 128
            cols = h[:, indexes]
            h = np.einsum("ock,ctk->ot", weight, cols) + w[key + "bias"][:, None]
            if k < 6:
                h /= 1 + np.exp(-h.clip(-60, 60))
        prob = np.exp(h[0] - h.max())
        x, y = prob @ w["reader.rays"]
        return float(np.arctan2(y, x))

    def act(self, rgb, goal, yaw, speed, half_gap):
        """Return a wrist setpoint, inward travel per pad and the visual estimate, in SI units."""
        estimate = self.read(rgb)
        return self.command(estimate, goal, yaw, speed, half_gap)

    def command(self, estimate, goal, yaw, speed, half_gap):
        e = goal - estimate
        h = np.array(
            [
                e,
                np.tanh(8 * e),
                yaw,
                speed * 0.2,
                (half_gap - 0.024) * 90,
                (self.ref - yaw) * 10,
                *self.prev,
            ],
            np.float32,
        )
        for k in (0, 2, 4):
            key = f"actor.{k}."
            h = self.weights[key + "weight"] @ h + self.weights[key + "bias"]
            if k < 4:
                h = np.where(h > 0, h, np.expm1(h.clip(max=0)))
        self.prev = h.clip(-1, 1)
        self.ref = float(np.clip(self.ref + 0.108 * self.prev[0], -2.8, 2.8))
        target = (self.prev[1] + 1) * 0.0115
        self.inward += float(np.clip(target - self.inward, -0.003, 0.003))
        return self.ref, self.inward, estimate
