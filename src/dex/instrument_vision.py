"""RGB features for the patch panel. The two cyan dots provide scale and origin."""

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("checkpoints") / "instrument" / "skills.npz"
SCHEMA = "taku-instrument-v1"


def pixels(rgb, p):
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 256 x 256 RGB")
    crop = rgb[:, 52:229].astype(np.float32) / 255
    logits = np.maximum(crop @ p["conv"] + p["bias"], 0) @ p["classes"] + p["prior"]
    labels = logits.argmax(2)
    # A saturated panel can share a tag's hue. Enforce the minimum reflectance
    # of the bright inlay, including at the lowest training illumination.
    labels[crop.max(2) < 0.59] = 0
    centers = np.full((8, 2), np.nan)
    for i in range(8):
        mask = labels == min(i + 1, 7)
        if i == 2:
            mask[:100] = False
            mask[157:] = False
            mask[:, :72] = False
            # Prefer the dense, high-confidence inlay over a broad patch of
            # low-confidence purple paint. Estimate the margin from its core.
            margin = logits[:, :, 3] - logits[:, :, 0]
            scores = margin[mask]
            if len(scores) < 44:
                continue
            mask &= margin >= max(1.0, 0.55 * np.partition(scores, -32)[-32])
        elif i == 5:
            mask[87:169] = False
            mask[:, :76] = False
        if i == 6:
            mask[:172] = False
        if i == 7:
            mask[84:] = False
        ys, xs = np.nonzero(mask & (mask.sum(0) >= 4) & (mask.sum(1) >= 4)[:, None])
        if len(xs) < 44:
            continue
        near = (abs(xs - np.median(xs)) <= 9) & (abs(ys - np.median(ys)) <= 10)
        xs, ys = xs[near], ys[near]
        if len(xs) < 44 or np.ptp(xs) < 6 or np.ptp(ys) < 7:
            continue
        centers[i] = [52.5 + np.mean(xs), 0.5 + np.mean(ys)]
    return centers


def design(uv):
    a, b = uv[-2:]
    scale = a[1] - b[1]
    if not 180 < scale < 232 or abs(a[0] - b[0]) > 3:
        return np.full((6, 14), np.nan)
    x, y = ((uv[:6] - (a + b) * 0.5) / scale).T
    height = np.array([0.0262, 0.0573, 0.013, 0.0573, 0.03235, 0.0343])
    return np.column_stack((x, y, x * x, x * y, y * y, x**3, height * x, height * y, np.eye(6)))


def detect(rgb, p):
    return design(pixels(rgb, p)) @ p["map"]
