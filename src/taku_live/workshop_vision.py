"""Pointwise RGB encoder and calibrated image-to-bench head. NumPy inference."""

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("checkpoints") / "workshop" / "skills.npz"
SCHEMA = "taku-workshop-v1"


def pixels(rgb, weights):
    if rgb.shape != (192, 192, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 192 x 192 RGB")
    # The station fits in the central image strip. Keep the studio background out.
    x = rgb[17:181, 41:130].astype(np.float32) / 255
    hidden = np.maximum(x @ weights["conv"] + weights["bias"], 0)
    scores = hidden @ weights["classes"] + weights["prior"]
    cls = scores.argmax(axis=2)
    centers = np.full((5, 2), np.nan)
    for i in range(5):
        mask = cls == i + 1
        # The drawer and switch occupy opposite halves of this fixed workcell.
        # Exclude the green indicator lamps from the handle channel.
        if i == 3:
            mask[80:] = False
        if i == 4:
            mask[:108] = False
        rows = mask.sum(1) >= 4
        cols = mask.sum(0) >= 4
        ys, xs = np.nonzero(mask & rows[:, None] & cols[None, :])
        if len(xs) < (68 if i < 3 else 51):
            continue
        # Trim isolated highlights on nearby edges and keep only the dense footprint.
        if i < 3:
            local = (abs(xs - np.median(xs)) <= 9) & (abs(ys - np.median(ys)) <= 9)
            xs, ys = xs[local], ys[local]
            if len(xs) < 80:
                continue
        low = np.array([xs.min(), ys.min()])
        high = np.array([xs.max(), ys.max()])
        if np.max(high - low) > 26 or np.min(high - low) < 7:
            continue
        centers[i] = [41.5, 17.5] + (low + high) * 0.5
    return centers


def design(i, uv):
    x, y = (uv - 96.0) / 60
    return np.array([1.0, x, y, x * x, x * y, y * y, float(i == 3), float(i == 4)])


def locate(rgb, weights):
    uv = pixels(rgb, weights)
    return np.stack([design(i, u) @ weights["map"] for i, u in enumerate(uv)])
