"""Measure raised handles in a calibrated instrument rack using camera depth."""

import numpy as np

from .console_scene import CENTERS
from .joint_vision import Face


def measure_handle(depth, lens, origin, axes, target, *, palm=False):
    """A mechanical drawing supplies the bay and local axes, not the movable handle pose."""
    if not np.isfinite(depth).any() or np.ptp(depth[np.isfinite(depth)]) < 0.0002:
        raise ValueError("Missing range image")
    points = (
        lens.origin
        - origin
        + lens.rays(len(depth)) * np.where(np.isfinite(depth), depth, 0)[..., None]
    ) @ axes
    xy = CENTERS[target]
    top = 0.041 if target == "key" else 0.056
    dx, dy, dz = np.moveaxis(points - np.r_[xy, top], -1, 0)
    mask = (np.abs(dx) < 0.035) & (np.abs(dy) < (0.064 if target in ("level", "patch") else 0.035))
    mask &= (dz > -0.00065) & (dz < (0.0058 if target == "dial" else 0.0014))
    cloud = points[mask]
    if len(cloud) < 170:
        raise ValueError("Handle occluded")
    lo, hi = np.quantile(cloud[:, :2], [0.005, 0.995], axis=0)
    span = (hi - lo) * 0.5
    if min(span) < 0.0105 or max(span) > 0.029:
        raise ValueError("Invalid handle contour")
    if target in ("patch", "level") and not palm and len(cloud) < 540:
        raise ValueError("Incomplete carriage view")
    pos = (lo + hi) / 2
    if abs(pos[0] - xy[0]) > 0.010 or abs(pos[1] - xy[1]) > (0.038 if target == "level" else 0.029):
        raise ValueError("Inconsistent bay")
    height = np.median(cloud[:, 2])
    return Face(origin + axes @ np.r_[pos, height], axes, float(span[1])), len(cloud)


def pointer(depth, lens, face):
    """Read the raised index by height, even with a metallic or low-contrast finish."""
    valid = np.isfinite(depth) & (depth > 0)
    pts = (lens.origin - face.top + lens.rays(len(depth))[valid] * depth[valid, None]) @ face.axes
    r = np.linalg.norm(pts[:, :2], axis=1)
    mask = (
        (r > face.radius * 0.43)
        & (r < face.radius * 0.96)
        & (pts[:, 2] > 0.0026)
        & (pts[:, 2] < 0.0058)
    )
    if mask.sum() < 28:
        raise ValueError("Index occluded")
    xy = pts[mask, :2]
    x, y = np.mean(xy, axis=0)
    if np.hypot(x, y) < 0.48 * face.radius:
        raise ValueError("Index ambiguous")
    return float(np.arctan2(y, x))
