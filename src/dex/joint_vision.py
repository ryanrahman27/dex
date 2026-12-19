"""Calibrated RGB-D observations. Nothing here has access to the simulation state."""

from dataclasses import dataclass

import numpy as np


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def frame(normal):
    z = unit(normal)
    y = unit(np.cross(z, [1, 0, 0]))
    return np.column_stack([np.cross(y, z), y, z])


@dataclass
class Lens:
    origin: np.ndarray
    rotation: np.ndarray
    tangent: float

    def rays(self, size):
        y, x = np.mgrid[:size, :size]
        scale = 2 * self.tangent / size
        return (
            np.stack(
                [(x + 0.5 - size / 2) * scale, (size / 2 - 0.5 - y) * scale, -np.ones_like(x)], -1
            )
            @ self.rotation.T
        )

    def project(self, point):
        local = self.rotation.T @ (point - self.origin)
        return local[:2] * [1, -1] / (-local[2] * 2 * self.tangent)


@dataclass
class Face:
    top: np.ndarray
    axes: np.ndarray
    radius: float

    @property
    def grasp(self):
        return self.top - 0.03135 * self.axes[:, 2]


def reconstruct(depth, lens, center):
    """Recover a circular face near the neural detection from a depth image."""
    size = len(depth)
    rays = lens.rays(size)
    points = lens.origin + depth[..., None] * rays
    y, x = np.mgrid[:size, :size] + 0.5 - size / 2
    cx, cy = center * size
    nearby = (x - cx) ** 2 + (y - cy) ** 2 < (0.084 * size) ** 2
    visible = nearby & (points[..., 2] > 0.711) & (points[..., 2] < 0.778)
    cloud = points[visible]
    if len(cloud) < 110:
        raise ValueError("insufficient surface depth")
    cloud = cloud[cloud[:, 2] > np.quantile(cloud[:, 2], 0.85) - 0.010]
    if len(cloud) < 110:
        raise ValueError("occluded surface")
    # RANSAC on the highest planar face around the image prediction.
    rng = np.random.default_rng(881)
    p, q, r = cloud[rng.integers(len(cloud), size=(3, 96))]
    normal = np.cross(q - p, r - p)
    valid = np.abs(normal[:, 2]) > 0.000055
    normal = normal[valid] / normal[valid, 2, None]
    slopes = np.linalg.norm(normal[:, :2], axis=1) < 0.25
    normal = normal[slopes]
    if not len(normal):
        raise ValueError("no candidate face")
    bias = (normal * p[valid][slopes]).sum(1)
    score = (np.abs(cloud @ normal.T - bias) < 0.00055).sum(0)
    best = score.argmax()
    axis = normal[best]
    c = bias[best]
    for _ in range(3):
        flat = cloud[abs(cloud @ axis - c) < 0.00048]
        if len(flat) < 100:
            raise ValueError("incomplete face")
        a, b, c = np.linalg.lstsq(
            np.column_stack([flat[:, :2], np.ones(len(flat))]), flat[:, 2], rcond=None
        )[0]
        axis = np.array([-a, -b, 1.0])
    axes = frame(axis)
    # Fill raised handles in the silhouette. Interpolate its outside contour
    # at half-pixel boundaries and intersect it with the estimated plane.
    height = points @ axis - c
    mask = (height > -0.00086) & (height < 0.0067) & nearby
    edges = []
    for k in (0, 1):
        first = np.s_[:-1, :] if k == 0 else np.s_[:, :-1]
        last = np.s_[1:, :] if k == 0 else np.s_[:, 1:]
        boundary = (mask[first] != mask[last]) & nearby[first] & nearby[last]
        edges.append((rays[first][boundary] + rays[last][boundary]) * 0.5)
    rays = np.concatenate(edges)
    if len(rays) < 40:
        raise ValueError("partial rim")
    edge = lens.origin + ((c - lens.origin @ axis) / (rays @ axis))[:, None] * rays
    base = flat.mean(0)
    uv = (edge - base) @ axes[:, :2]
    # Trim depth holes and the few occluded pixels before fitting the radius.
    good = np.ones(len(edge), bool)
    for tol in (0.003, 0.0016, 0.0012):
        if good.sum() < 38:
            raise ValueError("rim occluded")
        pieces = uv[good]
        solution = np.linalg.lstsq(
            np.column_stack([2 * pieces, np.ones(len(pieces))]), (pieces**2).sum(1), rcond=None
        )[0]
        center = solution[:2]
        radius = np.sqrt(max(solution[2] + center @ center, 0))
        good = np.abs(np.linalg.norm(uv - center, axis=1) - radius) < tol
    if not 0.016 < radius < 0.027 or good.mean() < 0.60:
        raise ValueError("unexpected rim")
    return Face(base + axes[:, :2] @ center, axes, radius)
