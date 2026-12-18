"""Cross-arm separation from visual meshes, including motion between recorded poses."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

if __package__:
    from .taku import Taku, obj, vec
else:
    from taku import Taku, obj, vec

LINKS = tuple(prefix + str(i) for prefix in ("link", "left_link") for i in range(9))
MARGIN = 0.005


def surfaces(arm, body):
    """The same visual geometry and offsets as Stage.visual."""
    for g in body.findall("geom"):
        if "visual" in g.get("class", ""):
            v, f, _ = obj(arm.meshes[g.get("mesh")])
            yield v + vec(g), f


def cells(vertices, bins=6):
    """Enclose all vertices in tight local boxes. Their convex hull contains every face."""
    v = np.asarray(vertices, float)
    extent = np.maximum(np.ptp(v, axis=0), 1e-10)
    grid = np.minimum(((v - v.min(0)) * bins / extent).astype(int), bins - 1)
    ids = grid @ np.array([1, bins, bins**2])
    lo = np.full((bins**3, 3), np.inf)
    hi = -lo
    np.minimum.at(lo, ids, v)
    np.maximum.at(hi, ids, v)
    keep = np.isfinite(lo[:, 0])
    return (lo[keep] + hi[keep]) / 2, (hi[keep] - lo[keep]) / 2


def separation(lo, hi):
    """Lower bound for each of 9 x 9 inter-arm pairs, using world separating planes."""
    a, b = np.split(lo, 2, axis=-2)
    c, d = np.split(hi, 2, axis=-2)
    return np.maximum(
        b[..., None, :, :] - c[..., :, None, :], a[..., :, None, :] - d[..., None, :, :]
    ).max(axis=-1)


class Clearance:
    def __init__(self, arms):
        self.arms = [arms["right"], arms["left"]]
        self.boxes, radii = [], []
        self.triangles = 0
        for arm in self.arms:
            for b in arm.links:
                vertices = []
                for v, f in surfaces(arm, b):
                    vertices.append(v)
                    self.triangles += len(f)
                vertices = np.vstack(vertices)
                self.boxes.append(cells(vertices))
                radii.append(np.linalg.norm(vertices, axis=1).max())
        self.radii = np.asarray(radii)

    def bounds(self, p, r):
        lows, highs = [], []
        for j, (centers, half) in enumerate(self.boxes):
            axes = r[..., j, :, :].swapaxes(-2, -1)
            mid = centers @ axes
            delta = half @ abs(axes)
            lows.append((mid - delta).min(axis=-2))
            highs.append((mid + delta).max(axis=-2))
        return p + np.stack(lows, axis=-2), p + np.stack(highs, axis=-2)

    def check_target(self, command):
        """Predict with commanded joint angles and jaw travel only, before motor dispatch."""
        poses = []
        for arm, part in zip(self.arms, np.split(command, 2)):
            poses.extend(arm.forward(np.deg2rad(part[:7]), part[8]))
        p, r = map(np.asarray, zip(*poses))
        gap = float(separation(*self.bounds(p, r)).min())
        if not np.isfinite(gap) or gap < MARGIN:
            raise ValueError("Insufficient cross-arm clearance for the proposed joint targets")
        return gap

    def verify(self, p, r, *, swap=None):
        """Fail closed on any unresolved interval or damaged transform."""
        n = len(p)
        if n < 2 or p.shape != (n, 18, 3) or r.shape != (n, 18, 3, 3):
            raise ValueError("Incomplete arm trajectory")
        if not (
            np.isfinite(p).all()
            and np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-6)
            and np.allclose(np.linalg.det(r), 1.0, atol=1e-6)
        ):
            raise ValueError("Invalid rigid transforms")
        bounds = [self.bounds(p[i : i + 256], r[i : i + 256]) for i in range(0, n, 256)]
        lo, hi = (np.concatenate(z) for z in zip(*bounds))
        # With linear translation and shortest-arc rotation, the distance of a
        # vertex from its endpoint chord is bounded by max |x''(t)| / 8.
        # Union the boxes over the interval and inflate by that curvature bound.
        cos = ((r[:-1] * r[1:]).sum(axis=(-1, -2)) - 1) / 2
        pad = (self.radii * np.arccos(np.clip(cos, -1, 1)) ** 2 / 8 + 1e-6)[..., None]
        gaps = separation(np.minimum(lo[:-1], lo[1:]) - pad, np.maximum(hi[:-1], hi[1:]) + pad)
        t, a, b = map(int, np.unravel_index(gaps.argmin(), gaps.shape))
        unresolved = int(np.count_nonzero(gaps.min(axis=(1, 2)) < MARGIN))
        result = {
            "samples": n,
            "intervals": n - 1,
            "unresolved_intervals": unresolved,
            "lower_bound_mm": float(np.floor(gaps.min() * 1e5) / 100),
            "tightest_interval_start": t,
            "pair": [LINKS[a], LINKS[9 + b]],
            "passed": unresolved == 0,
        }
        if swap is not None and swap.any():
            segment = gaps[swap[1:] | swap[:-1]]
            result["swap_lower_bound_mm"] = float(np.floor(segment.min() * 1e5) / 100)
        return result


def load_trace(path):
    if path.is_file():
        return np.load(path, allow_pickle=False)
    with gzip.open(path.with_suffix(".npy.gz"), "rb") as trace:
        return np.load(trace, allow_pickle=False)


def audit(directory, film=None, *, triangles=False):
    from taku_live.console_score import load_take

    ep = load_take(directory)
    frames = ep["frames"]
    guard = Clearance({s: Taku(dual=True, side=s) for s in ("left", "right")})
    paired = {i for i, m in enumerate(ep["performance"]["moves"]) if m["control"] == "bassSwap"}
    swap = np.array([f["segment"] in paired for f in frames])
    if triangles:
        from experiments.isaac.mesh_audit import TriangleAudit

        checker = TriangleAudit(guard.arms, LINKS, surfaces)

    def check(p, r, mask):
        result = guard.verify(p, r, swap=mask)
        if triangles:
            result["mesh_test"] = checker.check(p, r)
            result["passed"] &= result["mesh_test"]["intersections"] == 0
        return result

    stride = ep["physics_substeps"]
    trace = load_trace(directory / "arm-transforms.npy")
    if stride < 1 or trace.shape != (len(frames) * stride, 18, 4, 4):
        raise ValueError("Incomplete physics trace")
    p, r = trace[:, :, 3, :3], trace[:, :, :3, :3].swapaxes(-1, -2)
    for j, k in enumerate(LINKS):
        pos, rot = zip(*(f["poses"][k] for f in frames))
        if not (
            np.array_equal(p[stride - 1 :: stride, j], pos)
            and np.array_equal(r[stride - 1 :: stride, j], rot)
        ):
            raise ValueError("Wrong physics trace")
    report = {
        "scope": "All 81 cross-arm link pairs, including both jaws and wrists",
        "triangles": guard.triangles,
        "minimum_required_mm": MARGIN * 1000,
        "method": "Projected mesh envelopes over linear translation and shortest-arc rotation between samples",
        "physics": check(p, r, np.repeat(swap, stride)),
        "physics_hz": 30 * stride,
    }
    if film:
        from experiments.isaac.film_motion import pose_clock, read_rows, resample

        metadata = json.loads((film / "clock.json").read_text())
        shots = json.loads((film / "shots.json").read_text())
        positions = pose_clock(frames, read_rows(directory), metadata["fps"])
        if len(shots) != metadata["frames"] or not np.array_equal(positions, [s[2] for s in shots]):
            raise ValueError("Wrong replay clock")
        poses = resample(frames, positions)
        view = load_trace(film / "rendered-arms.npy")
        if view.shape != (len(shots), 18, 4, 4):
            raise ValueError("Incomplete rendered trace")
        p, r = view[:, :, 3, :3], view[:, :, :3, :3].swapaxes(-1, -2)
        # USD writes a float quaternion. Near identity its real part may round
        # to one. Check the resulting displacement in metres on each shell.
        deviation = 0.0
        for j, k in enumerate(LINKS):
            pos, rot = poses[k]
            translation = np.linalg.norm(p[:, j] - pos, axis=1)
            rotation = np.linalg.norm(r[:, j] - rot, ord=2, axis=(1, 2))
            bound = float(np.max(translation + guard.radii[j] * rotation))
            if not np.isfinite(bound) or bound > 0.0001:
                raise ValueError(f"Rendered transform differs from replay for {k}")
            deviation = max(deviation, bound)
        # Always test the actual stage transforms, including the rounding above.
        report["replay"] = check(p, r, swap[positions.round().astype(int)])
        report["replay"]["pose_rounding_bound_mm"] = float(np.ceil(deviation * 1e6) / 1000)
        report["replay_fps"] = metadata["fps"]
    report["passed"] = report["physics"]["passed"] and (not film or report["replay"]["passed"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--film", type=Path)
    parser.add_argument("--out", type=Path, help="Optional JSON report. Defaults to stdout only.")
    parser.add_argument(
        "--triangles",
        action="store_true",
        help="Also check non-adjacent visual meshes with python-fcl",
    )
    args = parser.parse_args()
    report = audit(args.directory, args.film, triangles=args.triangles)
    result = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(result + "\n")
    print(result)
    if not report["passed"]:
        raise SystemExit(1)
