"""Offline sampling of measured bimanual poses on the recorded audio clock."""

import gzip
import json

import numpy as np

from taku_live.console_radio import HZ


def read_rows(record):
    path = record / "timeline.jsonl"
    with path.open() if path.is_file() else gzip.open(record / "timeline.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def pose_clock(frames, rows, fps):
    """Dejitter packet arrival times inside gestures, holding between gestures.

    The first pose is the rest state. A row can contain several samples, or none.
    Keep the recorder's order and exact duration. Never stretch a reach across
    the intervening seconds that the operator spent listening.
    """
    if not rows or not isinstance(fps, int) or fps < HZ or fps % HZ:
        raise ValueError("Choose a positive multiple of the audio tick rate")
    scores = [s for row in rows for s in row["inputs"]]
    if not scores or scores != [f["score"] for f in frames[1:]]:
        raise ValueError("Motion and audio traces differ")
    arrivals = np.repeat(np.arange(len(rows)), [len(r["inputs"]) for r in rows]) / HZ
    segments = np.array([f["segment"] for f in frames[1:]])
    breaks = np.flatnonzero((np.diff(segments) != 0) | (np.diff(arrivals) > 0.55)) + 1
    # A short symmetric window spreads bursts without a causal filter's delay.
    weights = np.hanning(13)[1:-1]
    weights /= weights.sum()
    grid = np.arange(len(rows) * (fps // HZ)) / fps
    result = np.zeros_like(grid)
    for indices in np.split(np.arange(len(scores)), breaks):
        times = arrivals[indices]
        first, last = times[0], times[-1]
        start = max(0.0, first - 1 / 30)
        if last == first:
            result[grid >= first] = indices[-1] + 1
            continue
        fit = np.convolve(np.pad(times, 5, mode="edge"), weights, mode="valid")
        # Floor the time between samples even for a long packet burst.
        fit = np.maximum.accumulate(fit - indices / 60) + indices / 60
        fit = first + (fit - fit[0]) * (last - first) / (fit[-1] - fit[0])
        mask = grid >= start
        result[mask] = np.interp(grid[mask], np.r_[start, fit], np.r_[indices[0], indices + 1])
    return result


def _curve(values, positions):
    """Shape-preserving cubic interpolation along the pose index."""
    d = np.diff(values, axis=0)
    m = np.zeros_like(values)
    a, b = d[:-1], d[1:]
    np.divide(2 * a * b, a + b, out=m[1:-1], where=a * b > 0)
    i = np.minimum(positions.astype(int), len(d) - 1)
    t = (positions - i).reshape((-1,) + (1,) * (values.ndim - 1))
    return values[i] + t**2 * (3 - 2 * t) * d[i] + t * (1 - t) * ((1 - t) * m[i] - t * m[i + 1])


def _parent(name):
    for prefix in ("link", "left_link"):
        if name.startswith(prefix) and name[len(prefix) :].isdigit():
            joint = int(name[len(prefix) :])
            if joint:
                # Both fingers are attached to the same wrist.
                return prefix + str(min(joint - 1, 6))
    return None


def resample(frames, positions):
    """Reconstruct links in parent coordinates and project rotations back to SO(3)."""
    measured = {}
    for name in frames[0]["poses"]:
        p, r = zip(*(f["poses"][name] for f in frames))
        measured[name] = np.asarray(p, float), np.asarray(r, float)
    output = {}

    def sample(name):
        if name in output:
            return output[name]
        p, r = measured[name]
        parent = _parent(name)
        if parent:
            base, axes = measured[parent]
            inv = axes.transpose(0, 2, 1)
            p = (inv @ (p - base)[..., None])[..., 0]
            r = inv @ r
        p = _curve(p, positions)
        u, _, v = np.linalg.svd(_curve(r, positions))
        u[:, :, -1] *= np.sign(np.linalg.det(u @ v))[:, None]
        r = u @ v
        if parent:
            base, axes = sample(parent)
            p = base + (axes @ p[..., None])[..., 0]
            r = axes @ r
        output[name] = p, r
        return p, r

    for name in measured:
        sample(name)
    return output


def default_cuts(frames, positions, fps):
    """Alternate establishing shots and close-ups of the recorded task."""
    count = max(1, round(len(positions) / (6 * fps)))
    cuts = []
    for i in range(count):
        start, end = i * len(positions) // count, (i + 1) * len(positions) // count
        view = ("wide", "desk", "portrait", "full", "arc")[i % 5]
        if i % 2 and positions[end - 1] > positions[start]:
            frame = frames[round(positions[(start + end) // 2])]
            if frame["skill"] == "swap":
                view = "filters"
            elif frame.get("both") or frame["task"] == "cross":
                view = "pair"
            elif frame["task"] in frame["score"]:
                view = frame["task"]
        cuts.append([start / fps, view, 0.05, 0.95])
    return cuts


def camera_clock(cuts, count, fps):
    """Each cut is [start_seconds, view, start_travel, end_travel]."""
    starts = [round(t * fps) for t, *_ in cuts] + [count]
    if not cuts or starts[0] != 0 or min(np.diff(starts)) <= 0:
        raise ValueError("Camera cuts must increase from zero inside the recording")
    for (_, name, a, b), start, end in zip(cuts, starts, starts[1:]):
        if not 0 <= a <= 1 or not 0 <= b <= 1 or a == b:
            raise ValueError("Camera travel must move within [0, 1]")
        for i in range(end - start):
            # Ease the edges without coming to a stop at a cut.
            u = (i + 0.5) / (end - start)
            u = 0.65 * u + 0.35 * u**2 * (3 - 2 * u)
            yield name, float(a + (b - a) * u)


def display_row(rows, frame, fps):
    """Animate continuous meters. Buttons and decisions stay on their recorded tick."""
    stride = fps // HZ
    i, sub = divmod(frame, stride)
    row = rows[i]
    # The mixer records the end of each tick, after the fader ramp.
    a, b = rows[max(0, i - 1)]["meters"], row["meters"]
    meters = dict(b)
    meters["t"] = (frame + 1) / fps
    u = (sub + 1) / stride
    for key in ("mix", "pitch", "jog", "bend"):
        if key in a and key in b and a.get("follower") == b.get("follower"):
            meters[key] = a[key] + u * (b[key] - a[key])
    return row | {"meters": meters}
