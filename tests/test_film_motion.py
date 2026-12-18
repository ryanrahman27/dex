"""Headless checks for clocked RTX playback. No Isaac runtime needed."""

from pathlib import Path

import numpy as np
import pytest

from experiments.isaac.film_motion import (
    camera_clock,
    default_cuts,
    display_row,
    pose_clock,
    read_rows,
    resample,
)
from taku_live.console_score import load_take


def test_released_duet_clock_and_provenance():
    folder = Path(__file__).resolve().parents[1] / "benchmarks" / "duet"
    rows = read_rows(folder)
    poses = load_take(folder)["frames"]
    indices = pose_clock(poses, rows, 60)
    assert len(indices) == len(rows) * 3
    assert indices[0] == 0
    assert np.all(np.diff(indices) >= 0)
    assert indices[-1] == len(poses) - 1
    shots = list(camera_clock(default_cuts(poses, indices, 60), len(indices), 60))
    assert len(shots) == len(indices)
    assert shots[0][0] == "wide"
    assert any(name == "pair" for name, _ in shots)
    poses[1]["score"]["cross"] += 1.0
    with pytest.raises(ValueError, match="traces differ"):
        pose_clock(poses, rows, 60)


def test_packets_and_waits_are_distinct():
    poses = [{}] + [{"segment": i // 4, "score": i} for i in range(8)]
    rows = [{"inputs": []} for _ in range(64)]
    for i in (0, 1):
        start = i * 40 + 4
        rows[start]["inputs"] = [4 * i]
        rows[start + 2]["inputs"] = [4 * i + 1, 4 * i + 2]
        rows[start + 3]["inputs"] = [4 * i + 3]
    idx = pose_clock(poses, rows, 60)
    assert np.all(np.diff(idx[12:22]) > 0)
    assert np.all(idx[21:131] == 4)
    assert np.all(idx[141:] == 8)
    with pytest.raises(ValueError, match="multiple"):
        pose_clock(poses, rows, 24)


def test_interpolation_keeps_fingers_attached_and_rotation_proper():
    # Deliberately change dictionary order, use both sides of the angle wrap.
    frames = []
    for a in np.radians([170, 178, -178, -161]):
        c, s = np.cos(a), np.sin(a)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        frames.append(
            {
                "poses": {
                    "left_link8": (r[:, 0], r),
                    "left_link7": (-r[:, 0], r),
                    **{f"left_link{i}": (np.zeros(3), r) for i in range(7)},
                }
            }
        )
    out = resample(frames, np.linspace(0, 3, 31))
    pos, rot = out["left_link8"]
    assert np.allclose(pos, rot[:, :, 0])
    assert np.allclose(out["left_link7"][0], -pos)
    assert np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3))
    assert np.allclose(np.linalg.det(rot), 1)
    assert np.allclose(pos[::10], [f["poses"]["left_link8"][0] for f in frames])
    assert np.all(pos[:, 0] < -0.94)


def test_meter_ramp_uses_the_original_audio_tick():
    rows = [
        {"meters": {"mix": 30, "playing": [True, False]}},
        {"meters": {"mix": 60, "playing": [True, True]}},
    ]
    meters = [display_row(rows, i, 60)["meters"] for i in range(6)]
    assert [m["mix"] for m in meters] == [30, 30, 30, 40, 50, 60]
    assert [m["playing"][1] for m in meters] == [False] * 3 + [True] * 3
    assert meters[-1]["t"] == 0.1
    assert "t" not in rows[1]["meters"]


def test_camera_keeps_travelling_between_gestures():
    cuts = [[0, "wide", 0, 1], [2.5, "pair", 1, 0]]
    shots = list(camera_clock(cuts, 300, 60))
    assert len(shots) == len(set(shots)) == 300
    assert np.all(np.diff([u for _, u in shots[:150]]) > 0)
    assert np.all(np.diff([u for _, u in shots[150:]]) < 0)
    with pytest.raises(ValueError, match="cuts"):
        list(camera_clock(cuts[::-1], 300, 60))
