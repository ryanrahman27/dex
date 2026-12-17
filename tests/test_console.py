"""Driver-free regression checks for the Isaac desk, independent of a Kit install."""

import math

import numpy as np
import pytest

from taku_live.console_contact import Contact
from taku_live.console_scene import Layout
from taku_live.console_score import grade
from taku_live.console_vision import measure_handle, pointer
from taku_live.joint_policy import Actor
from taku_live.joint_vision import Face, Lens


def synthetic(lens, layout, xy, h):
    normal = layout.axes[:, 2]
    rays = lens.rays(384)
    dz = (lens.origin - layout.origin) @ normal - h
    depth = -dz / (rays @ normal)
    p = (lens.origin - layout.origin + rays * depth[..., None]) @ layout.axes
    return depth, p[..., :2] - xy


@pytest.mark.parametrize("seed", [0, 9, 36])
def test_depth_in_calibrated_rack(seed):
    layout = Layout(seed, "studio")
    lens = layout.lenses[0]
    xy = layout.centers["level"] + [0, 0.020]
    depth, offset = synthetic(lens, layout, xy, 0.056)
    depth[np.any(abs(offset) > [0.024, 0.021], -1)] = np.inf
    face, _ = measure_handle(depth, lens, layout.origin, layout.axes, "level")
    np.testing.assert_allclose(
        face.top, layout.origin + layout.axes @ np.r_[xy, 0.056], atol=0.0007
    )
    assert abs(face.radius - 0.021) < 0.0012
    with pytest.raises(ValueError):
        measure_handle(np.zeros_like(depth), lens, layout.origin, layout.axes, "level")
    with pytest.raises(ValueError):
        measure_handle(depth, lens, layout.origin, layout.axes, "key")


def test_index_is_read_from_range():
    layout = Layout(48, "studio")
    xy = layout.centers["dial"]
    face = Face(layout.origin + layout.axes @ np.r_[xy, 0.056], layout.axes, 0.022)
    lens = Lens(face.top + layout.axes[:, 2] * 0.04, layout.axes, 1.16)
    depth, offset = synthetic(lens, layout, xy, 0.061)
    a = 0.831
    x, y = np.moveaxis(offset, -1, 0)
    mask = (x * np.cos(a) + y * np.sin(a) > 0) & (abs(x * np.sin(a) - y * np.cos(a)) < 0.003)
    mask &= np.hypot(x, y) < 0.021
    assert pointer(np.where(mask, depth, 0.04), lens, face) == pytest.approx(a, abs=0.013)
    with pytest.raises(ValueError):
        pointer(np.ones_like(depth), lens, face)


def test_contact_is_bidirectional_and_feedback_driven():
    policy = Contact()
    for error in [-0.045, 0.032]:
        gap = 0.034
        for _ in range(40):
            change, jaw, ready = policy(error, gap, 0.013, 0.021)
            if ready:
                break
            assert abs(change) < 0.00301
            error -= change * 0.89
            gap = max(0.021, gap + 0.39 * (jaw - gap))
        assert ready and abs(error) < 0.0007 and abs(gap - 0.021) < 0.001


def test_graded_after_release():
    final = {"patch": 0.024, "level": 0.01848, "dial": math.radians(22.0), "key": 0.0}
    tasks = ["patch", "level", "dial", "key"]
    frames = [{"task": t, "skill": "retract", "gap": 0.034, "score": final.copy()} for t in tasks]
    frames.insert(
        -1, {"task": "key", "skill": "press", "gap": 0.004, "score": dict(final, key=-0.0084)}
    )
    data = {
        "frames": frames,
        "seed": 13,
        "style": "studio",
        "tasks": tasks,
        "angle": 22.0,
        "level": 78.0,
    }
    for frame in frames:
        frame["poses"] = {"link6": ([0.28, -0.19, 1.04], np.eye(3))}
    assert grade(data)["passed"]
    frames[0]["poses"]["link6"] = ([0.28, -0.19, 0.94], np.eye(3))
    assert not grade(data)["checks"]["patch"]
    frames[0]["poses"]["link6"] = ([0.28, -0.19, 1.04], np.eye(3))
    frames[-1]["score"]["level"] = 0.0
    assert not grade(data)["passed"]
    assert not grade(data)["checks"]["level"]


def test_asset_and_learned_head(monkeypatch):
    monkeypatch.syspath_prepend("experiments/isaac")
    from taku import Taku

    arm = Taku()
    brain = Actor()
    scene = Layout(36, "studio")
    q = arm.reset(36, brain.starts, scene.origin)
    np.testing.assert_allclose(arm.pose(q)[0], [0.19706716, -0.09087192, 0.8025965], atol=1e-6)
    for name in ("patch", "level", "dial", "key"):
        point = scene.origin + scene.axes @ np.r_[scene.centers[name], 0.056]
        face = Face(point, scene.axes, 0.02)
        for withdraw in (False, True):
            for _ in range(96):
                p, r = arm.pose(q)
                dq, ready = brain.act(q, p, r, face, 0.0, withdraw)
                q = np.clip(q + dq, *arm.limits[:7].T)
                if ready:
                    break
            assert ready
            if withdraw:
                assert (p - face.grasp) @ scene.axes[:, 2] > 0.04
            else:
                assert np.linalg.norm(p - face.grasp) < 0.002


def test_only_bounded_instrument_plans():
    import json
    from types import SimpleNamespace

    from taku_live.console_plan import generate, validate

    take = {"tasks": ["patch", "level", "dial", "key"], "level": 78, "angle": 22}

    def create(**kwargs):
        assert kwargs["store"] is False
        assert kwargs["input"][0]["content"][1]["type"] == "input_image"
        call = SimpleNamespace(type="function_call", name="take", arguments=json.dumps(take))
        return SimpleNamespace(status="completed", output=[call])

    mock = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert generate(mock, "test", "prepare a take", b"camera") == take
    for bad in [
        dict(take, tasks=[]),
        dict(take, angle=90),
        dict(take, level=float("nan")),
        dict(take, joints=[1]),
        dict(take, tasks=["key", "key"]),
    ]:
        with pytest.raises(ValueError):
            validate(bad)


def test_published_episode(monkeypatch):
    import json
    from pathlib import Path

    from taku_live.console_score import load_take

    monkeypatch.syspath_prepend("experiments/isaac")
    from taku import Taku

    root = Path("benchmarks/isaac")
    episode = load_take(root)
    assert grade(episode) == json.loads((root / "score.json").read_text())
    assert grade(episode)["passed"]
    robot = Taku()
    steps = episode["frames"]
    q = np.array([f["q"] for f in steps])
    assert np.isfinite(q).all() and np.max(abs(np.diff(q, axis=0))) < 0.15
    assert [f["task"] for f in steps if f["skill"] == "grasp"][::5] == episode["tasks"]
    for f, joints in zip(steps, q):
        p, r = robot.forward(joints)[6]
        position, orientation = f["poses"]["link6"]
        np.testing.assert_allclose(p, position, atol=0.00005)
        np.testing.assert_allclose(r, orientation, atol=0.00005)
