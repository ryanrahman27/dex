"""The desktop test suite can verify the RGB boundary without launching Isaac."""

import hashlib
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from taku_live.console_plan import generate, validate_receipt
from taku_live.console_scene import Layout, domain
from taku_live.console_score import grade, load_take


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend("experiments/isaac")


def test_rgb_is_default_and_depth_is_opt_in(monkeypatch):
    from run import options

    monkeypatch.setattr(sys, "argv", ["run.py"])
    assert options().rgb
    monkeypatch.setattr(sys, "argv", ["run.py", "--depth"])
    assert not options().rgb


def test_plan_has_no_motor_or_camera_commands():
    from edit import planner_name

    plan = {"tasks": ["dial", "key"], "angle": -46, "level": 0}

    def create(**kwargs):
        assert not kwargs["store"]
        call = SimpleNamespace(type="function_call", name="take", arguments=json.dumps(plan))
        return SimpleNamespace(status="completed", model="gpt-6.3-astra", output=[call])

    receipt = {}
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert (
        generate(client, "test", "Turn to -46 degrees and record", b"rgb", receipt=receipt) == plan
    )
    assert receipt["image_sha256"] == hashlib.sha256(b"rgb").hexdigest()
    assert planner_name({"planner": receipt}) == "ASTRA 6.3"
    assert "LOCAL PLAN" in planner_name({})
    with pytest.raises(ValueError):
        validate_receipt(receipt, dict(plan, angle=46))
    with pytest.raises(ValueError):
        validate_receipt(dict(receipt, extra="untrusted"), plan)


def test_new_scenes_are_disjoint():
    from rgb_domain import TEST, TRAIN, mount, survey
    from verify import RGB_CASES

    assert set(TEST).isdisjoint(TRAIN)
    assert {style for _, style, *_ in RGB_CASES} == set(TEST)
    assert len({row[0] for row in RGB_CASES}) == len(RGB_CASES)
    for seed, style, *_ in RGB_CASES:
        a, b = Layout(seed, style), Layout(seed, style)
        for rack in (a, b):
            domain(rack, seed)
        np.testing.assert_allclose(a.axes, b.axes)
        np.testing.assert_allclose(a.axes.T @ a.axes, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(a.origin, b.origin)
        rng = np.random.default_rng(seed)
        for lens in (survey(rng), mount(rng)):
            assert lens.tangent > 0
            np.testing.assert_allclose(lens.rotation.T @ lens.rotation, np.eye(3), atol=1e-9)


def test_rgb_rig_never_attaches_a_depth_annotator(monkeypatch, tmp_path):
    from rgb_rig import Rig

    reads = []

    class FakeCamera:
        def __init__(self, app, stage, w, h, *, depth):
            assert (w, h) == (160, 160) and depth is False

        def look(self, lens):
            pass

        def read(self, lens, frames):
            reads.append(lens)
            return np.full((160, 160, 3), 110 * len(reads), np.uint8), None

    monkeypatch.setitem(sys.modules, "sensor", SimpleNamespace(Camera=FakeCamera))
    rig = Rig(None, None, None, 11, tmp_path)
    x = rig("survey", np.zeros(7))
    assert x.dtype == np.uint8 and x.shape == (160, 160, 3)
    assert x.mean() > 200
    assert (tmp_path / "rgb" / rig.index).is_file()


def test_actor_observation_contract():
    from rgb_control import RGBController

    q = np.zeros(7)

    def snap(view, joints):
        assert view == "hand"
        np.testing.assert_equal(joints, q)
        return np.arange(160 * 160 * 3, dtype=np.uint8).reshape(160, 160, 3)

    def infer(kind, pixels, task):
        assert (kind, task) == ("turn", "dial")
        assert pixels.dtype == np.uint8 and pixels.shape == (160, 160, 3)
        return np.array([0.0, 1.0])

    policy = RGBController(None, None, SimpleNamespace(infer=infer), snap, None, q, 0.034, 20, 70)
    policy.task = "dial"
    np.testing.assert_equal(policy.see("turn"), [0.0, 1.0])


def test_rgb_recording():
    from edit import observation
    from verify import RGB_CASES

    root = Path("benchmarks/rgb")
    take = load_take(root)
    assert take["rgb"] and grade(take)["passed"]
    assert grade(take) == json.loads((root / "score.json").read_text())
    frames = take["frames"]
    assert all(f["rgb"].endswith(".jpg") for f in frames)
    assert len({f["rgb"] for f in frames}) >= 25
    for name in {f["rgb"] for f in frames}:
        assert observation(root, name).startswith(b"\xff\xd8")
    for prev, f in itertools.pairwise(frames):
        dq = np.array(f["command"]) - prev["q"]
        assert dq.shape == (7,) and np.max(abs(dq)) <= 0.141
    rows = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
    assert [(r["seed"], r["style"]) for r in rows] == [(s, d) for s, d, *_ in RGB_CASES]


def test_closing_jaws_require_stable_resistance():
    from rgb_control import stable_grasp

    assert stable_grasp([0.0175, 0.0176, 0.0175], 0.014)
    assert not stable_grasp([0.019, 0.018, 0.0175], 0.014)
    assert not stable_grasp([0.014, 0.014, 0.014], 0.014)
    assert not stable_grasp([0.034, 0.034, 0.034], 0.014)


def test_retraining_uses_only_the_training_designs(tmp_path):
    from rgb_domain import TRAIN
    from train_rgb import commands
    from verify import FRESH_CASES, RGB_CASES

    recipe = list(commands(tmp_path))
    captures = [row for row in recipe if row[0] == "rgb_collect"]
    assert {row[row.index("--style") + 1] for row in captures} == set(TRAIN)
    assert {row[0] for row in RGB_CASES}.isdisjoint(row[0] for row in FRESH_CASES)
    assert any("--axis" in row for row in recipe)
    assert sum(1 for row in recipe if row[0] == "rgb_train") == 5


def test_cross_design_results_include_failures():
    from verify import FRESH_CASES, HOLDOUT_CASES, RGB_CASES

    assert {r[0] for r in HOLDOUT_CASES}.isdisjoint(r[0] for r in FRESH_CASES + RGB_CASES)
    root = Path("benchmarks/rgb")
    for name, cases in (
        ("scores", RGB_CASES),
        ("guarded", RGB_CASES),
        ("adaptive", RGB_CASES),
        ("fresh", FRESH_CASES),
        ("recovery", FRESH_CASES),
        ("holdout", HOLDOUT_CASES),
    ):
        rows = [json.loads(line) for line in (root / (name + ".jsonl")).read_text().splitlines()]
        assert [
            (r["seed"], r["style"], r["goal_degrees"], r["goal_percent"]) for r in rows
        ] == cases
        for r in rows:
            assert set(r["checks"]) == {"patch", "level", "dial", "key"}
            assert all(r["checks"].values()) == r["passed"]
            if r["passed"]:
                assert abs(r["level_percent"] - r["goal_percent"]) <= 3.001
                assert r["dial_error_degrees"] <= 4.001
                assert r["last_phase"] == "key/retract"
