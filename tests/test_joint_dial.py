"""Independent visual control, calibration changes, and physical-grasp checks."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live.arm_app import Run, app_for
from taku_live.arm_dial import Trial
from taku_live.arm_kinematics import VerticalArm
from taku_live.arm_scene import Motor
from taku_live.joint_dial import JointTrial
from taku_live.joint_policy import DIRECT, Actor
from taku_live.joint_scene import Station
from taku_live.rotary import WEIGHTS


@pytest.fixture
def actor(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A scripted approach or runtime IK call reached the direct actor")

    monkeypatch.setattr(VerticalArm, "solve", forbidden)
    monkeypatch.setattr(mj, "mj_jac", forbidden)
    monkeypatch.setattr(Trial, "move", forbidden)
    monkeypatch.setattr(Motor, "step", forbidden)
    return Actor()


def test_camera_mounts_and_valid_reset(actor):
    with Station("graphite") as b:
        first = b.reset(2595, actor.starts)
        assert b.d.ncon == 0 and first["reset_collisions"] > 0
        snapshots = []
        for seed in (35, 70, 103, 35):
            b.reset(seed, actor.starts)
            assert b.d.ncon == 0
            snapshots.append(
                np.r_[
                    b.d.body("panel").xpos,
                    b.d.body("panel").xmat,
                    b.d.cam("survey").xpos,
                    b.d.cam("side").xpos,
                    b.m.cam("palm").pos,
                    b.d.qpos[b.arm.q],
                ]
            )
            np.testing.assert_allclose(b.lens.origin, b.d.cam("survey").xpos)
            tip, r = b.arm.pose(b.d.qpos[b.arm.q])
            np.testing.assert_allclose(tip + r @ b.palm.origin, b.d.cam("palm").xpos)
        np.testing.assert_allclose(snapshots[0], snapshots[-1])
        assert np.ptp(snapshots, axis=0)[2] > 0.003
        for offset in [5, 12, 15, 18, 21]:
            assert not np.allclose(
                snapshots[0][offset : offset + 3], snapshots[1][offset : offset + 3]
            )


def test_visual_reach_regrasp_and_release_without_solver(actor):
    with Station("nickel") as b:
        task = JointTrial(b, actor, 4021, start=-73, goal=79)
        initial = task.motor.q.copy()
        row = task.run()
        assert row["passed"] and row["cycles"] >= 2, row
        assert row["withdraw_mm"] >= 40 and row["palm_updates"] > 1
        assert row["bilateral_ms"] >= 40 and row["grasped"]
        assert np.all(np.abs(initial - task.motor.q) > 0.001)
        assert b.contacts() == 0 and row["obstructions"] == 0


def test_palm_corrects_after_panel_moves(actor):
    def shift(task):
        if task.motor.t == 8:
            b.m.body("panel").pos[1] += 0.005
            b.m.geom("stand").pos[1] += 0.005
            mj.mj_forward(b.m, b.d)

    with Station() as b:
        r = JointTrial(b, actor, 1134, frame=shift).run()
        assert r["passed"] and r["view"] == "side", r
        assert r["refined_mm"] < 1 and r["palm_updates"] > 1
        for cam in ["survey", "palm"]:
            r = JointTrial(b, actor, 1134, blind=cam).run()
            assert not r["passed"] and not r["cycles"]
            assert r["failure"] == f"no {cam} image"
            assert abs(r["final"] - r["start"]) < 0.001


def test_default_viewer_uses_direct_policy(actor):
    with Station() as b:
        assert isinstance(Run().make(b), JointTrial)
    with TestClient(app_for(Run())) as client:
        assert "Visual joint policy" in client.get("/").text
        assert client.post("/run", json={"tilt_deg": [1, 2]}).status_code == 422


def test_recorded_joint_results():
    folder = Path(__file__).parents[1] / "benchmarks/joint"
    report = json.loads((folder / "summary.json").read_text())
    for name, digest in report["sha256"].items():
        path = (WEIGHTS.parent if name in ("weights.npz", "palm.npz") else DIRECT) / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    combined = []
    for case, stats in report["cases"].items():
        rows = [json.loads(line) for line in (folder / f"{case}.jsonl").read_text().splitlines()]
        assert len(rows) == len({(r["design"], r["seed"]) for r in rows}) == stats["trials"]
        assert sum(r["passed"] for r in rows) == stats["passed"]
        if case.startswith("blank"):
            assert not any(r["passed"] or r["cycles"] for r in rows)
            continue
        combined.extend(rows)
        for r in rows:
            if r["passed"]:
                assert r["released"] and r["withdraw_mm"] >= 40
                assert not r["obstructions"] and r["error"] <= 5 and abs(r["speed"]) < 0.1
                if abs(r["start"] - r["goal"]) > 5:
                    assert r["grasped"] and r["bilateral_ms"] >= 40
    assert len(combined) == report["overall"]["trials"]
    assert sum(r["passed"] for r in combined) == report["overall"]["passed"]


def test_shifted_fixture_control_is_paired():
    root = Path(__file__).parents[1] / "benchmarks/joint"

    def load(case):
        rows = [json.loads(s) for s in (root / f"{case}.jsonl").read_text().splitlines()]
        assert len(rows) == 96
        return {(r["design"], r["seed"]): r for r in rows}

    active, frozen = load("slide"), load("frozen")
    assert active.keys() == frozen.keys()
    for key, observed in active.items():
        control = frozen[key]
        for field in (
            "xy",
            "home",
            "lift_mm",
            "tilt_deg",
            "overview",
            "side",
            "palm_mm",
            "palm_roll",
            "view",
            "start",
            "goal",
            "slide_mm",
            "survey_mm",
        ):
            assert observed[field] == control[field]
        assert observed["palm_updates"] > 1 and control["palm_updates"] == 0
    assert sum(row["passed"] for row in frozen.values()) == 18
