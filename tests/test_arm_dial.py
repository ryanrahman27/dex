"""Full-arm motion, passive contact, camera loss and reproducibility checks."""

import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from fastapi.testclient import TestClient

from taku_live.arm_app import Run, app_for
from taku_live.arm_dial import Eyes, Trial
from taku_live.arm_scene import Bench, sample
from taku_live.rotary import WEIGHTS
from taku_live.scene import ARM


def test_pose_sampler():
    for seed in range(200):
        xy, home, yaw, angle, target = sample(seed)
        assert np.linalg.norm(home[:2] - xy) > 0.107
        assert -0.46 <= yaw <= 0.42
        assert abs(target) <= 88
        assert 22 <= abs(angle - target) <= 85


def test_full_arm_regrasp_and_loss_of_vision():
    with Bench("nickel") as bench:
        model = bench.m
        assert len(ARM) == len(bench.arm.q) == 7
        assert model.joint("dial").type[0] == mj.mjtJoint.mjJNT_HINGE
        assert model.joint("dial").id not in model.actuator_trnid[:, 0]
        eyes = Eyes()
        for camera in ("survey", "palm"):
            row = Trial(bench, eyes, 4021, noise=8, blind=camera).run()
            assert not row["passed"] and row["failure"] == f"no {camera} image"
            if camera == "survey":
                assert row["steps"] == 0
            else:
                assert row["steps"] > 0 and row["cycles"] == 0
            assert row["final"] == row["start"] and row["bilateral_ms"] == 0

        task = Trial(bench, eyes, 4021, start=-73, goal=79, noise=8)
        initial = bench.d.qpos[bench.arm.q].copy()
        row = task.run()
        assert row["passed"] and row["cycles"] >= 2, row
        assert row["bilateral_ms"] >= 40 and row["grasp_deg"] > 90
        assert row["error"] <= 5 and row["released"] and not row["obstructions"]
        assert bench.contacts() == 0
        assert np.linalg.norm(initial - bench.d.qpos[bench.arm.q]) > 0.1


def test_short_turn_is_loaded():
    with Bench("brass") as bench:
        result = Trial(bench, Eyes(), 96712, goal=45, noise=8).run()
        assert 5 < abs(result["start"] - 45) < 10
        assert result["passed"] and result["grasped"], result


def test_dashboard_limits():
    with TestClient(app_for(Run(seed=887))) as client:
        page = client.get("/")
        assert '"seed":887' in page.text and "__DEFAULTS__" not in page.text
        for bad in ({"start": -91}, {"goal": 91}, {"seed": -1}, {"xy": [0.3, -0.2]}):
            assert client.post("/run", json=bad).status_code == 422


def test_published_benchmark():
    root = Path(__file__).parents[1] / "benchmarks/arm"
    summary = json.loads((root / "summary.json").read_text())
    for filename, digest in summary["sha256"].items():
        assert hashlib.sha256(WEIGHTS.with_name(filename).read_bytes()).hexdigest() == digest
    for name, stats in summary["cases"].items():
        rows = [json.loads(s) for s in (root / f"{name}.jsonl").read_text().splitlines()]
        expected = range(stats["first_seed"], stats["first_seed"] + stats["seed_count"])
        keys = {(r["design"], r["seed"]) for r in rows}
        assert keys == {(d, s) for d in stats["by_design"] for s in expected}
        assert len(keys) == len(rows) == stats["trials"]
        assert sum(r["passed"] for r in rows) == stats["pass"]
        for r in rows:
            if not r["passed"]:
                continue
            if abs(r["start"] - r["goal"]) > 5:
                assert r["grasped"] and r["bilateral_ms"] >= 40
                assert abs(np.deg2rad(r["grasp_deg"])) > 0.055
            assert r["released"] and r["error"] <= 5
            assert abs(r["speed"]) < 0.1 and not r["obstructions"]
