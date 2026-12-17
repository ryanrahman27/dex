"""Contact, inference, release and viewer checks for the transferred selector policy."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live.rotary import WEIGHTS, Rotary
from taku_live.rotary_app import Request, app_for
from taku_live.rotary_scene import model, rollout


def test_frozen_parameters_and_actions():
    root = Path(__file__).parents[1]
    log = json.loads((root / "benchmarks/rotary/isaac.json").read_text())
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == log["sha256"]
    assert (
        hashlib.sha256(WEIGHTS.with_name("locator.npz").read_bytes()).hexdigest()
        == log["wide_sha256"]
    )
    locator = root / "experiments/rotary/locator.npz"
    assert hashlib.sha256(locator.read_bytes()).hexdigest() == log["locator_sha256"]
    controller = Rotary()
    with pytest.raises(ValueError):
        controller.read(np.zeros((96, 96), np.uint8))
    rgb = np.random.default_rng(100).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    first = controller.act(rgb, 0.32, -0.4, 0.1, 0.03)
    assert np.isfinite(first).all()
    assert abs(first[0]) <= 0.109 and 0 <= first[1] <= 0.003001
    controller.reset()
    assert first == controller.act(rgb[..., ::-1], 0.32, -0.4, 0.1, 0.03)


def test_passive_hinge_and_recovery():
    m = model("ceramic")
    assert m.nu == 3 and m.joint("dial").id not in m.actuator_trnid[:, 0]
    errors = []

    def observe(m, d, rgb, t, angle, gap):
        errors.append(abs(np.rad2deg(d.qpos[3]) - 41))

    result = rollout("ceramic", -32, 41, noise=6, on_frame=observe, kick=7.5)
    assert result["passed"] and result["clearance_mm"] > 2
    assert max(errors[22:27]) > 10 and errors[-1] < 5
    # With no camera the same policy must not be able to read the current shaft angle.
    blind = rollout("ceramic", -32, 41, blind=True)
    assert not blind["passed"]


def test_api():
    client = TestClient(app_for(Request()))
    assert "Dial control" in client.get("/").text
    for bad in [{"goal": 185}, {"design": "missing"}, {"goal": float("1e6")}, {"pose": 0}]:
        assert client.post("/rollout", json=bad).status_code == 422
    log = client.post("/rollout", json={"start": 30, "goal": -42}).json()
    assert len(log["frames"]) == 48 and log["result"]["passed"]
    assert log["frames"][0]["eye"] != log["frames"][19]["eye"]
    assert log["frames"][41]["estimate"] is not None
    assert log["frames"][42]["estimate"] is None


def test_learned_camera_recentering():
    result = rollout("graphite", -32, 41, noise=6, kick=7.5, shift=True, locate=True)
    assert result["passed"] and result["mean_read_error"] < 2
