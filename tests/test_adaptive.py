"""The learned pick actor is a pure function of sensor history and an appearance goal."""

import numpy as np
import pytest

from taku_live.adaptive import SCHEMA, AdaptiveNet, AdaptivePick, swatch
from taku_live.eyes import capture
from taku_live.pick_trials import laboratory, trial
from taku_live.runtime import Request, Runtime
from taku_live.sensors import proprioception
from taku_live.sim import World


@pytest.fixture
def adaptive(model):
    rt = Runtime(world=World(42, model), adaptive=True)
    try:
        yield rt
    finally:
        rt.close()


def test_adaptive_chain_without_privileged_inputs(adaptive, monkeypatch):
    rt = adaptive

    def forbidden(*args, **kwargs):
        pytest.fail("Attempt to use ground truth or a kinematics solver during execution")

    with monkeypatch.context() as m:
        for n in ("pos", "contacts", "location", "free_slot"):
            m.setattr(rt.world, n, forbidden)
        for n in ("held", "tip"):
            m.setattr(World, n, property(forbidden))
        for n in ("solve", "tip"):
            m.setattr(rt.world.c, n, forbidden)
        m.setattr("taku_live.neural.DirectMotion.step", forbidden)
        m.setattr("taku_live.sensors.read_encoders", forbidden)
        event = rt.execute("pick", "blue")
        assert event["status"] == "SUCCEEDED"
        assert event["frames"] == event["updates"] < 103
        assert not {"locations", "held", "tip"}.intersection(rt.state())
    assert rt.world.held == "blue"
    assert rt.execute("place", "left")["status"] == "SUCCEEDED"
    assert rt.world.location("blue") == "left"


def test_crop_conditioning_and_camera_stall(adaptive):
    rt = adaptive
    rt.submit(Request(request_id="dual", skill="pick", target="blue", expected_scene_revision=0))
    rt.capture_if_needed()
    a = rt.active.policy
    assert a.wrist.shape == a.rgb.shape == (128, 128, 3)
    pair = np.stack([a.rgb, a.wrist])
    tip = rt.adaptive.pose(proprioception(rt.world)[:7])
    blue = rt.adaptive.locate(pair, a.goal, tip)
    red = rt.adaptive.locate(pair, swatch(np.full((6, 6, 3), [240, 34, 10])), tip)
    assert np.linalg.norm(blue[0] - red[0]) > 0.10
    rt.tick()
    assert a.wrist is None and a.rgb is None
    for _ in range(21):
        rt.tick()
    assert rt.history[-1]["reason"] == "CAMERA_TIMEOUT"


def test_appearance_prompt_rejects_gray_or_empty():
    for bad in (np.zeros((4, 4, 3)), np.array([1, np.nan, 0]), np.zeros((0, 12, 3))):
        with pytest.raises(ValueError):
            swatch(bad)


def test_checkpoint_validation(tmp_path):
    net = AdaptiveNet()
    net.p["w2"][0, 0] = np.inf
    path = tmp_path / "bad.npz"
    np.savez_compressed(path, schema=SCHEMA, **net.p)
    with pytest.raises(ValueError, match="w2"):
        AdaptiveNet(path)


def test_heldout_physics_and_late_recovery():
    with laboratory("slender") as lab:
        cell, r = lab
        first = cell.reset(51000)
        q = cell.w.d.qpos.copy()
        images = capture(r, cell.w.d)
        second = cell.reset(51000)
        assert second.body == first.body and np.allclose(q, cell.w.d.qpos, atol=1e-8)
        assert images.shape == (2, 128, 128, 3)
        row = trial(lab, AdaptiveNet(), 51000, "late")
        assert row["event_frame"] is not None
        assert row["wrist_updates"] > 0 and row["success"]
        assert row["held"] == first.body and row["lift_mm"] >= 60


def test_blank_pair_fails_before_motion():
    actor = AdaptivePick(AdaptiveNet(), [0.1, 0.3, 0.9])
    actor.rgb = actor.wrist = np.zeros((128, 128, 3), dtype=np.uint8)
    assert actor.step(np.r_[actor.net.p["q0"], np.zeros(7), 1.0]) == ("TARGET_NOT_VISIBLE", None)


def test_empty_grasp_allows_only_one_new_attempt(adaptive, monkeypatch):
    rt = adaptive
    rt.submit(Request(request_id="retry", skill="pick", target="blue", expected_scene_revision=0))
    actor = rt.active.policy
    # Force a stop with an empty close on both attempts.
    monkeypatch.setattr(actor.net, "infer", lambda x: np.arange(6))
    rt.capture_if_needed()
    obs = proprioception(rt.world)
    actor.ref = actor.net.pose(obs[:7])
    obs[-1] = 0.008 / 0.066
    assert actor.step(obs) == (None, None)
    assert actor.retry_frame == 1 and actor.ref is None and actor.xy is None
    rt.capture_if_needed()
    assert actor.step(obs) == ("CHECK_GRIPPER", None)


def test_closed_gripper_at_admission_is_never_forced_open(adaptive):
    rt = adaptive
    rt.submit(Request(request_id="held", skill="pick", target="red", expected_scene_revision=0))
    actor = rt.active.policy
    rt.capture_if_needed()
    obs = proprioception(rt.world)
    obs[-1] = 0.040 / 0.066
    assert actor.step(obs) == ("CHECK_GRIPPER", None)
    assert actor.retry_frame is None
