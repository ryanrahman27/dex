"""Exercise the exported actor, including the deployed observation boundary."""

import numpy as np
import pytest

from taku_live.neural import LABELS, SCHEMA, DirectNet
from taku_live.runtime import Request, Runtime
from taku_live.sensors import proprioception
from taku_live.servo import SIZE
from taku_live.sim import World


@pytest.fixture
def direct(model):
    rt = Runtime(world=World(42, model), direct=True)
    try:
        yield rt
    finally:
        rt.close()


def submit(rt):
    rt.submit(Request(request_id="reach", skill="pick", target="blue", expected_scene_revision=0))
    return rt.active.policy


def test_direct_pick_and_place_without_pose_or_ik(direct, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Pose, contact, motion sequencer or kinematics used during direct control")

    with monkeypatch.context() as m:
        for name in ("location", "pos", "contacts", "free_slot"):
            m.setattr(direct.world, name, forbidden)
        for name in ("held", "tip"):
            m.setattr(World, name, property(forbidden))
        for name in ("solve", "tip"):
            m.setattr(direct.world.c, name, forbidden)
        for name in (
            "taku_live.sensors.read_encoders",
            "taku_live.vision.VisualMotion.step",
            "taku_live.policy.Motion.update",
            "taku_live.servo.ServoMotion.step",
        ):
            m.setattr(name, forbidden)
        for skill, target in (("pick", "blue"), ("place", "left")):
            result = direct.execute(skill, target)
            assert result["status"] == "SUCCEEDED"
            assert result["stop_score"] > 0.5
            assert result["frames"] == result["updates"] > 10
            state = direct.state()
            assert state["backend"] == "rgb-direct"
            assert not {"held", "locations", "tip"}.intersection(state)
            assert all("held" not in entry for entry in state["events"])
    assert direct.world.location("blue") == "left"
    assert direct.execute("pick", "blue")["reason"] == "OUT_OF_BOUNDS"


def test_direct_feedback_changes_joint_commands(direct):
    actor = submit(direct)
    direct.capture_if_needed()
    sensors = proprioception(direct.world)

    def action(rgb, s):
        return direct.encoder.forward(rgb, s, "blue", 18, None)[0]

    initial = action(actor.rgb, sensors)
    assert initial.shape == (9,)
    assert np.max(abs(action(np.roll(actor.rgb, 8, axis=1), sensors)[:7] - initial[:7])) > 0.005
    changed = sensors.copy()
    changed[0] += 0.1
    assert abs(action(actor.rgb, changed)[0] - initial[0]) > 0.001


def test_stop_output_ends_skill(direct):
    # Force a stop on the very first frame without changing any joint commands.
    params = direct.encoder.params
    params["motor"][0, :, :, 8] = 0
    params["motor"][0, :, 0, 8] = 1.0
    params["feedback"][0, :, 8] = 0
    event = direct.execute("pick", "blue")
    assert event["frames"] == 1 and event["reason"] == "CHECK_GRIPPER"


def test_reacts_to_new_frames_during_a_reach(direct):
    actor = submit(direct)
    before = after = None
    while direct.active:
        if direct.active.ticks == 40:
            before = actor.memory.copy()
            direct.world.d.joint("blue").qvel[1] = 0.65
        if direct.active.ticks == 80:
            after = actor.memory.copy()
        direct.capture_if_needed()
        direct.tick()
    assert before is not None and after is not None
    assert after[1] - before[1] > 0.05
    assert direct.world.held == "blue"
    assert direct.history[-1]["status"] == "SUCCEEDED"


def test_direct_camera_stall(direct):
    actor = submit(direct)
    direct.capture_if_needed()
    for _ in range(22):
        direct.tick()
    assert actor.frames == 1 and actor.rgb is None
    assert direct.history[-1]["reason"] == "CAMERA_TIMEOUT"


def test_direct_blank_camera(direct):
    actor = submit(direct)
    actor.rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    direct.tick()
    assert direct.history[-1]["reason"] == "TARGET_NOT_VISIBLE"


def test_direct_export_validation(direct, tmp_path):
    params = direct.encoder.params
    params["motor"][0, 0, 0, 0] = np.nan
    file = tmp_path / "direct.npz"
    np.savez_compressed(file, schema=SCHEMA, labels=LABELS, **params)
    with pytest.raises(ValueError, match="Invalid direct policy layer motor"):
        DirectNet(file)
