"""Closed-loop RGB tracking, with physical state available only to the grader."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from taku_live.runtime import BUNDLED, Request, Runtime
from taku_live.servo import SIZE, ServoNet
from taku_live.sim import World


@pytest.fixture
def servo(model):
    rt = Runtime(world=World(42, model), servo=True)
    try:
        yield rt
    finally:
        rt.close()


def submit(rt):
    return rt.submit(
        Request(request_id="reach", skill="pick", target="blue", expected_scene_revision=0)
    )


def test_continuous_reach_and_release(servo, monkeypatch):
    def forbidden(*args):
        pytest.fail("Privileged state or single-image detector used during control")

    with monkeypatch.context() as m:
        for name in ("location", "pos", "contacts", "free_slot"):
            m.setattr(servo.world, name, forbidden)
        for name in ("held", "tip"):
            m.setattr(World, name, property(forbidden))
        m.setattr("taku_live.vision.locate", forbidden)
        m.setattr("taku_live.vision.color_masks", forbidden)
        pick = servo.execute("pick", "blue")
        assert pick["status"] == "SUCCEEDED" and pick["frames"] > pick["updates"] > 10
        assert set(servo.state()["available"]) == {"pick", "place"}
        place = servo.execute("place", "left")
        assert place["status"] == "SUCCEEDED" and place["updates"] > 10
    assert servo.world.location("blue") == "left"


def test_disturbance_after_acquisition(servo):
    submit(servo)
    motion = servo.active.policy
    before = None
    while servo.active:
        if motion.phase == "align" and motion.elapsed == 3 and before is None:
            before = motion.xy.copy()
            servo.world.d.joint("blue").qvel[1] = 0.65
            frame = motion.frames
        servo.capture_if_needed()
        servo.tick()
        if before is not None and motion.frames == frame + 1:
            assert motion.xy[1] - before[1] > 0.005
    assert before is not None
    assert servo.world.held == "blue" and servo.history[-1]["status"] == "SUCCEEDED"


def test_frame_consumed_once_camera_stall_holds(servo):
    submit(servo)
    actor = servo.active.policy
    servo.capture_if_needed()
    servo.tick()
    assert actor.frames == 1 and actor.rgb is None
    for _ in range(24):
        servo.tick()
    assert not servo.active and actor.frames == 1
    assert servo.history[-1]["reason"] == "CAMERA_TIMEOUT"


def test_servo_is_blind_without_pixels(servo):
    submit(servo)
    actor = servo.active.policy
    with patch.object(servo.encoder, "predict", wraps=servo.encoder.predict) as forward:
        while servo.active:
            actor.rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
            servo.tick()
    assert forward.call_count >= 2
    assert servo.history[-1]["reason"] == "TARGET_NOT_VISIBLE"


def test_servo_export_validation(tmp_path):
    record = json.loads((BUNDLED / "vision" / "servo.json").read_text())
    record["labels"][0], record["labels"][1] = record["labels"][1], record["labels"][0]
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Incompatible"):
        ServoNet(path)
