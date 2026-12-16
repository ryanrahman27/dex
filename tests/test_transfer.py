"""Physical transfer checks and the boundary between execution and scoring."""

import json

import mujoco as mj
import numpy as np
import pytest

from taku_live.adaptive import AdaptiveNet, AdaptivePick
from taku_live.evaluation import grade_claims
from taku_live.recording import Recorder
from taku_live.runtime import Request, Runtime
from taku_live.sim import World
from taku_live.transfer import SCHEMA, ReactivePlace, TransferNet, tray_descriptor
from taku_live.transfer_trials import laboratory, trial
from taku_live.trays import SlidingWorld, arrange, centers, contained


def test_lift_deadline_does_not_extend_search():
    a = AdaptivePick(AdaptiveNet(), [0.1, 0.3, 0.9], retry=True, recovery=TransferNet())
    assert a.frame_limit(0.066) == 155
    a.withdrawals = 1
    a.closing = 1.0
    assert a.frame_limit(0.042) == 185
    a.mode = 3
    assert a.frame_limit(0.042) == 220
    assert a.frame_limit(0.008) == a.frame_limit(0.066) == 185
    a.mode = 4
    assert a.frame_limit(0.042) == 220


def test_reactive_pick_place_without_oracles(model, monkeypatch):
    rt = Runtime(world=World(42, model), reactive=True)

    def forbidden(*args, **kwargs):
        pytest.fail("The actor read ground truth or used a solver")

    try:
        with monkeypatch.context() as m:
            for n in ("pos", "contacts", "location", "free_slot"):
                m.setattr(rt.world, n, forbidden)
            for n in ("held", "tip"):
                m.setattr(World, n, property(forbidden))
            for n in ("solve", "tip"):
                m.setattr(rt.world.c, n, forbidden)
            m.setattr("taku_live.neural.DirectMotion.step", forbidden)
            m.setattr("taku_live.sensors.read_encoders", forbidden)
            assert rt.execute("pick", "green")["status"] == "SUCCEEDED"
            event = rt.execute("place", "right")
            assert event["status"] == "SUCCEEDED"
            assert event["slot"] in (0, 1) and event["frames"] == event["updates"]
            assert not {"held", "tip", "locations"}.intersection(rt.state())
        assert rt.world.location("green") == "right"
    finally:
        rt.close()


def test_transfer_observation_failures(monkeypatch):
    net = TransferNet()
    a = ReactivePlace(net, "left")
    obs = np.r_[net.params["q0"], np.zeros(7), 0.04 / 0.066]
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        tray_descriptor(blank[:64], "left")
    for _ in range(4):
        assert a.step(obs) == (None, None)
    assert a.step(obs) == ("CAMERA_TIMEOUT", None)
    a.rgb = blank
    assert a.step(obs) == ("TARGET_NOT_VISIBLE", None)
    assert a.rgb is None and a.updates == 0
    monkeypatch.setattr(net, "locate", lambda *_: (np.array([0.31, -0.1]), np.array([0.99, 0.99])))
    a.rgb = blank
    assert a.step(obs) == ("NO_VISIBLE_SLOT", None)
    a = ReactivePlace(net, "right")
    a.rgb = blank
    obs[14] = 1.0
    assert a.step(obs) == ("CHECK_GRIPPER", None)
    a.ref = net.pose(obs[:7])
    a.rgb = blank
    obs[14] = 0.01 / 0.066
    assert a.step(obs) == ("LOST_GRASP", None)


def test_transfer_rejects_broken_weights(tmp_path):
    net = TransferNet()
    net.params["retreat"][0, 0] = np.nan
    broken = tmp_path / "bad.npz"
    np.savez_compressed(broken, schema=SCHEMA, **net.params)
    with pytest.raises(ValueError, match="retreat"):
        TransferNet(broken)
    with pytest.raises(ValueError):
        Runtime(moving_trays=True)


def test_projection_uses_the_learned_release_plane(monkeypatch):
    net = TransferNet()
    middle = np.array([0.318, -0.16])
    np.testing.assert_array_equal(net.release_point(middle), middle)
    outer = np.array([0.345, -0.362])
    before = net.pose(net.joints(np.r_[outer, 0.692]))
    assert before[2] > 0.699
    point = net.release_point(outer)
    radial = net.release_point(outer, radial=True)
    assert abs(point[1] - outer[1]) < abs(radial[1] - outer[1])
    assert 0 < np.linalg.norm(point - outer) <= 0.02001
    assert net.pose(net.joints(np.r_[point, 0.692]))[2] < 0.6945
    monkeypatch.setattr(net, "pose", lambda q: np.full((*q.shape[:-1], 3), 0.75))
    assert net.release_point(outer) is None


def test_repeated_tracking_loss_stops_before_release(monkeypatch):
    net = TransferNet()
    a = ReactivePlace(net, "left")
    obs = np.r_[net.params["q0"], np.zeros(7), 0.04 / 0.066]
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    monkeypatch.setattr(net, "locate", lambda *_: (np.array([0.31, -0.1]), np.array([0.01, 0.01])))
    a.rgb = blank
    status, cmd = a.step(obs)
    assert status is None and cmd[-1] < 0.01
    monkeypatch.setattr(net, "locate", lambda *_: None)
    for _ in range(4):
        a.rgb = blank
        status, cmd = a.step(obs)
        assert status is None and cmd[-1] < 0.01
    a.rgb = blank
    assert a.step(obs) == ("TRACK_LOST", None)


def test_faceted_motion_and_blocked_release():
    with laboratory("faceted") as lab:
        cell, _ = lab
        seed = 37000
        cell.reset(seed)
        q = cell.w.d.qpos.copy()
        cell.reset(37017)
        cell.reset(seed)
        np.testing.assert_allclose(cell.w.d.qpos, q, atol=1e-10, rtol=0)
        pick, net = AdaptiveNet(), TransferNet()
        row = trial(lab, pick, net, seed, "moving")
        assert row["success"] and abs(row["steps"][0]["slide_mm"]) == 54
        assert row["steps"][0]["contained"]
        row = trial(lab, pick, net, seed, "blocked")
        assert row["success"] and row["steps"][0]["place"] == "NO_VISIBLE_SLOT"
        assert row["steps"][0]["place_frames"] == 1
        assert cell.w.held == row["steps"][0]["target"]
        row = trial(lab, pick, net, 44001, "corner")
        assert row["success"] and row["steps"][0]["retained"]
        assert row["steps"][0]["adjustment_mm"] > 0


def test_sliding_fixture_and_claim_recording(tmp_path):
    folder = tmp_path / "run"
    recorder = Recorder(folder)
    rt = Runtime(reactive=True, moving_trays=True, recorder=recorder)
    try:
        w = rt.world
        start = w.d.mocap_pos.copy()
        assert rt.execute("pick", "blue")["status"] == "SUCCEEDED"
        assert rt.execute("place", "left")["status"] == "SUCCEEDED"
        after = rt.snapshot()[2]
        assert np.max(abs(after - start)) == pytest.approx(0.054)
        assert contained(w, "blue", "left")
        rt.emit("REPORTED", generation=1, goals={"blue": "left", "green": "skip", "red": "skip"})
    finally:
        rt.close()
        recorder.close()
    assert grade_claims(folder)[0]["success"]
    frames = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    np.testing.assert_allclose(frames[0]["mocap_pos"], start)
    np.testing.assert_allclose(frames[-1]["mocap_pos"], after)
    assert any(0 < np.max(abs(f["mocap_pos"] - start)) < 0.053 for f in frames)


def test_footprint_and_settling():
    w = SlidingWorld(42)
    layout = centers(902)
    arrange(w, layout)
    joint = w.d.joint("red")
    joint.qpos[:3] = [*layout["right"], 0.675]
    joint.qvel[:] = 0
    mj.mj_forward(w.m, w.d)
    assert contained(w, "red", "right")
    joint.qvel[4] = 1.0
    assert not contained(w, "red", "right")
    joint.qvel[:] = 0
    joint.qpos[0] += 0.041
    mj.mj_forward(w.m, w.d)
    assert not contained(w, "red", "right")


def test_hold_freezes_a_slide_without_dropping_the_grasp():
    rt = Runtime(reactive=True, moving_trays=True)
    try:
        assert rt.execute("pick", "blue")["status"] == "SUCCEEDED"
        rt.submit(
            Request(
                request_id="moving",
                skill="place",
                target="left",
                expected_scene_revision=rt.revision,
            )
        )
        before = rt.snapshot()[2]
        for _ in range(31):
            rt.capture_if_needed()
            rt.tick()
        event = rt.cancel(rt.active.id)
        assert event["status"] == "CANCELED"
        paused = rt.snapshot()[2]
        assert 0 < np.max(abs(paused - before)) < 0.054
        for _ in range(75):
            rt.tick()
        np.testing.assert_array_equal(paused, rt.snapshot()[2])
        assert rt.world.held == "blue"
    finally:
        rt.close()


def test_outer_slot_preserves_gripper_clearance():
    with laboratory("slender") as lab:
        row = trial(lab, AdaptiveNet(), TransferNet(), 97001, "corner")
        step = row["steps"][0]
        assert row["success"] and step["retained"] and step["contained"]
        assert step["place"] == "SUCCESS" and step["place_frames"] < 165
