"""Independent checks for physical contact, perception, bounded planning and composition."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live.instrument import Policy, Stroke, program, reading, validate
from taku_live.instrument_app import Bench, Order
from taku_live.instrument_orders import interpret, parse
from taku_live.instrument_scene import PROFILES, SPAN, STROKE, TEST, TRAIN
from taku_live.instrument_trials import lab, mission, score
from taku_live.instrument_vision import SCHEMA
from taku_live.planner import OpenAIPlanner, PlanningError
from taku_live.workshop_app import app_for


def test_schedule():
    assert parse("dial 80, Fader 6, plug in, plug out") == [
        ("dial", 80),
        ("fader", 6),
        ("plug", 100),
        ("plug", 0),
    ]
    for text in ("", "dial 101", "dial -1", "plug 50", "reach 0", ", ".join(["dial 80"] * 13)):
        with pytest.raises(ValueError):
            parse(text)
    assert not set(TEST) & set(TRAIN)


def test_control_boundaries_and_camera(tmp_path):
    net = Policy()
    with pytest.raises(ValueError):
        reading(net.see(np.zeros((256, 256, 3), dtype=np.uint8)), "dial")
    with pytest.raises(ValueError):
        net.see(np.zeros((1, 3)))
    p = np.array([0.2, -0.2, 0.75])
    for bad in [
        Stroke("press", p, 0.02),
        Stroke("arc", p, 0.02),
        Stroke("pinch", p, 1),
        Stroke("lower", np.zeros(3), 0.02),
    ]:
        with pytest.raises(ValueError):
            validate([bad])
    q = net.joint.joints(p)
    state = np.r_[q, np.zeros(7), 1.0]
    ref, cmd = net.control(Stroke("translate", p + [0.02, 0, 0], 0.01), None, state)
    assert 0 < ref[0] - net.joint.pose(q)[0] <= 0.00271 and cmd.shape == (8,)
    state[0] = np.nan
    with pytest.raises(ValueError):
        net.control(Stroke("reach", p, 0.02), ref, state)
    net.p["motor"][2, 0, 0] = np.nan
    np.savez(tmp_path / "invalid.npz", schema=SCHEMA, **net.p)
    with pytest.raises(ValueError):
        Policy(tmp_path / "invalid.npz")


def test_mirrored_oblique_rails_and_arc_composition():
    net = Policy()
    for yaw in (-0.27, 0.27):
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        start = np.array([0.195, -0.19])
        pivot = np.array([0.21, -0.314])
        pin = pivot + 0.042 * np.array([np.cos(-SPAN / 2), np.sin(-SPAN / 2)])
        points = np.array([pivot, pin, start + 0.076 * axis, start, [0.18, -0.071], [0.31, -0.07]])
        assert abs(reading(points, "fader") - 50) < 1e-6
        linear = program(points, "fader", 85, net.p["params"])
        displacement = linear[3].end[:2] - start
        assert np.allclose(displacement, axis * (0.35 * STROKE + net.p["params"][5]))
        arc = program(points, "dial", 100, net.p["params"])
        assert sum(q.kind == "arc" for q in arc) == 3
        assert [s.kind for s in arc[:3]] == [s.kind for s in linear[:3]]
        mating = program(points, "plug", 100, net.p["params"])
        assert [s.kind for s in mating][-4:] == ["advance", "open", "withdraw", "park"]
        # Mouth at 284 mm, blade length from grip center 48 mm.
        points[4] = [0.256, -0.07]  # 20 mm insertion
        assert "back_out" in [s.kind for s in program(points, "plug", 100, net.p["params"], 1)]
        deep = program(points, "plug", 100, net.p["params"], 2)
        assert deep[3].end[2] == deep[2].end[2]
        points[4] = [0.247, -0.07]  # 11 mm insertion
        recovery = program(points, "plug", 100, net.p["params"], 2)
        assert recovery[3].kind == "back_out"
        assert recovery[3].end[2] - recovery[2].end[2] == pytest.approx(0.002)
        assert recovery[4].end[1] - recovery[5].end[1] == pytest.approx(0.020)
        assert recovery[-4].end[2] == pytest.approx(recovery[2].end[2])
        small = program(points, "fader", 52, net.p["params"], 1)
        assert np.linalg.norm(small[3].end[:2] - start) < STROKE * 0.02 + net.p["params"][5]


def test_contact_cycle_under_disturbance(monkeypatch):
    net = Policy()
    with lab("oxide") as env:
        b, _ = env
        b.reset(42)
        assert not score(b, "plug", 100)["passed"]
        # Allow the initialization solve, then prohibit online IK.
        reset = b.reset

        def init(seed):
            reset(seed)
            monkeypatch.setattr(b.w.c, "solve", lambda *a: pytest.fail("Online inverse kinematics"))

        monkeypatch.setattr(b, "reset", init)
        row = mission(env, net, 42, parse("dial 82, fader 24, plug in, plug out"), stress=True)
        assert row["success"], row
        dial, fader, plug, out = row["steps"]
        assert dial["error"] <= 2 and fader["error"] <= 2
        assert 24 <= plug["depth_mm"] <= 30.5 and out["depth_mm"] < -25
        assert any(a["pinch"] for a in plug["attempts"])
        assert abs(plug["attempts"][0]["shift_mm"]) == 7
        assert plug["attempts"][0]["tracked"] >= 1
        assert b.w.contacts("plug") == 0
        bench = Bench(Order(profile="oxide", seed=42, sequence="dial 82"))
        for control in ("plug", "dial", "fader"):
            bench.closeup = control
            bench.photo(b, env[1])
            assert bench.image.startswith(b"\xff\xd8")


def test_refuse_blind_motion(monkeypatch):
    with lab("graphite") as env:
        monkeypatch.setattr(env[0], "image", lambda *a, **kw: np.zeros((256, 256, 3), np.uint8))
        row = mission(env, Policy(), 19, [("dial", 50)])
        assert row["failure"] == "OCCLUDED" and not row["steps"][0]["attempts"]


def test_language_order_is_bounded():
    sent = []
    ops = [{"control": "dial", "value": 57}, {"control": "plug", "value": 100}]

    def create(**kw):
        sent.append(kw)
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="schedule_instrument",
                    arguments=json.dumps({"operations": ops}),
                )
            ],
        )

    planner = OpenAIPlanner(SimpleNamespace(responses=SimpleNamespace(create=create)), "test")
    rgb = np.zeros((256, 256, 3), np.uint8)
    assert interpret(planner, "Tune to 57, then connect", rgb) == [("dial", 57), ("plug", 100)]
    assert len(sent) == 1 and not sent[0]["store"]
    assert [part["type"] for part in sent[0]["input"][0]["content"]] == [
        "input_text",
        "input_image",
    ]
    for ops in (
        [],
        [{"control": "plug", "value": 23}],
        [{"control": "dial", "value": True}],
        [{"control": "fader", "value": 25, "other": 1}],
        [{"control": "pose", "value": 5}],
    ):
        with pytest.raises(PlanningError):
            interpret(planner, "invalid", rgb)


def test_lab_is_local():
    order = Order(profile="oxide", seed=42, sequence="dial 40")
    desk = Bench(order)
    app = app_for(desk, 8015, page="instrument", profiles=PROFILES, request_type=Order)
    with TestClient(app, base_url="http://127.0.0.1:8015") as c:
        assert c.get("/").status_code == 200 and c.get("/instrument.js").status_code == 200
        assert c.get("/config").json()["model"] is None
        assert c.post("/start", json=order.model_dump()).status_code == 403
        for opts in ({"sequence": "bad"}, {"prompt": "dial 70"}, {"profile": "unknown"}):
            response = c.post(
                "/start", headers={"X-Taku": "dashboard"}, json={**order.model_dump(), **opts}
            )
            assert response.status_code == 409
