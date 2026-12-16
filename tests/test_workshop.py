"""Legal chains, independent audits, perception and prompt isolation in the workshop."""

import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live import workshop_trials as trials
from taku_live.planner import OpenAIPlanner, PlanningError
from taku_live.workshop import Actor, Policy
from taku_live.workshop_app import Desk, Request, app_for
from taku_live.workshop_language import ASTRA, LAYOUTS, interpret
from taku_live.workshop_orders import Order, installed, layout, panel, plan, validate
from taku_live.workshop_scene import BODY, HELD_OUT, TRAIN, observe
from taku_live.workshop_vision import SCHEMA


def test_all_arrangements_and_invalid_calls():
    assert not set(TRAIN).intersection(HELD_OUT)
    assert len(LAYOUTS) == 34
    for start in LAYOUTS:
        for target in LAYOUTS:
            if start == target and "-" in target:
                with pytest.raises(ValueError):
                    plan(start, target)
            else:
                order = plan(start, target)
                assert validate(start, order).goal == target
                assert 1 <= len(order.calls) <= 15
    assert len(plan("GBR", "RGB").calls) == 15
    assert layout("ryb") == "RGB"
    for bad in ("RBB", "GO", "xxx", "four"):
        with pytest.raises(ValueError):
            layout(bad)
    for calls in (
        ("pick_red",),
        ("open_drawer", "open_drawer"),
        ("open_drawer", "pick_red", "pick_gold"),
        ("open_drawer", "insert_one"),
        ("test_panel",),
        ("set_pose",),
        ("open_drawer", "pick_red", "close_drawer"),
        ("open_drawer", "pick_blue", "insert_one"),
    ):
        with pytest.raises(ValueError):
            validate("R--", Order("RGB", calls, True))


def test_bad_inputs_fail_closed(tmp_path):
    net = Policy()
    with pytest.raises(ValueError, match="FIXTURE_OCCLUDED"):
        net.read(np.zeros((192, 192, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        net.read(np.zeros((128, 128, 3), dtype=np.uint8))
    net.p["seat"][0, 1, 1] = np.nan
    np.savez(tmp_path / "broken.npz", schema=SCHEMA, **net.p)
    with pytest.raises(ValueError):
        Policy(tmp_path / "broken.npz")


def test_camera_reads_occlusion_and_storage():
    net = Policy()
    with trials.laboratory("compact") as (b, r):
        for start in ("---", "B--", "-GR", "RGB"):
            b.reset(12, installed=installed(start))
            closed = net.read(observe(r, b.d))
            assert panel(closed) == start and not closed.opened
            assert closed.locations.count(None) == start.count("-")
            b.reset(12, 1, installed(start))
            opened = net.read(observe(r, b.d))
            assert opened.opened and panel(opened) == start and None not in opened.locations
            assert {x for x in opened.locations if x < 3} == {
                b.carriers[i] for i in range(3) if i not in installed(start)
            }
        obs = np.r_[net.joint.p["q0"], np.zeros(7), 1.0]
        assert Actor(net, "close_drawer", opened, None).step(obs) == ("NO_IMAGE", None)
        b.d.joint(BODY[0]).qpos[2] += 0.008
        mj.mj_forward(b.m, b.d)
        assert trials.audit(b, [3, 4, 5], None, True)[0] == "SEAT_RED"


def test_astra_dispatches_a_full_physical_build(monkeypatch):
    # A valid order that differs from deterministic local slot order.
    program = [
        "open_drawer",
        "pick_blue",
        "insert_three",
        "pick_red",
        "insert_one",
        "pick_gold",
        "insert_two",
        "close_drawer",
        "test_panel",
    ]
    seen = []

    def create(**kw):
        seen.append(kw)
        args = json.dumps({"goal": "RGB", "test": True, "calls": program})
        return SimpleNamespace(
            status="completed",
            output=[SimpleNamespace(type="function_call", name="schedule_skills", arguments=args)],
        )

    planner = OpenAIPlanner(SimpleNamespace(responses=SimpleNamespace(create=create)), ASTRA)

    def forbidden(*a, **kw):
        pytest.fail("Online solver or privileged observation")

    with trials.laboratory("alloy") as lab:
        b = lab[0]
        original = trials.drive_direct

        def guarded(w, actor):
            with monkeypatch.context() as m:
                for name in ("pos", "contacts", "location"):
                    m.setattr(w, name, forbidden)
                for name in ("solve", "tip"):
                    m.setattr(w.c, name, forbidden)
                for name in ("targets", "socket", "carrier"):
                    m.setattr(b, name, forbidden)
                return original(w, actor)

        monkeypatch.setattr(trials, "drive_direct", guarded)
        row = trials.mission(
            lab, Policy(), 70, "---", lambda rgb: interpret(planner, "blue first", rgb)
        )
        assert row["success"], row.get("failure")
        assert [s["action"] for s in row["steps"]] == program
        assert all(s["physical"] for s in row["steps"])
        assert row["steps"][0]["travel_mm"] > 96
        assert row["steps"][-1]["stroke_mm"] >= 4
        assert b.verified and b.slide < 0.006
    assert len(seen) == 1 and not seen[0]["store"] and seen[0]["model"] == ASTRA
    text, img = seen[0]["input"][0]["content"]
    assert text == {"type": "input_text", "text": "blue first"}
    assert img["image_url"].startswith("data:image/png;base64,")
    for program in ([], ["set_joint"], ["open_drawer"] * 19):
        with pytest.raises(PlanningError):
            interpret(planner, "bad", np.zeros((192, 192, 3), np.uint8))


def test_unsafe_schedule_stops_before_motion():
    with trials.laboratory("studio") as lab:
        row = trials.mission(
            lab, Policy(), 19, "RGB", Order("RGB", ("open_drawer", "pick_blue", "insert_one"), True)
        )
        assert not row["steps"] and row["failure"] == "SLOT_OCCUPIED"
        assert lab[0].slide < 0.001


def test_dashboard_local_only():
    req = Request(seed=12, profile="alloy", start="---", goal="RGB")
    desk = Desk(req)
    with TestClient(app_for(desk, 8012), base_url="http://127.0.0.1:8012") as c:
        assert c.get("/").status_code == 200
        assert c.get("/config").json()["model"] is None
        assert c.post("/stop").status_code == 403
        h = {"X-Taku": "dashboard"}
        assert c.post("/stop", headers={**h, "Origin": "https://other.test"}).status_code == 403
        for opt in ({"prompt": "build"}, {"goal": "GGG"}, {"profile": "x"}):
            res = c.post("/start", headers=h, json={**req.model_dump(), **opt})
            assert res.status_code == 409
        assert not desk.info["busy"]
