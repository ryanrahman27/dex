"""End-to-end tower assembly, independent grading and the language boundary."""

import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live import hanoi_trials
from taku_live.hanoi import PADS, PIECES, SCHEMA, WEIGHTS, HanoiNet, StackSkill, legal, moved, plan
from taku_live.hanoi_app import Desk, Request, app_for
from taku_live.hanoi_goals import code, configuration, interpret, length, route
from taku_live.hanoi_scene import TEST, TRAIN, observe
from taku_live.hanoi_trials import laboratory, mission
from taku_live.planner import OpenAIPlanner, PlanningError
from taku_live.sim import World


def test_full_state_graph_and_checkpoints():
    assert not set(TRAIN).intersection(TEST)
    boards = list(product(range(3), repeat=3))
    for start in boards:
        assert configuration(code(start)) == start
        for goal in boards:
            current = start
            path = plan(current, goal)
            assert len(path) <= 7
            for action in path:
                assert action in legal(current)
                current = moved(current, *action)
            assert current == goal
    assert length((0, 0, 0), route("C B A")) == 21
    with pytest.raises(ValueError):
        moved((0, 0, 0), 1, 2)
    with pytest.raises(ValueError):
        moved((0, 1, 2), 1, 0)
    for text in ("", "Z", "AB", "A B C A B"):
        with pytest.raises(ValueError):
            route(text)


def test_reject_bad_camera_and_parameters(tmp_path):
    net = HanoiNet()
    with pytest.raises(ValueError, match="BOARD_OCCLUDED"):
        net.board(np.zeros((160, 160, 3), dtype=np.uint8))
    skill = StackSkill(net, "lift", 0, 0, 2, [0.25, -0.06])
    sensors = np.r_[net.p["q0"], np.zeros(7), 1.0]
    for _ in range(4):
        assert skill.step(sensors) == (None, None)
    assert skill.step(sensors) == ("CAMERA_TIMEOUT", None)
    net.p["stack"][1, 1, 2] = np.nan
    np.savez(tmp_path / "bad.npz", schema=SCHEMA, **net.p)
    with pytest.raises(ValueError, match="Invalid stacking layer"):
        HanoiNet(tmp_path / "bad.npz")


def test_all_layouts_and_wrong_support():
    net = HanoiNet()
    with laboratory("heavy") as (b, r):
        for seed, state in enumerate(product(range(3), repeat=3)):
            b.reset(seed, state)
            assert b.grade(state)
            assert net.board(observe(r, b.d))[0] == state
        b.d.joint("green").qpos[2] += 0.005
        mj.mj_forward(b.m, b.d)
        assert not b.grade(state)


def test_full_chain_only_rgb_and_encoders(monkeypatch):
    original = hanoi_trials.run_skill

    def forbidden(*args, **kwargs):
        pytest.fail("Privileged read inside skill")

    def guarded(lab, *args, **kwargs):
        w = lab[0].w
        with monkeypatch.context() as mp:
            for name in ("pos", "contacts", "location"):
                mp.setattr(w, name, forbidden)
            for name in ("tip", "held"):
                mp.setattr(World, name, property(forbidden))
            for name in ("solve", "tip"):
                mp.setattr(w.c, name, forbidden)
            mp.setattr(lab[0], "grade", forbidden)
            return original(lab, *args, **kwargs)

    monkeypatch.setattr(hanoi_trials, "run_skill", guarded)
    with laboratory("novel") as lab:
        snapshots = []
        row = mission(
            lab,
            HanoiNet(),
            42,
            (0, 0, 0),
            [(2, 2, 2)],
            observe_board=lambda r, img: snapshots.append(len(r["moves"])),
        )
        assert row["success"], row.get("failure")
        assert snapshots == list(range(8))
        assert lab[0].grade((2, 2, 2))
        for move in row["moves"]:
            assert [s["skill"] for s in move["calls"]] == ["lift", "stack"]
            assert all(s["physical"] and s["updates"] for s in move["calls"])


def test_mismatched_perception_aborts(monkeypatch):
    net = HanoiNet()
    monkeypatch.setattr(net, "board", lambda img: ((1, 1, 1), None, None))
    with laboratory("standard") as lab:
        row = mission(lab, net, 42, (0, 0, 0), [(2, 2, 2)])
        assert row["failure"] == "PERCEPTION_MISMATCH"
        assert not row["moves"]


def test_prompt_only_sends_instruction_and_rgb():
    calls = []

    def create(**kw):
        calls.append(kw)
        return SimpleNamespace(
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="set_checkpoints",
                    arguments=json.dumps({"boards": boards}),
                )
            ],
        )

    planner = OpenAIPlanner(SimpleNamespace(responses=SimpleNamespace(create=create)))
    boards = ["CBA", "ACB", "CCC"]
    rgb = np.zeros((160, 160, 3), dtype=np.uint8)
    assert interpret(planner, "reorder", rgb) == route("CBA ACB C")
    assert len(calls) == 1 and not calls[0]["store"]
    text, img = calls[0]["input"][0]["content"]
    assert text == {"type": "input_text", "text": "reorder"}
    assert img["image_url"].startswith("data:image/png;base64,")
    for boards in ([], ["DDD"], ["AAA"] * 5, "CCC"):
        with pytest.raises(PlanningError):
            interpret(planner, "test", rgb)


def test_dashboard_guards():
    req = Request(seed=42, start="A", profile="standard", route="C")
    desk = Desk(req, None)
    with TestClient(app_for(desk, 8009), base_url="http://127.0.0.1:8009") as c:
        assert c.get("/").status_code == 200
        assert c.get("/config").json()["model"] is None
        assert c.get("/state").json()["status"] == "Ready"
        assert c.post("/stop").status_code == 403
        headers = {"X-Taku": "dashboard"}
        assert (
            c.post("/stop", headers={**headers, "Origin": "http://other.test"}).status_code == 403
        )
        for extra in ({"goal": "test"}, {"route": "invalid"}, {"route": "A"}):
            assert (
                c.post("/start", headers=headers, json={**req.model_dump(), **extra}).status_code
                == 409
            )
        assert c.post("/stop", headers=headers).status_code == 200


def test_preview_and_control_finish_on_same_board():
    req = Request(seed=42, start="CAA", profile="novel", route="A", speed=4)
    desk = Desk(req, None)
    desk.execute(req, configuration(req.start), route(req.route))
    assert desk.info["status"] == "Complete"
    assert desk.info["verified"] == desk.info["total"] == 2
    assert desk.info["observed"] == "AAA"
    assert desk.image.startswith(b"\xff\xd8") and desk.eye.startswith(b"\xff\xd8")


def test_published_trajectories_match_weights_and_goals():
    path = Path(__file__).resolve().parents[1] / "benchmarks/hanoi/release.json"
    report = json.loads(path.read_text())
    assert report["sha256"] == hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    rows = report["results"]
    assert sorted(r["seed"] for r in rows) == list(range(170000, 170180))
    for row in rows:
        assert row["profile"] in TEST
        state = tuple(row["start"])
        goals = list(map(tuple, row["goals"]))
        assert row["required"] == length(state, goals)
        for move in row["moves"]:
            i = PIECES.index(move["piece"])
            assert PADS[state[i]] == move["from"]
            state = moved(state, i, PADS.index(move["to"]))
            if row["success"]:
                assert [s["skill"] for s in move["calls"]] == ["lift", "stack"]
                assert all(s["physical"] and s["status"] == "SUCCESS" for s in move["calls"])
            if goals and state == goals[0]:
                goals.pop(0)
        if row["success"]:
            assert not goals and len(row["moves"]) == row["required"]
