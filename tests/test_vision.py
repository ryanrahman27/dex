"""Observation boundaries are tested independently of physical task scores."""

import json

import numpy as np
import pytest

from taku_live.evaluation import sort
from taku_live.runtime import BUNDLED, SKILLS, Request, Runtime
from taku_live.sensors import read_encoders
from taku_live.sim import World
from taku_live.vision import SIZE, Unseen, VisualMotion, load_visual, locate


@pytest.fixture
def visual(model):
    rt = Runtime(world=World(42, model), vision=True)
    try:
        yield rt
    finally:
        rt.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_visual_sort_and_physical_grade(visual, reverse):
    result = sort(visual, reverse)
    assert result["success"], result
    assert len(result["calls"]) == 6 and visual.world.held is None
    assert visual.state()["mode"] == "rgb-proprioception"
    assert not ({"tip", "held", "locations"} & visual.state().keys())


def test_actor_and_dispatch_do_not_query_privileged_signals(visual, monkeypatch):
    def forbidden(*args):
        pytest.fail("Privileged read during visual inference")

    w = visual.world
    with monkeypatch.context() as patch:
        for method in ("location", "pos", "contacts", "free_slot"):
            patch.setattr(w, method, forbidden)
        for name in ("held", "tip"):
            patch.setattr(World, name, property(forbidden))
        for skill, target in [("pick", "red"), ("place", "right")]:
            assert visual.execute(skill, target)["status"] == "SUCCEEDED"
            state = visual.state()
            assert state["available"] == SKILLS
            assert all("held" not in event for event in state["events"])
    assert w.location("red") == "right"


def test_missing_pixels_do_not_trigger_oracle_fallback(visual):
    visual.submit(
        Request(request_id="blind", expected_scene_revision=0, skill="pick", target="blue")
    )
    while visual.active:
        actor = visual.active.policy
        if actor.phase == "observe":
            actor.rgb = np.zeros((448, 448, 3), dtype=np.uint8)
        visual.tick()
    assert visual.history[-1]["reason"] == "TARGET_NOT_VISIBLE"
    assert visual.world.held is None


def test_rgb_position_changes_with_pixels():
    image = np.zeros((448, 448, 3), dtype=np.uint8)
    image[140:182, 140:182, 2] = 230
    a = locate(image, "blue")
    b = locate(np.roll(image, 20, axis=1), "blue")
    np.testing.assert_allclose(b - a, [0.02, 0], atol=0.001)
    with pytest.raises(Unseen, match="TARGET_NOT_VISIBLE"):
        locate(image, "red")


def test_full_bin_and_wrong_gripper(visual):
    assert visual.execute("place", "left")["reason"] == "CHECK_GRIPPER"
    for color in ["blue", "green"]:
        assert visual.execute("pick", color)["status"] == "SUCCEEDED"
        assert visual.execute("place", "left")["status"] == "SUCCEEDED"
    assert visual.execute("pick", "red")["status"] == "SUCCEEDED"
    assert visual.execute("place", "left")["reason"] == "NO_VISIBLE_SLOT"
    assert visual.world.held == "red"
    assert visual.execute("place", "right")["status"] == "SUCCEEDED"


def test_visual_encoders_and_weights(visual, tmp_path):
    enc = read_encoders(visual.world)
    np.testing.assert_allclose(enc.tip, visual.world.tip, atol=1e-5)
    assert enc.q.shape == enc.dq.shape == (7,) and 0.06 < enc.width < 0.07
    path = BUNDLED / "vision" / "pick.json"
    params = load_visual(path, "pick")
    assert params.size == SIZE and np.any(params)
    actor = VisualMotion("pick", "blue", params)
    actor.xy = np.array([0.18, -0.08])
    response = actor.network(enc, enc.tip)
    actor.xy += [0, -0.22]
    assert not np.allclose(actor.network(enc, enc.tip), response)
    with pytest.raises(ValueError):
        load_visual(path, "place")
    bad = json.loads(path.read_text())
    bad["parameters"][5] = float("inf")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_visual(path, "pick")
