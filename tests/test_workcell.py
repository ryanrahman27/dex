import json

import mujoco as mj
import numpy as np
import pytest

from taku_live.evaluation import recovery, sort
from taku_live.policy import load_policy
from taku_live.recording import Recorder
from taku_live.runtime import BUNDLED, Runtime
from taku_live.scene import ARM, BINS, COLORS, GRIP, TABLE
from taku_live.sim import World


def test_engine_and_idle(rt):
    w = rt.world
    assert mj.mj_versionString() == "4.0.1"
    assert w.m.nu == 8 and w.m.opt.timestep == 0.001
    assert [w.m.actuator(i).name for i in w.c.a] == [*ARM, GRIP]
    start = w.d.qpos.copy()
    for _ in range(200):
        rt.tick()
    np.testing.assert_allclose(w.d.qpos, start, atol=0.0005)
    assert w.d.ncon == 12
    assert not any(w.d.warning.number)
    w.reset(42)
    np.testing.assert_array_equal(start, w.d.qpos)


def test_ik_and_reach_limit(rt):
    w = rt.world
    for xy in [*BINS.values(), *(w.pos(n)[:2] for n in COLORS)]:
        target = np.r_[xy, TABLE + 0.01]
        q = w.c.solve(target, w.home)
        data = mj.MjData(w.m)
        data.qpos[w.c.q] = q
        mj.mj_forward(w.m, data)
        np.testing.assert_allclose(w.c.tip(data), target, atol=0.0004)
    with pytest.raises(ValueError, match="Unreachable"):
        w.c.solve([3, 0, 2], w.home)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("checkpoints", [BUNDLED, None])
def test_complete_sort(model, reverse, checkpoints):
    rt = Runtime(world=World(42, model), checkpoints=checkpoints)
    result = sort(rt, reverse)
    assert result["success"], result
    assert rt.world.held is None
    assert not any(rt.world.d.warning.number)
    assert len(result["calls"]) == 6


def test_hold_and_change_destination(rt):
    assert rt.execute("pick", "blue")["status"] == "SUCCEEDED"
    for _ in range(500):
        rt.tick()
    w = rt.world
    assert w.held == "blue" and w.pos("blue")[2] > TABLE + 0.065
    assert rt.execute("place", "right")["status"] == "SUCCEEDED"
    assert w.location("blue") == "right"
    assert rt.execute("pick", "blue")["status"] == "SUCCEEDED"
    assert rt.execute("place", "left")["status"] == "SUCCEEDED"


def test_perturbation(rt):
    assert recovery(rt)["success"]
    assert [e["status"] for e in rt.history][2:4] == ["INTERFERENCE", "FAILED"]


def test_invalid_checkpoint(tmp_path):
    path = tmp_path / "bad.json"
    config = json.loads((BUNDLED / "pick.json").read_text())
    config["parameters"][0] = float("nan")
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_policy(path, "pick")
    with pytest.raises(ValueError):
        load_policy(BUNDLED / "pick.json", "place")


def test_trace(model, tmp_path):
    folder = tmp_path / "episode"
    rec = Recorder(folder)
    try:
        rt = Runtime(world=World(43, model), recorder=rec)
        rt.execute("pick", "red")
        rt.execute("place", "right")
    finally:
        rec.close()
    frames = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    assert events[-1]["status"] == "SUCCEEDED"
    assert any(frame["held"] == "red" for frame in frames)
    assert len(frames[-1]["qpos"]) == model.nq
    assert len(frames[-1]["qvel"]) == model.nv
    assert np.max(np.abs(np.diff([f["ctrl"] for f in frames], axis=0))) < 0.105
    np.testing.assert_allclose(np.diff([f["sim_time"] for f in frames]), 0.04)
    assert json.loads((folder / "episode.json").read_text())["seed"] == 43
