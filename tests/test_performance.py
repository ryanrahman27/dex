"""Driver-free tests of the stereo DJ signal path and all 17 recorded controls."""

import hashlib
import json
import re
import sys
import wave
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live.console_decks import app_for
from taku_live.console_mix import HZ, RATE, TICK, assess, edit_timeline, measures, transport
from taku_live.console_performance import DEMO, PARTS, example, plan, receipt_ok, step, validate
from taku_live.console_score import load_take

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "benchmarks/performance"
sys.path.insert(0, str(ROOT))
from experiments.isaac.performance_sound import grid, render_channel


@pytest.mark.parametrize(
    "folder", ["tuned", "channelA", "channelB", "test118", "test350", "test402"]
)
def test_physical_controls(folder):
    ep = load_take(FILES / folder)
    receipt_ok(ep["performance"])
    frames = ep["frames"]
    actual = assess(ep)
    actual["audio"] = measures(transport(frames, ep["performance"]["bpm"]))
    expected = json.loads((FILES / folder / "score.json").read_text())
    for key in ("max_grid_error_beats", "max_bpm_error"):
        if expected["audio"][key] is not None:
            assert actual["audio"].pop(key) == pytest.approx(expected["audio"].pop(key), abs=1e-9)
    assert actual == expected and actual["passed"]
    assert all(set(f["score"]) == set(PARTS) for f in frames)
    if folder == "tuned":
        assert ep["performance"] == json.loads((FILES / "plan.json").read_text())
        assert (
            ep["performance"]["photo"]
            == hashlib.sha256((FILES / "survey.jpg").read_bytes()).hexdigest()
        )
        assert len(edit_timeline(frames, [120, 128])) == 967
        with ZipFile(FILES / folder / "observations.zip") as z:
            assert z.testzip() is None
            assert all("rgb/" + f["rgb"] in z.namelist() for f in frames)


def test_board_coverage_and_no_ghost_inputs():
    seen = set()
    for folder in ("tuned", "channelA", "channelB"):
        ep = load_take(FILES / folder)
        seen.update(ep["tasks"])
    assert len(seen) == 17 and seen == set(PARTS)
    ep = load_take(FILES / "tuned")
    for f in ep["frames"]:
        f["score"]["jogB"] = 0.0
    assert not assess(ep)["passed"]
    assert measures(transport(ep["frames"], [120, 128]))["reverse_ticks"]["B"] == 0
    ep = load_take(FILES / "tuned")
    ep["frames"][10]["score"]["echoA"] = -0.009
    assert not assess(ep)["buttons_match"]


def reading(**values):
    return {"score": dict.fromkeys(PARTS, 0.0) | values}


def test_transport():
    frames = [
        reading(),
        reading(playB=-0.008),
        reading(playB=-0.009),
        reading(),
        reading(syncB=-0.009),
        reading(jogB=-0.19),
        reading(jogB=0.19),
        reading(jogB=0.19),
        reading(pitchB=-0.0165),
        reading(cueB=-0.009),
    ]
    rows = transport(frames, [120.0, 128.0])
    assert rows[2]["B"]["playing"]
    assert rows[4]["B"]["bpm"] == 120.0
    assert rows[4]["phase_error"] < 1e-6
    assert rows[5]["B"]["end"] < rows[5]["B"]["start"]
    assert rows[6]["B"]["end"] > rows[6]["B"]["start"]
    assert not rows[7]["B"]["scratch"] and rows[7]["phase_error"] < 1e-6
    assert not rows[8]["B"]["sync"] and rows[8]["B"]["bpm"] == pytest.approx(121.6)
    assert rows[9]["B"]["beat"] == 0 and not rows[9]["B"]["playing"]


def test_signal_uses_measured_rotation_and_slip():
    rows = transport([reading(), reading(jogA=-0.12), reading(jogA=-0.12)], [120.0, 128.0])
    ramp = np.repeat((np.arange(RATE) / RATE)[:, None], 2, axis=1)
    x = render_channel(ramp, rows, "A", 120.0)
    assert x[TICK + 300, 0] > x[TICK + 550, 0]
    assert x[TICK * 2 + 240, 0] == pytest.approx(2 / HZ + 240 / RATE)
    rolls = transport([reading(loopA=-0.009)] + [reading()] * 85, [120, 128])
    assert max(r["A"]["beat"] for r in rolls) < 4.001
    assert rolls[-1]["A"]["beat"] < 2
    echo = transport([reading(echoA=-0.008)] + [reading()] * 25, [120, 128])
    click = np.zeros((RATE, 2))
    click[55, 0] = 1
    delayed = render_channel(click, echo, "A", 120)
    assert delayed[55 + round(0.375 * RATE), 1] == pytest.approx(0.49)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [step("unknown")],
        [step("pitchB", 11)],
        [step("filterA", float("nan"))],
        [step("jogA", 1.5)],
        [step("cross", True)],
        [step("playB", 1)],
        [step("wait", 3)],
        [step("playA")] * 21,
    ],
)
def test_bounded_score(bad):
    with pytest.raises(ValueError):
        validate(bad)


def test_tool_response_is_validated():
    def create(**kw):
        assert kw["model"] == "gpt-6.3-astra" and not kw["store"]
        assert not kw["parallel_tool_calls"]
        body = SimpleNamespace(
            type="function_call", name="perform", arguments=json.dumps({"moves": example()})
        )
        return SimpleNamespace(model=kw["model"], status="completed", output=[body])

    doc = plan(
        SimpleNamespace(responses=SimpleNamespace(create=create)),
        DEMO,
        (FILES / "survey.jpg").read_bytes(),
    )
    assert doc == json.loads((FILES / "plan.json").read_text())


def test_local_tracks_and_server_boundary():
    client = TestClient(app_for(), base_url="http://localhost")
    page = client.get("/").text
    headers = {"origin": "http://localhost", "x-booth": re.search('nonce="(.*?)"', page)[1]}
    assert client.post("/take", json={}).status_code == 403
    assert client.post("/take", json={"goal": "play B"}, headers=headers).status_code == 403
    assert client.get("/state").json()["bpm"] == [120, 128]
    x = np.zeros(RATE * 12, dtype="<i2")
    x[:: RATE // 2] = 29000
    assert grid(x[:, None])[0] == pytest.approx(120, abs=0.2)
    data = BytesIO()
    with wave.open(data, "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        out.writeframes(x.tobytes())
    assert client.post("/tracks/A", content=data.getvalue(), headers=headers).status_code == 200
    assert client.post("/take", json={}, headers=headers).status_code == 422
    assert client.post("/tracks/B", content=b"bad", headers=headers).status_code == 422
    assert (
        client.post("/tracks/B?bpm=114", content=data.getvalue(), headers=headers).json()["bpm"]
        == 114
    )
    assert client.post("/tracks/reset", headers=headers).status_code == 200
    assert not any(client.get("/state").json()["loaded"])
