"""Checks for the sound and image feedback, feedback policies and continuous recording."""

import base64
import gzip
import hashlib
import json
import re
import threading
import wave
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live.console_conductor import CHOICES, MANUAL, MODEL, decide, sound, valid
from taku_live.console_listen import listen, pitch, target_pitch, wrist
from taku_live.console_live import app_for, replay
from taku_live.console_mix import assess
from taku_live.console_performance import step
from taku_live.console_radio import HZ, RATE, N, Radio, wrap
from taku_live.console_score import load_take

PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "listening"


def test_trace_and_feedback_provenance():
    report = json.loads((PATH / "report.json").read_text())
    ep = load_take(PATH)
    assert assess(ep)["passed"]
    assert [r["move"] for r in report["completed"]] == MANUAL
    assert report["buttons"] and [k for _, k in report["buttons"]] == ["playB"]
    assert report["final"]["mix"] == 100
    assert report["final"]["reverse"][1] > 20
    assert report["result"] == "Set complete"
    assert report["source"] == "astra"
    with gzip.open(PATH / "timeline.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    with wave.open(str(PATH / "master.wav")) as f:
        assert (
            f.getnframes() == len(rows) * N and f.getframerate() == RATE and f.getnchannels() == 2
        )
        pcm = f.readframes(f.getnframes())
    assert [s for row in rows for s in row["inputs"]] == [r["score"] for r in ep["frames"][1:]]
    ok = [r for r in report["decisions"] if "action" in r]
    assert len(ok) == 8
    assert [r["action"] for r in ok if r["action"]["control"] not in ("listen", "end")] == MANUAL
    assert len({d["audio_sha256"] for d in ok}) == len(ok)
    assert len({d["images"][0] for d in ok}) > 4
    for turn in ok:
        assert turn["model"] == MODEL and turn["received"] > turn["at"]
        end = round(turn["at"] * RATE) * 4
        snippet = pcm[end - round(turn["seconds"] * RATE) * 4 : end]
        assert hashlib.sha256(sound(snippet)).hexdigest() == turn["audio_sha256"]
        images = {}
        for frame in rows[: round(turn["at"] * HZ) + 1]:
            for k in ("scene", "wrist"):
                if k in frame:
                    images[k] = hashlib.sha256(base64.b64decode(frame[k])).hexdigest()
        assert turn["images"] == list(images.values())


def test_pair_rollout():
    ep = load_take(PATH / "strokes")
    assert assess(ep)["passed"]
    assert [
        (m["control"], m["value"])
        for m in ep["performance"]["moves"]
        if m["control"].startswith("jog")
    ] == [("jogA", 2), ("jogB", 3)]


@pytest.mark.parametrize("gain", [0.9, 1.0, 1.09])
def test_learned_reversal_and_return(gain):
    x = v = distance = 0
    history = []
    for t in range(32):
        v = 0.95 * gain * wrist(x, v, distance, t, 0.0225) + 0.05 * v
        x += v
        distance += abs(v)
        history.append(x)
    assert min(history) < -0.38 and max(history) > 0.38
    assert np.argmin(history) < np.argmax(history) and abs(x) < 0.12
    assert abs(wrist(0.4, 0, 0.4, 16, 0.022) - wrist(-0.4, 0, 0.4, 16, 0.022)) > 0.001


@pytest.mark.parametrize("bpm", [98.0, 111.3, 137.0, 153.0])
def test_raw_audio_rate_and_shift(bpm):
    t = np.arange(10 * RATE) / RATE

    def pulse(offset):
        s = (t - offset) % (60 / bpm)
        return np.exp(-40 * s) * (np.sin(2 * np.pi * 85 * s) + 0.24 * np.sin(2 * np.pi * 1760 * s))

    b, p, _ = listen(pulse(0.152))
    b2, p2, _ = listen(pulse(0.225))
    assert abs(b - bpm) < 0.3 and abs(b2 - bpm) < 0.3
    assert wrap(p - p2) == pytest.approx(0.073 * bpm / 60, abs=0.025)


def test_bend_both_directions_and_no_sync():
    with pytest.raises(ValueError):
        listen(np.zeros(RATE * 8))
    with pytest.raises(ValueError):
        target_pitch(150, 100)
    for a, b in [(117.0, 124.0), (123.0, 116.0), (128.0, 128.0)]:
        rate = 1 + target_pitch(a, b) / 100
        assert abs(rate * b - a) < 0.1
        for phase in [-0.39, 0.35]:
            for _ in range(40):
                correction = np.clip(pitch(b * rate / a - 1, phase), -0.06, 0.06)
                phase = wrap(phase + ((rate + correction) * b - a) / 240)
            assert abs(phase) < 0.01
    assert "syncB" not in CHOICES and "syncA" not in CHOICES


def test_weak_subdivision_cannot_rephase_a_deck(monkeypatch):
    monkeypatch.setattr("taku_live.console_radio.cue", lambda x: (125.0, 0, 0.0))
    radio = Radio([np.zeros((RATE, 2))] * 2)

    def estimate(quality):
        return radio.correct((radio.heads, [(125.0, 0.24, quality), (125.0, 0.0, 0.4)]))

    for confidence in [0.171, 0.185, 0.198, 0.44, 0.45, 0.15]:
        assert not estimate(confidence)
        assert radio.decks[0].phase == 0.0
    assert not estimate(0.4)
    assert not estimate(0.4)
    assert estimate(0.4)
    assert radio.decks[0].phase == pytest.approx(0.144)


def test_stream_uses_physical_telemetry(monkeypatch):
    monkeypatch.setattr("taku_live.console_radio.cue", lambda x: (115.0, 0, 0.0))
    radio = Radio([np.zeros((RATE, 2), dtype=float)] * 2)
    radio.apply(radio.score | {"playB": -0.009, "jogA": -0.12})
    radio.render()
    radio.apply(radio.score.copy())
    radio.render()
    assert radio.events == [(0, "playB")]
    assert radio.decks[0].reverse == 1 and radio.decks[1].playing
    with pytest.raises(ValueError):
        radio.apply(radio.score | {"syncB": -0.008})
    with pytest.raises(ValueError):
        radio.apply({"cross": 0})
    assert radio.motion(step("matchB"))["control"] == "pitchB"


@pytest.mark.parametrize(
    "item",
    [step("syncB"), step("jogA", 3.1), step("matchB", 1), step("playA", True), step("cross", 101)],
)
def test_action_bounds(item):
    with pytest.raises(ValueError):
        valid(item)


def test_director_payload_and_audio_size():
    def create(**kw):
        assert kw["model"] == MODEL and not kw["store"] and not kw["parallel_tool_calls"]
        parts = kw["input"][0]["content"]
        assert [x["type"] for x in parts] == [
            "input_text",
            "input_audio",
            "input_text",
            "input_image",
        ]
        data = base64.b64decode(parts[1]["audio_url"].split(",")[1])
        with wave.open(BytesIO(data)) as f:
            assert f.getnframes() / f.getframerate() == 12
        assert len(parts[1]["audio_url"]) < 400000
        call = SimpleNamespace(
            type="function_call", name="gesture", arguments=json.dumps(step("listen"))
        )
        return SimpleNamespace(model=MODEL, status="completed", output=[call])

    nxt, proof = decide(
        SimpleNamespace(responses=SimpleNamespace(create=create)),
        "Mix",
        {},
        bytes(12 * 4 * RATE),
        [("scene", "YWJj")],
    )
    assert proof["seconds"] == 12 and nxt == step("listen")


def test_replay_http_boundary_and_stop():
    client = TestClient(app_for(recording=PATH), base_url="http://localhost")
    page = client.get("/").text
    headers = {"origin": "http://localhost", "x-booth": re.search('nonce="(.*?)"', page)[1]}
    assert client.post("/session", json={}).status_code == 403
    assert client.post("/session", json={"goal": "play"}, headers=headers).status_code == 422
    assert client.post("/stop", headers=headers).status_code == 200
    stop = threading.Event()
    result = []

    def emit(block):
        result.append(block)
        stop.set()

    replay(PATH, emit, stop)
    assert len(base64.b64decode(result[0]["pcm"])) == 4 * N and result[-1]["finished"]
