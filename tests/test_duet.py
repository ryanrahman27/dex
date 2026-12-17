"""Physical-only transport, two-hand direction and recorded session regression tests."""

import gzip
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from experiments.isaac.duet_benchmark import measure
from taku_live.console_conductor import INTRO, MANUAL, valid
from taku_live.console_listen import RATE, backbeat
from taku_live.console_performance import SLIDE, step
from taku_live.console_radio import SECONDS_PER_RADIAN, N, Radio
from taku_live.console_score import load_take

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "duet"


@pytest.fixture
def mixer(monkeypatch):
    monkeypatch.setattr("taku_live.console_radio.cue", lambda _: (120, 0, 0.0))
    radio = Radio([np.zeros((RATE, 2), dtype=float)] * 2)
    radio.apply(radio.score | {"playB": -0.009})
    radio.fresh = True
    return radio


@pytest.mark.parametrize("side,sign", [("B", -1), ("A", 1)])
def test_only_physical_deltas_change_transport(mixer, side, sign):
    a, b = mixer.decks
    b.phase = 0.2
    request = valid(step("match" + side))
    assert mixer.motion(request)["control"] == "pitch" + side
    mixer.finish(request)
    assert sign * mixer.advice("jog") > 0
    assert mixer.advice("verify") == 0
    for _ in range(20):
        mixer.render()
    assert mixer.heads == (RATE, RATE)
    assert mixer.drift() == pytest.approx(0.2)
    target, other = (a, b) if side == "A" else (b, a)
    mixer.apply(mixer.score | {"pitch" + side: -0.3 * SLIDE, "jog" + side: sign * 0.012}, True)
    mixer.render()
    expected = RATE + N * 0.97 + sign * 0.012 * SECONDS_PER_RADIAN * RATE
    assert target.head == pytest.approx(expected)
    assert other.head == RATE + N
    mixer.apply(mixer.score.copy(), True)
    mixer.render()
    assert target.head == pytest.approx(expected + N * 0.97)
    mixer.tick += 60
    assert mixer.advice("jog") is None
    assert mixer.advice("verify") is None
    assert "bend" not in mixer.status()


def test_loop_and_slip_are_different_from_a_nudge(mixer):
    deck = mixer.decks[1]
    mixer.apply(mixer.score | {"jogB": -0.6, "loopB": -0.008})
    mixer.render()
    assert deck.head == N and deck.reverse == 1
    assert deck.travel == 0
    assert deck.loop == (0, RATE * 2)
    for _ in range(39):
        mixer.render()
    assert deck.head == 0
    mixer.apply(mixer.score | {"loopB": 0})
    mixer.apply(mixer.score | {"loopB": -0.009})
    assert deck.loop is None
    assert all(valid(s) for s in INTRO)


def test_pair_ambiguity_and_parity(mixer):
    t = np.arange(4800) / RATE
    x = np.zeros(RATE * 8)
    for i in range(16):
        offset = i * RATE // 2
        x[offset : offset + len(t)] = np.sin(2 * np.pi * t * (1600 if i % 2 else 72)) * np.exp(
            -t * 35
        )
    assert backbeat(x, 120, len(x), 0) == 0
    assert backbeat(x, 120, len(x) - RATE // 2, 0) == 1
    assert backbeat(np.tile(x[: RATE // 2], 16), 120, len(x), 0) is None
    mixer.decks[1].phase = 1
    assert mixer.advice("verify") == 1
    mixer.period = 2
    assert mixer.advice("verify") == 0
    assert abs(mixer.advice("jog")) > 0.8


def test_isaac_duet():
    with gzip.open(ROOT / "timeline.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    with wave.open(str(ROOT / "master.wav")) as f:
        assert f.getnframes() == len(rows) * N
    ep = load_take(ROOT)
    report = json.loads((ROOT / "report.json").read_text())
    assert report["source"] == "astra" and report["result"] == "Set complete"
    assert [v["move"] for v in report["completed"]] == MANUAL
    assert [
        d["action"] for d in report["decisions"] if d["action"]["control"] not in ("end", "listen")
    ] == MANUAL
    assert len({d["audio_sha256"] for d in report["decisions"]}) == 10
    assert len({d["images"][0] for d in report["decisions"]}) > 4
    result = measure(rows, ep, ((120, 128), (36, 36)))
    released = json.loads((ROOT / "trials.json").read_text())[0]
    assert {k: released[k] for k in result} == result
    assert result["reference_ms"]["p95"] < 12
    assert result["both_controls_moved"] > 10
    assert result["min_tip_distance_mm"] > 120
    assert {f.get("arm") for f in ep["frames"][1:]} == {"left", "right"}
    assert report["final"]["mix"] == 100
    assert abs(report["final"]["pitch"] + 6.25) < 0.05
    assert report["buttons"] == [[222, "playB"]]
