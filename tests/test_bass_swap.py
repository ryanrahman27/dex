"""Two physical filter turns in a matched blend."""

from types import SimpleNamespace

import numpy as np
import pytest

from taku_live.console_conductor import MODEL, decide_by_ear, valid
from taku_live.console_headphones import Headphones, validate_ear_state
from taku_live.console_mix import assess
from taku_live.console_performance import PARTS, SLIDE, step
from taku_live.console_radio import RATE, N, SweepFilter
from taku_live.console_session import connection_delay, ready_for_swap


def test_connection_streak_recovers_but_sustained_outage_stops():
    failure = {"error": "APIConnectionError"}
    turns = [failure, {"action": step("listen")}] * 4 + [failure]
    assert connection_delay(turns) == 0.35
    assert connection_delay(turns + [failure]) == 0.75
    assert connection_delay(turns + [failure] * 2) == 1.5
    assert connection_delay(turns + [failure] * 3) is None


def test_swap_uses_last_requested_targets_without_reading_instrument():
    pilot = SimpleNamespace(matched=True, follower="B")
    past = [step("filterB", 25), step("cross", 50)]
    assert ready_for_swap(pilot, past)
    for move in [step("filterB", 0), step("cross", 100), step("bassSwap", 25)]:
        assert not ready_for_swap(pilot, past + [move])
    pilot.matched = False
    assert not ready_for_swap(pilot, past)


def test_center_detent_has_unity_gain_on_both_channels():
    rng = np.random.default_rng(1)
    source = rng.normal(size=(5, N, 2))
    fx = SweepFilter()
    result = np.stack([fx.process(block, -2.5) for block in source])
    np.testing.assert_allclose(result[1:], source[:-1], atol=1e-12)
    np.testing.assert_allclose(result[0], 0, atol=1e-12)


def test_bass_cut_preserves_midrange_and_returns_to_neutral():
    fx = SweepFilter()
    x = np.sin(2 * np.pi * np.arange(N)[:, None] * np.array([60, 800]) / RATE)
    fx.process(x, 25)
    fx.process(x, 25)  # Exclude the leading edge against the initial silent window.
    filtered = fx.process(x, 25)
    assert np.std(filtered[:, 0]) < 0.05 * np.std(x[:, 0])
    assert np.std(filtered[:, 1]) == pytest.approx(np.std(x[:, 1]), rel=0.005)
    fx.process(x, 0)
    np.testing.assert_allclose(fx.process(x, 0), x, atol=1e-12)


def test_swap_requires_explicit_mode_and_bounded_angle():
    with pytest.raises(ValueError):
        valid(step("bassSwap", 25))
    for value in (20, 30, -25, 0, True, float("nan")):
        with pytest.raises(ValueError):
            valid(step("bassSwap", value), bass_swap=True)
    assert valid(step("bassSwap", 25), bass_swap=True) == step("bassSwap", 25)


def test_acoustic_gate_holds_until_matched_and_near_beat():
    h = Headphones()
    for _ in range(20):
        h.push(np.ones(N), np.ones(N))
    h.correct((h.tick, [(120, 0.1, 1)] * 2))
    assert h.advice("swap") == 0
    h.matched = True
    assert h.advice("swap") == 0
    h.tick += 5
    h.correct((h.tick, [(120, 0.6, 1)] * 2))
    assert h.advice("swap") == 1
    h.confirmed = False
    assert h.advice("swap") == 0


def test_swap_receives_audio_only_and_offers_paired_action():
    h = Headphones()
    state = h.state(None, None, 12, [step("filterB", 24)])
    state.update(bass_swap=True, paced_blend=True, cue_seconds=0)
    validate_ear_state(state)
    with pytest.raises(ValueError):
        validate_ear_state(dict(state, filterB=24))

    def create(**kwargs):
        schema = kwargs["tools"][0]["parameters"]
        assert "bassSwap" in schema["properties"]["control"]["enum"]
        assert [p["type"] for p in kwargs["input"][0]["content"]] == ["input_text", "input_audio"]
        call = SimpleNamespace(
            type="function_call", name="gesture", arguments='{"control":"bassSwap","value":24}'
        )
        return SimpleNamespace(status="completed", model=MODEL, output=[call])

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    result, _ = decide_by_ear(client, state, bytes(4 * N), b"")
    assert result == step("bassSwap", 24)


def test_pair_audit_requires_concurrent_travel_and_centered_fader():
    def frame(a, b, task="filterA", skill="swap"):
        return {
            "segment": 0,
            "task": task,
            "skill": skill,
            "both": skill == "swap",
            "gap": 0.034,
            "score": dict.fromkeys(PARTS, 0.0)
            | {"filterA": np.deg2rad(a), "filterB": np.deg2rad(b)},
        }

    frames = [frame(i, 25 - i) for i in range(26)]
    frames.extend(frame(25, 0, name, "retract") for name in ("filterA", "filterB"))
    ep = {"frames": frames, "performance": {"moves": [step("bassSwap", 25)], "bpm": [120, 120]}}
    assert assess(ep)["passed"]
    frames[8]["score"]["cross"] = SLIDE
    assert not assess(ep)["passed"]
    frames[8]["score"]["cross"] = 0
    for f in frames[:-2]:
        f["score"]["filterB"] = 0
    assert not assess(ep)["passed"]
