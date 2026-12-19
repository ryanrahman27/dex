"""The controller sees only sensor observations and its own requests."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from dex.console_headphones import WINDOW, Headphones, audition, validate_ear_state
from dex.console_performance import step
from dex.console_phrase import BlendPace, CueMap, intro_end, sweep_seconds
from dex.console_radio import HZ, N
from dex.console_scene import Layout
from experiments.isaac.deck_summary import summarize


def deck_domain():
    path = Path(__file__).parents[1] / "experiments" / "isaac" / "deck_domain.py"
    spec = importlib.util.spec_from_file_location("domain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_random_board_is_reproducible_and_does_not_lock_the_spindles():
    domain = deck_domain()
    orders = set()
    for seed in range(250):
        board = domain.arrange(Layout(seed, "loft"), seed)
        repeat = domain.arrange(Layout(seed, "loft"), seed)
        assert np.array_equal(board.origin, repeat.origin)
        for side in "AB":
            center = board.centers["jog" + side]
            for key in ("play", "cue", "loop", "sync", "echo"):
                assert np.linalg.norm(board.centers[key + side] - center) > 0.069 + 0.009 + 0.001
            keys = ("play" + side, "cue" + side, "loop" + side)
            orders.add(tuple(np.argsort([abs(board.centers[k][1]) for k in keys])))
    assert len(orders) == 6


def pulse(bpm):
    t = np.arange(N * WINDOW) / 48000
    beat = t % (60 / bpm)
    return np.sin(2 * np.pi * 130 * beat) * np.exp(-beat * 38)


def test_only_rendered_audio_drives_match():
    pilot = Headphones()
    a, b = pulse(120), pulse(128)
    for x, y in zip(a.reshape(-1, N), b.reshape(-1, N)):
        pilot.push(x, y)
    pilot.correct(audition(*pilot.snapshot()))
    assert pilot.fresh
    action = pilot.motion(step("matchB"))
    assert action["control"] == "pitchB"
    assert action["value"] == pytest.approx(-6.25, abs=0.2)
    state = pilot.state(None, None, 5, [])
    assert set(state) == {
        "active",
        "proposed",
        "remaining_calls",
        "completed",
        "playing",
        "follower",
        "audio_only",
    }
    assert state["playing"] == [True, True]
    assert all(k not in vars(pilot) for k in ["decks", "sources", "heads", "score"])
    for _ in range(HZ):
        pilot.push(np.zeros(N), np.zeros(N))
    assert not pilot.fresh and pilot.advice("verify") is None
    with pytest.raises(ValueError):
        pilot.motion(step("matchA"))


@pytest.mark.parametrize("side,sign", [("A", 1), ("B", -1)])
def test_avoid_double_nudging_until_new_sound(side, sign):
    pilot = Headphones()
    for _ in range(WINDOW):
        pilot.push(np.ones(N), np.ones(N))
    pilot.follower = side
    pilot.correct((pilot.tick, [(120, 0, 0.5), (120, 0.21, 0.5)]))
    assert pilot.advice("jog") * sign > 0.1
    assert pilot.advice("jog") == 0
    assert pilot.advice("verify") == 0
    pilot.tick += 2 * HZ
    pilot.correct((pilot.tick, [(120, 0.2, 0.5), (120, 0.45, 0.5)]))
    assert pilot.advice("verify") == 0
    pilot.tick += 1
    pilot.correct((pilot.tick, [(120, 0.2, 0.5), (120, 0.2, 0.5)]))
    assert pilot.advice("verify") == 1
    assert pilot.advice("jog") == 0


def test_invalid_observation_is_never_a_zero_adjustment():
    pilot = Headphones()
    with pytest.raises(ValueError):
        pilot.push(np.full(N, np.nan), np.zeros(N))
    assert pilot.tick == 0 and pilot.advice("jog") is None


def test_verify_requires_audible_tempo_match_even_when_phase_agrees():
    pilot = Headphones()
    for _ in range(WINDOW):
        pilot.push(np.ones(N), np.ones(N))
    pilot.correct((pilot.tick, [(120, 0, 0.5), (128, 0, 0.5)]))
    assert pilot.advice("verify") == 0


def test_director_refuses_instrument_readings():
    state = Headphones().state(step("playB"), None, 10, [step("playA")])
    state.update(cue_seconds=0.0, reactive=True, stage="press")
    validate_ear_state(state)
    with pytest.raises(ValueError):
        validate_ear_state(dict(state, meters={"pitch": 0.1}))
    state["completed"][0]["measured"] = 9.0
    with pytest.raises(ValueError):
        validate_ear_state(state)


def test_early_stop_cannot_improve_sweep_score(tmp_path):
    (tmp_path / "48").mkdir()
    check = {"control": "playB", "value": 0, "passed": True}
    row = {"seed": 48, "ablation": "rgb", "checks": [check], "passed": False}
    (tmp_path / "48/trial.json").write_text(json.dumps(row))
    result = summarize(tmp_path, 48, 1)
    assert result["steps"] == 6 and result["passed_steps"] == 1
    assert result["failed_seeds"] == [48] and result["unscored_steps"] == 5
    with pytest.raises(FileNotFoundError):
        summarize(tmp_path, 48, 2)


def test_cue_registration_and_arrangement_change_are_audio_based():
    rng = np.random.default_rng(516)
    bar = rng.standard_normal(48000 * 2).astype(np.float32) * 0.05
    ar = np.tile(bar, 8)
    assert intro_end(ar, 120) is None
    ar[48000 * 12 :] *= 0.05
    assert intro_end(ar, 120) == pytest.approx(12, abs=0.3)
    cue = CueMap(120.0, 0.0, ar.reshape(-1, 8).mean(1), 12.0)
    blocks = ar[:48000].reshape(-1, N)
    assert cue.locate(blocks, 1.18) == pytest.approx(1.0, abs=0.001)
    assert cue.locate(blocks * 0, 1.18) is None
    assert cue.locate(rng.standard_normal(blocks.shape), 1.18) is None
    assert CueMap.hear(np.zeros(48000 * 13)) is None


def test_opening_loop_can_match_across_the_wrap_and_resume():
    rng = np.random.default_rng(128)
    music = rng.normal(0, 0.12, 48000 * 16).astype("f")
    cue = CueMap(120.0, 0.0, music.reshape(-1, 8).mean(1), 15.0)
    pilot = Headphones(cue)
    pilot.finish(step("loopB"))
    assert pilot.state(None, None, 10, [])["intro_loop_requested"]
    # Last 500 ms of the stream crosses a bar boundary in the loop.
    for i in range(84):
        j = i % 40
        pilot.push(np.ones(N), music[j * N : (j + 1) * N])
    _, channels, ref, elapsed, loop = pilot.snapshot()
    pos = ref.locate(channels[1], elapsed, loop)
    assert pos == pytest.approx(0.2)
    assert ref.locate(channels[1], elapsed, False) is None
    evidence = (pilot.tick, [(120, 0.4, 0.5), (120, 0.4, 0.5)], pos)
    pilot.correct(evidence)
    pilot.motion(step("matchB"))
    assert pilot.wheel_only
    pilot.finish(step("loopB"))
    pilot.correct(evidence)
    assert pilot.registered is None
    assert not pilot.cue_loop and pilot.snapshot()[3] == pytest.approx(0.2)


def test_cue_match_requires_acoustic_lock_and_compatible_tempos():
    for registered, tempo, expected in [
        (True, 120.03, True),
        (False, 120.03, False),
        (True, 128, False),
    ]:
        pilot = Headphones(CueMap(tempo, 0.0, np.empty(0), 26.0))
        for _ in range(WINDOW):
            pilot.push(np.ones(N), np.ones(N))
        result = (pilot.tick, [(120, 0, 0.5), (tempo, 0, 0.5)])
        pilot.correct((*result, 7.0) if registered else result)
        command = pilot.motion(step("matchB"))
        assert pilot.wheel_only is expected
        if expected:
            assert command == step("pitchB", 0)
            assert pilot.intro_remaining() == pytest.approx(19.0)
            assert pilot.advice("verify") == 0
            pilot.tick += 16
            assert pilot.advice("verify") == 1
        elif tempo == 128:
            assert command["value"] == pytest.approx(-6.25, abs=0.2)


def test_blend_rechecks_live_intro_budget_at_grasp():
    pilot = Headphones(CueMap(120.0, 0, np.empty(0), 28.0))
    for _ in range(WINDOW):
        pilot.push(np.ones(N), np.ones(N))
    pair = [(120, 0, 1)] * 2
    pilot.correct((pilot.tick, pair, 7.0))
    assert pilot.blend_duration() is None
    pilot.motion(step("matchB"))
    pilot.finish(step("matchB"))
    assert pilot.blend_duration() == 12
    pilot.tick += 9 * HZ
    assert pilot.blend_duration() is None  # stale observation
    pilot.correct((pilot.tick, pair, 16.0))
    assert pilot.blend_duration() == 6
    pilot.follower = "A"
    assert pilot.blend_duration() is None
    assert sweep_seconds(120, 7.0) is None
    assert sweep_seconds(128, 30) == 11.25


def test_short_intro_only_slows_blend_while_audio_confirms_the_loop():
    pilot = Headphones(CueMap(120.0, 0, np.empty(0), None))
    pilot.finish(step("loopB"))
    pair = [(120, 0, 1)] * 2
    for _ in range(HZ):
        pilot.push(np.ones(N), np.ones(N))
    pilot.correct((pilot.tick, pair, 1.0))
    pilot.motion(step("matchB"))
    pilot.finish(step("matchB"))
    assert pilot.blend_duration() is None
    for _ in range(2 * HZ):
        pilot.push(np.ones(N), np.ones(N))
    pilot.correct((pilot.tick, pair))
    assert pilot.blend_duration() is None
    pilot.push(np.ones(N), np.ones(N))
    pilot.correct((pilot.tick, pair, 1.05))
    assert pilot.blend_duration() == 12
    pilot.motion(step("loopB"))
    assert pilot.blend_duration() is None
    pilot.finish(step("loopB"))
    assert pilot.blend_duration() is None


def test_loop_exit_keeps_a_conservative_budget_without_granting_phase_lock():
    pilot = Headphones(CueMap(120.0, 0, np.empty(0), 28.0))
    pilot.finish(step("loopB"))
    for _ in range(WINDOW):
        pilot.push(np.ones(N), np.ones(N))
    pair = [(120, 0, 1)] * 2
    pilot.correct((pilot.tick, pair, 1.0))
    pilot.motion(step("matchB"))
    pilot.finish(step("matchB"))
    pilot.motion(step("loopB"))
    # The audio no longer wraps, but the hand is still withdrawing.
    pilot.tick += 4 * HZ
    pilot.correct((pilot.tick, pair))
    pilot.finish(step("loopB"))
    pilot.tick += 6 * HZ
    pilot.correct((pilot.tick, pair))
    assert pilot.registered is None
    assert pilot.intro_remaining() == 16
    assert pilot.blend_duration() == 10
    # A repeated bar with the wrong origin must not extend the deadline.
    pilot.tick += HZ
    pilot.correct((pilot.tick, pair, 7.0))
    assert pilot.intro_remaining() == 15
    pilot.tick += HZ
    pilot.correct((pilot.tick, pair, 17.0))
    assert pilot.intro_remaining() == 11
    pilot.finish(step("cueB"))
    assert pilot.intro_remaining() == 28 and pilot.exit_bound is None


@pytest.mark.parametrize("seconds", [None, float("nan"), True, 0, 18])
def test_refuse_invalid_sweep(seconds):
    with pytest.raises(ValueError):
        BlendPace(seconds)


def test_pace_trims_speed_without_setting_a_target_or_restarting_on_reversal():
    pace = BlendPace(12)
    normal = pace.limit(0, 0)
    assert normal == pytest.approx(0.0011)
    assert pace.limit(0.0055, 1) == pytest.approx(normal)
    assert pace.limit(0, 2) == pytest.approx(normal)
    assert normal < pace.limit(0, 4) <= 0.005
    assert 0 < pace.limit(0.02, 4.1) < normal
