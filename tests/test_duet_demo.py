"""Reference performance integrity and public audio recipe."""

import json

import numpy as np
import pytest

from dex.console_score import load_take
from experiments.isaac.duet_audio import CUE_B, RATE, SHORT_INTRO_CUE_B, extended_intro
from experiments.isaac.duet_benchmark import measure
from experiments.isaac.duet_demo import TAKE
from experiments.isaac.film_motion import pose_clock, read_rows


def test_open_trace_agrees_with_the_performance():
    episode = load_take(TAKE)
    rows = read_rows(TAKE)
    log = json.loads((TAKE / "report.json").read_text())
    summary = json.loads((TAKE / "audit.json").read_text())
    assert episode["wide_deck"] and log["source"] == "astra"
    assert not any(set(r) & {"pcm", "scene", "wrist", "cue"} for r in rows)
    assert len(log["decisions"]) == 39
    assert [t["action"] for t in log["decisions"] if "accepted" in t][:-1] == [
        x["move"] for x in log["completed"]
    ]
    assert len(pose_clock(episode["frames"], rows, 60)) == 6084
    result = measure(rows, episode)
    assert result["mechanisms"] == summary["mechanisms"]
    assert len(result["mechanisms"]) == 9
    assert result["paired_filter_ticks"] == 12
    assert result["seconds"] == 101.4


def test_intro_repeats_only_the_requested_windows():
    x = np.arange(13 * RATE * 2, dtype=np.float32).reshape(-1, 2)
    y = extended_intro(x)
    p = round(0.354 * RATE)
    assert len(y) == len(x) + 32 * RATE
    np.testing.assert_array_equal(y[:p], x[:p])
    for i in range(8):
        src = p + 8 * (i % 2) * RATE
        dest = p + 4 * i * RATE
        np.testing.assert_array_equal(y[dest : dest + 3 * RATE], x[src : src + 3 * RATE])
    np.testing.assert_array_equal(y[p + 32 * RATE :], x[p:])
    start, short = (round(c * RATE) for c in (CUE_B, SHORT_INTRO_CUE_B))
    np.testing.assert_array_equal(y[start : start + 2 * RATE], y[short : short + 2 * RATE])
    np.testing.assert_array_equal(y[short:], x[round(0.388 * RATE) :])
    with pytest.raises(ValueError, match="12.354"):
        extended_intro(x[:RATE])
