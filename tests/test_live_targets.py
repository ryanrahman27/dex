"""Check that remote steering cannot be confused with a queued physical command."""

import json
from io import BytesIO

import pytest

from taku_live.console_performance import step
from taku_live.console_revisions import LiveInput


def test_interleaving_and_late_edits():
    active = step("cross", 40)
    change = {"id": 4, "segment": 2, "revise": step("cross", 66)}
    data = [
        active,
        {"steer": -0.13, "segment": 1},
        change,
        {"steer": 0.04, "segment": 2},
        change | {"id": 3, "revise": step("cross", 10)},
        0.21,
        step("cueA"),
        None,
    ]
    reader = LiveInput()
    reader.read(BytesIO(b"".join(json.dumps(x).encode() + b"\n" for x in data)))
    assert reader.commands.get_nowait() == active
    assert reader.change(2, active) == change
    assert reader.correction(2) == 0.04
    assert reader.commands.get_nowait() == 0.21
    assert reader.commands.get_nowait() == step("cueA")
    assert reader.commands.get_nowait() is None
    reader.revisions.put(change | {"id": 5})
    assert reader.change(3, active) is None
    assert reader.correction(3) is None


def test_target_limits_and_completed_scratch_strokes():
    reader = LiveInput()
    for i, command in enumerate([step("loopB"), step("jogB", 5), step("jogA", 1)], 1):
        reader.revisions.put({"revise": command, "segment": 1, "id": i})
    assert reader.change(1, step("jogA", 4), completed=2) is None
    reader.revisions.put({"revise": step("cross", 101), "segment": 1, "id": 4})
    with pytest.raises(ValueError):
        reader.change(1, step("cross", 45))
    reader.steering.put({"steer": float("nan"), "segment": 2})
    with pytest.raises(ValueError):
        reader.correction(2)
