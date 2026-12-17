"""Verify the live model can revise a proposal while an arm is moving."""

import base64
import hashlib
import json
import queue
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.isaac.verify_direction import verify
from taku_live import console_session as session
from taku_live.console_conductor import MODEL, sound
from taku_live.console_performance import PARTS, SLIDE, step
from taku_live.console_radio import HZ, RATE


def test_sampled_views_keep_sequence_and_latest_wrist():
    history = [(i * HZ, "scene", str(i)) for i in range(9)]
    history += [(0, "wrist", "old"), (5 * HZ, "wrist", "new")]
    frames = session.recent_views(history, 2 * HZ)
    assert frames == [
        ("scene at 2.00s", "2"),
        ("scene at 4.00s", "4"),
        ("scene at 6.00s", "6"),
        ("scene at 8.00s", "8"),
        ("wrist at 5.00s", "new"),
    ]
    assert session.recent_views(history, 12 * HZ)[0] == ("scene at 8.00s", "8")


def test_continuous_no_manual_fallback(tmp_path):
    with pytest.raises(ValueError, match="live model"):
        session.perform([], [], tmp_path, None, None, continuous=True)
    with pytest.raises(ValueError, match="manual"):
        session.perform(
            [],
            [],
            tmp_path,
            None,
            None,
            continuous=True,
            client=object(),
            goal="live",
            manual=[step("playB")],
        )


def test_only_latest_decision_dispatches(monkeypatch, tmp_path):
    inbox = queue.Queue()
    sent = []
    requests = []
    gestures = iter([step("playB"), step("filterA", 40), step("filterB", -10), step("end")])

    @contextmanager
    def remote(cmd, config):
        inbox.put({"ready": "test", "scene": "c3RhcnQ="})
        yield inbox, sent.append

    class Immediate:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            f = Future()
            f.set_result(fn(*args))
            return f

    def decide(client, goal, context, pcm, pictures):
        requests.append((context, len(pcm) / (4 * RATE), pictures))
        return next(gestures), {
            "model": MODEL,
            "seconds": len(pcm) / (4 * RATE),
            "audio_sha256": hashlib.sha256(sound(pcm)).hexdigest(),
            "images": [hashlib.sha256(base64.b64decode(pic)).hexdigest() for _, pic in pictures],
        }

    def emit(packet):
        if "pcm" not in packet:
            return
        tick = round(packet["meters"]["t"] * HZ)
        if tick % HZ == 0:
            inbox.put(
                {
                    "score": dict.fromkeys(PARTS, 0.0) | {"cross": -SLIDE},
                    "scene": base64.b64encode(str(tick).encode()).decode(),
                    "arm": "left",
                    "both": False,
                    "nudge": False,
                    "skill": "reach",
                }
            )
        if tick in (18 * HZ, 20 * HZ):
            inbox.put({"done": {}, "passed": True})

    monkeypatch.setattr(session, "remote", remote)
    monkeypatch.setattr(session, "ThreadPoolExecutor", Immediate)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    monkeypatch.setattr(session, "decide", decide)
    monkeypatch.setattr("taku_live.console_radio.cue", lambda x: (120, 0, 0))
    monkeypatch.setattr(session, "monitor", lambda sources, heads, rates: (heads, [None, None]))
    session.perform(
        [],
        [np.zeros((RATE, 2))] * 2,
        tmp_path,
        emit,
        threading.Event(),
        client=object(),
        goal="let the audio guide you",
        continuous=True,
        limit=4,
        tail=0,
    )
    assert [x["control"] for x in sent] == ["playB", "filterB"]
    assert requests[2][0]["proposed"] == step("filterA", 40)
    assert [seconds for _, seconds, _ in requests] == [2, 8, 8, 8]
    assert requests[2][2][-1][0] == "scene at 16.00s"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["result"] == "Set complete"
    assert "accepted" not in report["decisions"][1]
    assert report["decisions"][2]["accepted"] == 18
    assert report["continuous"]
    audit = verify(tmp_path)
    assert audit["audio_gaps_s"] == 0
    assert audit["reviewed_until_s"] == 23
    report["decisions"][1]["images"][0] = "mismatch"
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="scene mismatch"):
        verify(tmp_path)
