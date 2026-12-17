"""Audio-only decisions, live timing and contact across uneven telemetry."""

import base64
import json
import queue
import re
import threading
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from experiments.isaac.verify_direction import verify
from taku_live import console_session as session
from taku_live.console_conductor import MODEL, audition
from taku_live.console_live import app_for
from taku_live.console_performance import step
from taku_live.console_radio import RATE, SECONDS_PER_RADIAN, Deck


def test_monitor_rejects_a_brief():
    app = app_for(cmd=["unused"], client=object(), by_ear=True, limit=48)
    client = TestClient(app, base_url="http://localhost")
    page = client.get("/").text
    assert "Up to 48 paid calls" in page
    assert 'maxlength="360"></textarea>' in page
    token = re.search('nonce="(.*?)"', page)[1]
    headers = {"origin": "http://localhost", "x-booth": token}
    assert client.post("/session", json={"goal": "scratch"}, headers=headers).status_code == 422


@pytest.mark.parametrize("reactive", [False, True])
def test_by_ear_session(tmp_path, monkeypatch, reactive):
    requests = []
    actions = iter([step("playB"), step("jogA", 2), step("cross", 40), step("end")])
    if reactive:
        actions = iter([step("cross", 40), step("cross", 66), step("loopB"), step("end")])
    sent = []
    inbox = queue.Queue()

    def create(**kwargs):
        assert kwargs["store"] is False and kwargs["model"] == MODEL
        parts = kwargs["input"][0]["content"]
        assert [p["type"] for p in parts] == ["input_text", "input_audio"]
        state = json.loads(parts[0]["text"])
        if reactive:
            assert state.pop("reactive") and state.pop("stage")
            assert "edits the gesture now" in kwargs["instructions"]
        assert set(state) == {
            "playing",
            "loop",
            "echo",
            "cross",
            "filter",
            "pitch",
            "follower",
            "cue_seconds",
            "remaining_calls",
            "active",
            "proposed",
            "completed",
        }
        requests.append((state, base64.b64decode(parts[1]["audio_url"].split(",")[1])))
        call = SimpleNamespace(
            type="function_call", name="gesture", arguments=json.dumps(next(actions))
        )
        return SimpleNamespace(model=MODEL, status="completed", output=[call])

    @contextmanager
    def remote(cmd, config):
        def send(msg):
            if "revise" in msg:
                inbox.put(
                    {
                        "revised": msg["revise"],
                        "id": msg["id"],
                        "segment": msg["segment"],
                        "stage": "blend",
                    }
                )
            else:
                sent.append(msg)

        inbox.put({"ready": "unit", "scene": "Y2FtZXJh", "reactive": config["reactive"]})
        yield inbox, send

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

    def emit(packet):
        if "pcm" in packet and packet["meters"]["t"] in (5.5, 6.25):
            inbox.put({"done": {}, "passed": True})

    original = Path.replace
    failed = []

    def locked_once(self, dest):
        if not failed and self.name == "report.tmp":
            failed.append(True)
            raise PermissionError("Busy")
        return original(self, dest)

    monkeypatch.setattr(Path, "replace", locked_once)
    monkeypatch.setattr(session, "remote", remote)
    monkeypatch.setattr(session, "ThreadPoolExecutor", Immediate)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    monkeypatch.setattr("taku_live.console_radio.cue", lambda x: (120, 0, 0))
    monkeypatch.setattr(session, "monitor", lambda sources, heads, rates: (heads, [None, None]))
    session.perform(
        [],
        [np.zeros((RATE, 2)), np.ones((RATE, 2)) * 0.05],
        tmp_path,
        emit,
        threading.Event(),
        client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        continuous=True,
        by_ear=True,
        reactive=reactive,
        limit=4,
        tail=0,
    )
    assert failed
    if reactive:
        assert [x["control"] for x in sent] == ["cross", "loopB"]
        assert requests[2][0]["active"] == step("cross", 66)
        assert requests[2][0]["proposed"] is None
    else:
        assert [x["control"] for x in sent] == ["playB", "cross"]
        assert requests[2][0]["proposed"] == step("jogA", 2)
    assert requests[0][1] == audition(bytes(2 * 4 * RATE), (tmp_path / "cue-b.pcm").read_bytes())
    assert len(requests) == 4
    report = json.loads((tmp_path / "report.json").read_text())
    assert [x["at"] for x in report["decisions"]] == [2, 3.5, 5, 6.5]
    proof = verify(tmp_path)
    if reactive:
        assert proof["completed_gestures"][0] == step("cross", 66)
        assert proof["revisions"][0]["from"] == step("cross", 40)
        assert proof["revisions"][0]["stage"] == "blend"
    assert proof["audio_gaps_s"] == proof["image_inputs"] == 0
    assert proof["result"] == "Set complete"
    (tmp_path / "cue-b.pcm").write_bytes(bytes(3 * 4 * RATE))
    with pytest.raises(ValueError, match="Audio mismatch"):
        verify(tmp_path)


def test_by_ear_rejects_prompts_and_over_budget(tmp_path):
    for opts in ({"goal": "scratch"}, {"limit": 97}, {"limit": 0}):
        with pytest.raises(ValueError, match="empty goal|request limit"):
            session.perform(
                [], [], tmp_path, None, None, client=object(), continuous=True, by_ear=True, **opts
            )


def test_wheel_keeps_contact_across_packet_gaps(monkeypatch):
    monkeypatch.setattr("taku_live.console_radio.cue", lambda x: (120, RATE, 0))
    d = Deck(np.ones((2 * RATE, 2)) * 0.05, True)
    d.contact = True
    for turn in (-0.15, 0.0, 0.0, 0.0, -0.1):
        d.turn = turn
        d.render()
        assert d.vinyl is not None
    d.contact = False
    d.render()
    d.render()
    assert d.vinyl == pytest.approx(RATE * (1 - 0.25 * SECONDS_PER_RADIAN))
    d.render()
    assert d.vinyl is None
