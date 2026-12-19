"""Desktop direction, independent of hosted model calls and GPU availability."""

import itertools
import json
import queue
import re
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dex import console_live
from dex import console_session as session
from dex.console_desk import BUTTONS, Desk, Selection, choices, headphone_meters, screening
from dex.console_performance import SLIDE, step
from dex.console_radio import RATE
from experiments.isaac import rgb_domain


def test_clear_the_pad_approach_after_releasing_the_fader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments" / "isaac"))
    from deck_control import Duet, SurveyDuet

    actions = []
    duet = SurveyDuet.__new__(SurveyDuet)
    duet.live = SimpleNamespace(bass_swap=True, follower="B")
    duet.rig = SimpleNamespace()
    hand = SimpleNamespace(
        axes=np.eye(3),
        goal_point=np.array([0.16, SLIDE, 0.72]),
        offsets={"cross": SLIDE},
        arm=object(),
        reach=lambda retreat: actions.append(("withdraw", retreat)),
    )
    duet.hands = {"right": hand}
    monkeypatch.setattr(Duet, "play", lambda self, item: actions.append(("release", item["value"])))
    duet.play(step("cross", 100))
    assert actions == [("release", 100), ("withdraw", True)]
    np.testing.assert_allclose(hand.goal_point, [0.16, 0, 0.72])
    assert hand.offsets["cross"] == SLIDE
    hand.offsets["cross"] = 0
    duet.play(step("cross", 50))
    assert actions[-1] == ("release", 50)


def test_fast_camera_discards_stale_image_on_switch(monkeypatch):
    monkeypatch.setitem(sys.modules, "rgb_domain", rgb_domain)
    from experiments.isaac.rgb_rig import Rig

    class DelayedCamera:
        def __init__(self):
            self.lens = None
            self.calls = []

        def read(self, lens, frames):
            self.calls.append((lens, frames))
            prior, self.lens = self.lens, lens
            return prior, None

    rig = Rig.__new__(Rig)
    rig.camera = DelayedCamera()
    rig.survey, rig.previous_view, rig.fast = "overhead", None, True
    rig.index, rig.count = "0042-hand.jpg", 42
    assert rig.capture("hand", "wrist") == "wrist"
    assert rig.overview() == "overhead"
    assert rig.overview() == "overhead"
    assert rig.capture("hand", "wrist") == "wrist"
    assert [frames for _, frames in rig.camera.calls] == [2, 3, 2, 3, 3, 2, 3]
    assert rig.index == "0042-hand.jpg" and rig.count == 42


def test_every_desktop_gesture_has_a_valid_bounded_target():
    for button, (_, expected) in BUTTONS.items():
        desk = Desk()
        _, offer = desk.poll({button})
        action = Selection(ticket=offer["ticket"], button=button)
        with ThreadPoolExecutor(4) as workers:
            assert sum(workers.map(desk.submit, [action] * 4)) == 1
        assert desk.poll({button}) == (expected, None)
        assert not desk.submit(action)
        assert desk.poll({button})[1]["ticket"] != action.ticket


def test_stale_and_unavailable_gestures():
    desk = Desk()
    _, offer = desk.poll({"loop", "play"})
    assert not desk.submit(Selection(ticket=offer["ticket"], button="swap"))
    selection = Selection(ticket=offer["ticket"], button="play")
    assert desk.submit(selection)
    dispatched, fresh_offer = desk.poll({"loop"})
    assert dispatched is None and fresh_offer["expired"] == "Play B"
    assert not desk.submit(selection)
    desk.close()
    assert not desk.submit(selection)


def test_desktop_phase_uses_recent_audio_and_wraps_at_the_beat():
    pilot = SimpleNamespace(fresh=True, readings=[(120, 0.99, 1), (120.012, 0.01, 1)])
    assert headphone_meters(pilot) == {"bpm": [120.0, 120.01], "phase_ms": 10.0}
    pilot.fresh = False
    assert headphone_meters(pilot) == {"bpm": None, "phase_ms": None}


def test_unlocked_actions_follow_headphones_and_confirmed_history():
    pilot = SimpleNamespace(fresh=False, matched=False, follower="B")
    allowed = choices(pilot, [], False)
    assert not {"match", "swap", "center"} & allowed
    pilot.fresh = pilot.matched = True
    past = [step("filterB", 26), step("loopB"), step("playB"), step("matchB")]
    assert "swap" not in choices(pilot, past, session.ready_for_swap(pilot, past))
    past.append(step("cross", 50))
    assert "swap" in choices(pilot, past, session.ready_for_swap(pilot, past))
    past.append(step("bassSwap", 26))
    assert "swap" not in choices(pilot, past, session.ready_for_swap(pilot, past))
    assert choices(pilot, past * 3, False) == {"finish"}


def test_player_is_read_only_and_supports_video_seeking():
    client = TestClient(screening(), base_url="http://localhost")
    html = client.get("/").text
    assert "Skydive directed" in html and "Bass swap" in html
    chapters = re.findall(r'data-start="([\d.]+)" data-end="([\d.]+)"', html)
    assert chapters[0][0] == "0" and chapters[-1][1] == "127.05"
    assert all(a[1] == b[0] for a, b in itertools.pairwise(chapters))
    r = client.get("/film", headers={"Range": "bytes=0-15"})
    assert r.status_code == 206 and len(r.content) == 16
    assert client.get("/cover").headers["content-type"] == "image/jpeg"
    assert client.post("/gesture").status_code == 403
    assert client.get("/", headers={"host": "external.test"}).status_code == 403


def test_desktop_session_http_boundaries(monkeypatch):
    issued = threading.Event()
    stop = threading.Event()
    offered = {}

    def run(*args, **kwargs):
        try:
            assert kwargs["client"] is kwargs["manual"] is None
            assert kwargs["reactive"] and kwargs["sensory"] and kwargs["bass_swap"]
            desk = kwargs["desk"]
            offered.update(desk.poll({"play"})[1])
            issued.set()
            assert stop.wait(4)
            args[3]({"finished": True, "stage": "Test complete"})
        finally:
            issued.set()

    monkeypatch.setattr(console_live, "perform", run)
    app = console_live.app_for(cmd=["fake"], skydive=True)
    with TestClient(app, base_url="http://localhost") as client:
        html = client.get("/").text
        token = re.search('nonce="(.*?)"', html)[1]
        headers = {"origin": "http://localhost", "x-booth": token}
        assert 'mode="skydive"' in html
        assert all(f'data-skill="{b}"' in html for b in BUTTONS)
        assert (
            client.post("/session", json={"goal": "do something"}, headers=headers).status_code
            == 422
        )
        with ThreadPoolExecutor(1) as worker:
            future = worker.submit(client.post, "/session", json={}, headers=headers)
            try:
                assert issued.wait(3)
                obj = {"button": "play", "ticket": offered["ticket"]}
                assert client.post("/session", headers=headers, json={}).status_code == 409
                assert client.post("/gesture", json=obj).status_code == 403
                assert (
                    client.post("/gesture", headers=headers, json={**obj, "value": 99}).status_code
                    == 422
                )
                assert (
                    client.post(
                        "/gesture", headers=headers, json={**obj, "button": "swap"}
                    ).status_code
                    == 409
                )
                assert client.post("/gesture", headers=headers, json=obj).status_code == 200
                assert client.post("/gesture", headers=headers, json=obj).status_code == 409
            finally:
                stop.set()
            assert "Test complete" in future.result().text
        assert client.post("/gesture", headers=headers, json=obj).status_code == 409
    with pytest.raises(ValueError):
        console_live.app_for(cmd=["fake"], client=object(), skydive=True)


def test_session_waits_for_a_click_then_releases_before_the_next(tmp_path, monkeypatch):
    inbox = queue.Queue()
    desk = Desk()
    sent = []
    presses = []

    @contextmanager
    def remote(cmd, config):
        def send(msg):
            sent.append(msg)

        inbox.put(dict(ready="fake", scene="camera", **config, paced_blend=True))
        yield inbox, send

    class Instant:
        def __init__(self, **kw):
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
        if "pcm" not in packet:
            return
        t = packet["meters"]["t"]
        offer = packet["desk"]
        assert t < 7
        if t < 3:
            assert not sent
        if packet["active"]:
            assert not offer
            if t >= 3.4 and not inbox.qsize():
                inbox.put({"done": {"released": True}})
        if offer and t >= 3:
            key = ["cut", "finish"][len(presses)]
            presses.append(key)
            assert desk.submit(Selection(ticket=offer["ticket"], button=key))

    monkeypatch.setattr(session, "remote", remote)
    monkeypatch.setattr(session, "ThreadPoolExecutor", Instant)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    monkeypatch.setattr("dex.console_radio.cue", lambda s: (120, 0, 0))
    monkeypatch.setattr("dex.console_phrase.CueMap.hear", lambda s: None)
    monkeypatch.setattr("dex.console_headphones.audition", lambda tick, *args: (tick, None))
    session.perform(
        [],
        [np.ones((RATE, 2)) * 0.02] * 2,
        tmp_path,
        emit,
        threading.Event(),
        desk=desk,
        sensory=True,
        reactive=True,
        phrase_aware=True,
        bass_swap=True,
        tail=0,
    )
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["result"] == "Set complete"
    assert report["source"] == "dashboard" and report["operator"] == "unverified"
    assert presses == ["cut", "finish"]
    assert [m["control"] for m in sent] == ["filterB"]
    assert report["completed"][0]["move"] == step("filterB", 26)
    trace = (tmp_path / "timeline.jsonl").read_text()
    assert "ticket" not in trace
    rows = [json.loads(line) for line in trace.splitlines()]
    assert any("cut" in row["available"] for row in rows)
    assert all(not row["available"] for row in rows if row["active"])
    assert all(row["monitor"]["phase_ms"] is None for row in rows)
    assert len(report["decisions"]) == 2
