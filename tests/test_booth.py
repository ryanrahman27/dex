"""Regrade the actual takes and exercise both deployment boundaries without a GPU."""

import json
import re
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taku_live import console_booth as booth
from taku_live.console_score import grade, load_take

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "benchmarks/booth"
sys.path.insert(0, str(ROOT / "experiments/isaac"))
import code_policy as code
import compare
import music
from taku import Taku


def read(name):
    return json.loads((FILES / name).read_text())


@pytest.mark.parametrize("name", ["live", "direct", "servo", "policies"])
def test_recordings(name):
    ep = load_take(FILES / name)
    assert grade(ep) == read(name + "/score.json")
    if name in ("policies", "live"):
        assert ep["planner"] == read("planner.json")
        assert grade(ep)["passed"]
        with ZipFile(FILES / name / "observations.zip") as views:
            assert views.testzip() is None
            assert all("rgb/" + f["rgb"] in views.namelist() for f in ep["frames"])
    else:
        assert ep["direct"] == read("direct.json")
        assert not grade(ep)["passed"]


def test_matched_clock():
    a, b = [load_take(FILES / n) for n in ("policies", "servo")]
    report = compare.compare(a, b, FILES)
    assert report == read("comparison.json")
    assert report["servo"]["checks"] == {"patch": True, "level": True, "key": True, "dial": False}
    for name, ep in zip(("policies", "servo"), (a, b)):
        info = report[name]
        assert compare.schedule(
            ep, info, [0, info["response_seconds"], info["combined_seconds"]]
        ) == [0, 0, len(ep["frames"]) - 1]
    b["seed"] += 1
    with pytest.raises(ValueError):
        compare.compare(a, b, FILES)
    b["frames"][10]["elapsed"] = -1
    with pytest.raises(ValueError):
        compare.timings(b, 3.0)


def test_servo_limits_and_program():
    ep = load_take(FILES / "servo")
    program = code.parse(ep["direct"]["program"], ep["tasks"])
    assert sum(line[3] for line in program if len(line) == 4) == len(ep["frames"]) - 1
    arm = Taku()
    q = np.array(ep["frames"][0]["q"])
    target = np.array([0.197, -0.312, 0.782])
    for _ in range(42):
        dq = code.delta_q(arm, q, target, np.deg2rad(-92.5))
        assert np.max(np.abs(dq)) <= 0.140001
        q += dq
        assert np.all(q >= arm.limits[:7, 0] - 1e-6) and np.all(q <= arm.limits[:7, 1] + 1e-6)
    assert np.linalg.norm(arm.pose(q)[0] - target) < 0.002


@pytest.mark.parametrize(
    "program",
    [
        "import os",
        "x=800",
        "z.real=1",
        "while True:pass",
        "print(1)",
        "move('dial','press',1,1,1,1,1,91)",
        "move('dial','press',1,1,1,1,1,1.5)",
        "move('dial','press',1,1,1,1,1,1/0)",
        "move('dial','press',1,1,1,1,1,1)\n" * 66,
        "move('dial','press',1,1,1,1,1,90)\n" * 9,
        "move('dial','press',1,1,1,1,1,__import__('os'))",
        "move('dial','press',1,1,1,1,1,1e999)",
        "move('key','press',1,1,1,1,1,1)",
    ],
)
def test_program_boundary(program):
    with pytest.raises(ValueError):
        code.parse(program, ["dial"])


def test_mix(tmp_path):
    frames = load_take(FILES / "live")["frames"]
    route, blend, hz, live = music.automation(frames)
    assert route[0] == blend[0] == live[0] == 0
    assert route[-1] == live[-1] == 1
    assert hz[-1] > hz[0] * 5
    assert blend[-1] == pytest.approx(0.70057, abs=0.001)
    assert list(live) == sorted(live)
    path = tmp_path / "a.wav"
    music.mix(path, frames[::15], 30)
    with wave.open(str(path), "rb") as stream:
        assert (stream.getnchannels(), stream.getframerate()) == (2, 48000)
        assert stream.getnframes() == len(frames[::15]) * 1600
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        assert 2000 < np.max(abs(samples)) < 31000
    music.mix(tmp_path / "b.wav", frames[::15], 30, [path, path])
    assert path.read_bytes() != (tmp_path / "b.wav").read_bytes()


def test_dashboard_protects_paid_requests():
    client = TestClient(booth.app_for(), base_url="http://localhost")
    assert client.get("/state").json()["live"] is False
    assert client.get("/", headers={"host": "outside.test"}).status_code == 403
    body = client.get("/").text
    assert "BOOTH_TOKEN" not in body
    nonce = re.search('nonce="(.*?)"', body)[1]
    headers = {"origin": "http://localhost", "x-booth": nonce}
    assert client.post("/take", json={"goal": "Press record"}, headers=headers).status_code == 403
    client = TestClient(booth.app_for(["worker"]), base_url="http://localhost")
    assert client.post("/take", json={"goal": "Press record"}).status_code == 403
    assert client.get("/media/other").status_code == 404
    assert client.get("/state").json()["live"] is True


def test_dashboard_job(monkeypatch, tmp_path):
    import time

    receipt = read("planner.json")

    def submit(*args, **kwargs):
        assert kwargs["booth"] and args[3] == (FILES / "plan.jpg").read_bytes()
        kwargs["receipt"].update(receipt)
        return receipt["plan"]

    def execute(cmd, doc, video, update):
        assert doc == receipt
        video.write_bytes(b"result")
        update(score=read("live/score.json"))
        return True

    monkeypatch.setattr(booth, "ROOT", tmp_path)
    monkeypatch.setattr(booth, "generate", submit)
    monkeypatch.setattr(booth, "execute", execute)
    client = TestClient(booth.app_for(["worker"]), base_url="http://localhost")
    nonce = re.search('nonce="(.*?)"', client.get("/").text)[1]
    headers = {"origin": "http://localhost", "x-booth": nonce}
    assert (
        client.post("/take", json={"goal": receipt["instruction"]}, headers=headers).status_code
        == 202
    )
    for _ in range(100):
        state = client.get("/state").json()
        if not state["busy"]:
            break
        time.sleep(0.01)
    assert state["score"]["passed"]
    assert client.get("/media/" + state["video"]).content == b"result"


@pytest.mark.parametrize("vm", ["-oProxyCommand=x", "lab;cmd", "x@host other", "host\ncode"])
def test_no_ssh_option_injection(vm):
    with pytest.raises(ValueError):
        booth.command(SimpleNamespace(vm=vm, isaac_python=None))
