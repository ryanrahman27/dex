"""Headless DJ worker. Only the plan travels to the GPU, audio stays local."""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from booth_worker import send

from taku_live.console_performance import receipt_ok
from taku_live.console_score import load_take


def perform(doc):
    receipt_ok(doc)
    out = Path("runs/dj") / uuid4().hex
    out.mkdir(parents=True)
    plan = out / "plan.json"
    plan.write_text(json.dumps(doc))

    def run(module, *args):
        with (out / (module + ".log")).open("wb") as log:
            return subprocess.run(
                [sys.executable, "experiments/isaac/" + module + ".py", *args],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
                check=False,
            ).returncode

    send(phase="Playing the set in Isaac Sim", job=out.name)
    result = run("performance", "--out", out, "--score", plan)
    if not (out / "score.json").exists():
        raise RuntimeError("Missing result")
    score = json.loads((out / "score.json").read_text())
    send(score=score)
    if not score["passed"]:
        return
    if result:
        raise RuntimeError("Simulation failed")
    send(phase="Rendering the recorded motion")
    if run(
        "performance_film",
        "--input",
        out,
        "--out",
        out / "film",
        "--width",
        "960",
        "--samples",
        "0",
    ):
        raise RuntimeError("Camera export failed")
    send(phase="Encoding the take")
    video = out / "silent.mp4"
    if run(
        "performance_edit", "--input", out, "--frames", out / "film", "--out", video, "--silent"
    ):
        raise RuntimeError("Video encoder failed")
    frames = load_take(out)["frames"]
    for i in range(0, len(frames), 75):
        send(sensors=[f["score"] for f in frames[i : i + 75]])
    with video.open("rb") as f:
        while chunk := f.read(96 * 1024):
            send(video=base64.b64encode(chunk).decode("ascii"))
    send(complete=True)


if __name__ == "__main__":
    os.environ.pop("OPENAI_API_KEY", None)
    perform(json.loads(sys.stdin.buffer.readline(16384)))
