"""One headless booth job. Only validated plans enter the simulator."""

import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from taku_live.console_plan import validate_receipt

SCENE = ["--rgb", "--booth", "--recover-obstruction", "--seed", "226", "--style", "loft"]


def send(**data):
    print(json.dumps(data), flush=True)


def job(receipt):
    validate_receipt(receipt, receipt["plan"])
    out = Path("runs/dj") / uuid4().hex
    out.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(receipt["plan"]))
    (out / "planner.json").write_text(json.dumps(receipt))
    film = out / "film"

    def run(script, *args):
        with (out / (script + ".log")).open("wb") as log:
            return subprocess.run(
                [sys.executable, "experiments/isaac/" + script + ".py", *args],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1200,
                check=False,
            ).returncode

    send(phase="Running the arm in Isaac Sim", job=out.name)
    ret = run(
        "run", *SCENE, "--plan", out / "plan.json", "--receipt", out / "planner.json", "--out", out
    )
    if (out / "score.json").exists():
        score = json.loads((out / "score.json").read_text())
        send(score=score)
        if not score["passed"]:
            return
    if ret or not (out / "score.json").exists():
        raise RuntimeError("Simulation error")
    send(phase="Rendering the measured run")
    if run("film", "--input", out, "--out", film, "--width", "960", "--settle", "2"):
        raise RuntimeError("Render error")
    send(phase="Mixing audio")
    if run("edit", "--input", out, "--frames", film, "--out", out / "mix.mp4"):
        raise RuntimeError("Editing error")
    with (out / "mix.mp4").open("rb") as f:
        while chunk := f.read(96 * 1024):
            send(video=base64.b64encode(chunk).decode("ascii"))
    send(complete=True)


if __name__ == "__main__":
    os.environ.pop("OPENAI_API_KEY", None)
    job(json.loads(sys.stdin.buffer.readline(16384)))
