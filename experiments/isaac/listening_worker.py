"""One continuous Isaac process. Framed observations out and bounded gestures in over SSH."""

import base64
import json
import os
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from performance import execute, launch, settings

from taku_live.console_mix import assess
from taku_live.console_performance import local, validate
from taku_live.console_revisions import ADJUSTABLE, LiveInput


def image(rgb):
    from PIL import Image

    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode()


class Stream:
    def __init__(self, output, job, reactive=False):
        self.output = output
        self.reactive = reactive
        self.job = job
        self.started = False
        self.last = 0
        self.clock = 0
        self.wrist = None

    def send(self, **state):
        self.output.write(json.dumps(state, separators=(",", ":")) + "\n")
        self.output.flush()

    def ready(self, survey):
        self.inputs = LiveInput()
        reader = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
        threading.Thread(target=self.inputs.read, args=(reader,), daemon=True).start()
        self.send(ready=self.job, scene=image(survey), reactive=self.reactive)

    def moves(self):
        for self.segment in range(20):
            item = self.inputs.commands.get()
            if item is None:
                break
            self.mode = item.pop("mode", "solo")
            self.follower = item.pop("follower", "B")
            if self.follower not in ("A", "B"):
                raise ValueError("Bad deck")
            if self.mode not in ("solo", "match", "ride") or (
                self.mode == "match"
                and item["control"] != "pitch" + self.follower
                or self.mode == "ride"
                and item["control"] != "cross"
            ):
                raise ValueError("Bad physical gesture")
            validate([item])
            if item["control"] in ("syncA", "syncB"):
                raise ValueError("Sync unavailable")
            self.started = True
            self.current = item
            self.preparing = (
                self.reactive and self.mode != "match" and item["control"] in ADJUSTABLE
            )
            self.clock = time.monotonic()
            yield item

    def revise(self, stage, completed=0):
        edit = self.inputs.change(self.segment, self.current, completed)
        if edit is not None:
            self.current.update(edit["revise"])
            self.send(revised=self.current, segment=self.segment, id=edit["id"], stage=stage)
        return self.current["value"]

    def ask(self, control):
        self.send(adjust=control)
        delta = self.inputs.commands.get()
        if type(delta) not in (float, int) or not -1 <= delta <= 1:
            raise ValueError("Invalid adjustment")
        return delta

    def observe(self, frame, rig, segment):
        if not self.started:
            return
        if self.preparing:
            self.revise("approach")
        self.clock += 1 / 30
        time.sleep(max(0, self.clock - time.monotonic()))
        self.clock = max(self.clock, time.monotonic() - 0.05)
        keys = {}
        now = time.monotonic()
        # Render a new overview independently of wrist inferences.
        if now - self.last > (1.4 if self.reactive else 0.72):
            fresh, _ = rig.camera.read(rig.survey, frames=2)
            keys["scene"] = image(fresh)
            self.last = now
        name = frame["rgb"]
        if name and name != self.wrist and "hand" in name:
            self.wrist = name
            keys["wrist"] = base64.b64encode((rig.root / name).read_bytes()).decode()
        self.send(
            score=frame["score"],
            skill=frame["skill"],
            segment=segment,
            arm=frame["arm"],
            both=frame["both"],
            nudge=frame["nudge"],
            **keys,
        )

    def complete(self, performance, record):
        result = assess({"performance": performance, "frames": record})
        self.send(done=result["checks"][-1], passed=result["passed"])
        if not result["passed"]:
            raise RuntimeError("Incomplete motion")


if __name__ == "__main__":
    config = json.loads(sys.stdin.buffer.readline(1024))
    doc = local(bpm=config["bpm"])
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 1000000:
        raise ValueError("Bad seed")
    out = Path("runs/radio") / uuid4().hex
    out.mkdir(parents=True)
    # Keep Kit and native diagnostics off the wire.
    pipe = os.fdopen(os.dup(1), "w", encoding="ascii")
    log = (out / "worker.log").open("w")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    stream = Stream(pipe, out.name, config.get("reactive") is True)
    try:
        args = settings(doc, seed, out)
        args.live = stream
        app = launch()
        try:
            execute(app, args)
            stream.send(closed=True)
        finally:
            app.close()
    except Exception as exc:
        stream.send(error=type(exc).__name__, job=out.name)
        raise
