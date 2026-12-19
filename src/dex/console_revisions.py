"""Route commands, live target changes and jog corrections over one Isaac pipe."""

import json
from queue import Empty, SimpleQueue

from .console_performance import validate

ADJUSTABLE = frozenset(("cross", "pitchA", "pitchB", "filterA", "filterB", "jogA", "jogB"))


class LiveInput:
    def __init__(self):
        self.commands = SimpleQueue()
        self.revisions = SimpleQueue()
        self.steering = SimpleQueue()
        self.latest = 0

    def read(self, stream):
        try:
            with stream:
                while line := stream.readline(1024):
                    message = json.loads(line)
                    if message is None:
                        break
                    if isinstance(message, dict) and "revise" in message:
                        self.revisions.put(message)
                    elif isinstance(message, dict) and "steer" in message:
                        self.steering.put(message)
                    else:
                        self.commands.put(message)
        finally:
            self.commands.put(None)

    def change(self, segment, current, completed=0):
        """Consume only a fresh target for this exact gesture. Never queue a late edit."""
        newest = None
        while True:
            try:
                edit = self.revisions.get_nowait()
            except Empty:
                return newest
            target = edit["revise"]
            if edit["segment"] != segment or edit["id"] <= self.latest:
                continue
            self.latest = edit["id"]
            validate([target])
            key = target["control"]
            if key not in ADJUSTABLE or key != current["control"]:
                continue
            if key.startswith("jog") and target["value"] < completed:
                continue
            newest = edit

    def correction(self, segment):
        result = None
        while True:
            try:
                msg = self.steering.get_nowait()
            except Empty:
                return result
            if msg["segment"] == segment:
                value = msg["steer"]
                if type(value) not in (int, float) or not -1 <= value <= 1:
                    raise ValueError("Invalid live jog correction")
                result = value
