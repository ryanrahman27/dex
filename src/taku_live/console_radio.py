"""A wall-clock 48 kHz mixer. Input events come from the moving Isaac mechanisms."""

from collections import deque

import numpy as np

from .console_listen import RATE, cue, listen, pitch, target_pitch
from .console_performance import PADS, PARTS, SLIDE, step, validate

HZ = 20
N = RATE // HZ
T = np.arange(N) / N
SIDES = "AB"


def wrap(x):
    return (x + 0.5) % 1 - 0.5


def monitor(sources, heads):
    # Pre-fader headphone taps. Only music behind the playheads is analyzed.
    observed = []
    for source, end in zip(sources, heads):
        n = min(len(source), 12 * RATE)
        index = int(end) % len(source)
        x = (
            source[index - n : index]
            if index >= n
            else np.concatenate((source[index - n :], source[:index]))
        )
        try:
            observed.append(listen(x))
        except ValueError:
            observed.append(None)
    return heads, observed


class Deck:
    def __init__(self, source, playing):
        self.source = source
        self.tempo, self.start, self.phase = cue(source)
        self.head = self.start
        self.playing = playing
        self.speed = 1.0
        self.trim = 0.0
        self.loop = None
        self.vinyl = None
        self.echo = False
        self.filter = 0.0
        self.history = deque(maxlen=50)
        self.tail = np.zeros(2)
        self.turn = 0.0
        self.reverse = 0
        self.corrections = 0
        self.outliers = []
        self.gain = min(2.5, 0.13 / max(0.015, np.std(source[: RATE * 45])))

    def hit(self, button):
        if button == "play":
            self.playing = not self.playing
        elif button == "cue":
            self.playing = False
            self.loop = None
            self.vinyl = None
            self.head = self.start
            self.phase = self.initial
        elif button == "loop":
            self.loop = None if self.loop is not None else self.head
        elif button == "echo":
            self.echo = not self.echo

    def render(self):
        dry = self.head
        rate = self.speed + self.trim
        if self.playing:
            self.head += N * rate
            self.phase = (self.phase + rate * self.tempo / 60 / HZ) % 1
            if self.loop is not None and self.head >= self.loop + 4 * 60 * RATE / self.tempo:
                self.head -= 4 * 60 * RATE / self.tempo
        rotating = abs(self.turn) > 0.003
        if rotating:
            if self.vinyl is None:
                self.vinyl = dry
            dry = self.vinyl
            distance = self.turn * 1.8 * RATE / (2 * np.pi)
            self.vinyl += distance
            self.reverse += int(distance < 0)
        else:
            distance = N * rate
            self.vinyl = None
        self.turn = 0.0
        if rotating or self.playing:
            cursor = dry + distance * T
            j = np.floor(cursor).astype(np.int64)
            a = (cursor - j)[:, None]
            x = self.gain * (
                self.source[j % len(self.source)] * (1 - a)
                + self.source[(j + 1) % len(self.source)] * a
            )
            if abs(self.filter) > 0.8:
                cutoff = (
                    20000 * 2 ** (7 * self.filter / 65)
                    if self.filter < 0
                    else 30 * 2 ** (6 * self.filter / 65)
                )
                curve = 1 / (1 + (np.fft.rfftfreq(N, 1 / RATE) / cutoff) ** 4)
                low = np.fft.irfft(np.fft.rfft(x, axis=0) * curve[:, None], axis=0)
                x = low if self.filter < 0 else x - low
        else:
            x = np.zeros((N, 2))
        x[:96] += (self.tail - x[0]) * np.linspace(1, 0, 96)[:, None]
        self.tail = x[-1].copy()
        delay = round(0.75 * 60 * HZ / (self.tempo * rate))
        self.history.append(x.copy() if self.echo else None)
        for i in range(1, 4):
            if len(self.history) > i * delay:
                old = self.history[-1 - i * delay]
                if old is not None:
                    x += old[:, ::-1] * (0.42**i)
        return x


class Radio:
    def __init__(self, sources):
        self.decks = [Deck(s, i == 0) for i, s in enumerate(sources)]
        for d in self.decks:
            d.initial = d.phase
        self.score = dict.fromkeys(PARTS, 0.0) | {"cross": -SLIDE}
        self.held = set()
        self.matched = False
        self.last = 0.0
        self.tick = 0
        self.events = []
        self.evidence = 0
        self.fresh = False

    @property
    def bpm(self):
        return [d.tempo for d in self.decks]

    @property
    def heads(self):
        return tuple(d.head for d in self.decks)

    def drift(self):
        a, b = self.decks
        return wrap(b.phase - a.phase)

    def correct(self, result):
        heads, predictions = result
        valid = True
        for d, head, reading in zip(self.decks, heads, predictions):
            if reading is None or abs(reading[0] - d.tempo) > 0.9:
                d.outliers.clear()
                valid = False
                continue
            new = (reading[1] + (d.head - head) / RATE * d.tempo / 60) % 1
            error = wrap(new - d.phase)
            if abs(error) > 0.105:
                # Adjacent estimates share eleven seconds of sound. A repeated
                # weak offbeat can look like a persistent phase jump.
                if reading[2] < 0.25:
                    d.outliers.clear()
                    valid = False
                    continue
                d.outliers = (d.outliers + [error])[-3:]
                if len(d.outliers) < 3 or np.ptp(d.outliers) > 0.04:
                    valid = False
                    continue
            d.outliers.clear()
            d.phase = (d.phase + 0.6 * error) % 1
            d.tempo = 0.92 * d.tempo + 0.08 * reading[0]
            d.corrections += 1
        if valid:
            self.evidence = self.tick
            self.fresh = True
        return valid

    def motion(self, requested):
        if requested == step("matchB"):
            a, b = self.decks
            return step("pitchB", target_pitch(a.tempo * a.speed, b.tempo))
        validate([requested])
        if requested["control"] in ("syncA", "syncB"):
            raise ValueError("No Sync in listening mode")
        return requested

    def finish(self, requested):
        key = requested["control"]
        if key in ("matchB", "pitchB", "pitchA"):
            self.matched = key == "matchB"
            self.decks[1].trim = 0.0

    def apply(self, score):
        if set(score) != set(PARTS) or not all(
            isinstance(v, (float, int)) and abs(v) < 100 for v in score.values()
        ):
            raise ValueError("Invalid physical reading")
        for side, d in zip(SIDES, self.decks):
            for pad in PADS:
                k = pad + side
                if score[k] > -0.003:
                    self.held.discard(k)
                if score[k] <= -0.007 and k not in self.held:
                    if pad == "sync":
                        raise ValueError("Unexpected Sync press")
                    self.held.add(k)
                    self.events.append((self.tick, k))
                    d.hit(pad)
            d.speed = 1 + 0.1 * float(np.clip(score["pitch" + side] / SLIDE, -1, 1))
            d.filter = np.degrees(score["filter" + side])
            angle = score["jog" + side] - self.score["jog" + side]
            d.turn += float(np.arctan2(np.sin(angle), np.cos(angle)))
        self.score = score

    def render(self):
        a, b = self.decks
        if self.tick % 5 == 0:
            if (
                self.matched
                and a.playing
                and b.playing
                and self.fresh
                and self.tick - self.evidence < 3 * HZ
            ):
                # No jumps, quantization or beat-grid lock. The learned policy
                # bends B temporarily, leaving the physical slider as the base.
                delta = pitch(b.tempo * b.speed / (a.tempo * a.speed) - 1, self.drift())
                b.trim = float(np.clip(delta, -0.06, 0.06))
            else:
                b.trim = 0.0
        cross = float(np.clip(0.5 + 0.5 * self.score["cross"] / SLIDE, 0, 1))
        theta = (self.last + T * (cross - self.last))[:, None] * (np.pi * 0.5)
        self.last = cross
        x = a.render() * np.cos(theta) + b.render() * np.sin(theta)
        self.tick += 1
        return (np.tanh(x * 1.4) * 30700).astype("<i2")

    def status(self):
        return {
            "t": self.tick / HZ,
            "bpm": [round(d.tempo * (d.speed + d.trim), 2) for d in self.decks],
            "phase": round(self.drift(), 4),
            "playing": [d.playing for d in self.decks],
            "pitch": round((self.decks[1].speed - 1) * 100, 3),
            "bend": round(self.decks[1].trim * 100, 3),
            "match": self.matched,
            "heard": self.tick - self.evidence < 3 * HZ and self.fresh,
            "mix": round(self.last * 100, 1),
            "reverse": [d.reverse for d in self.decks],
        }
