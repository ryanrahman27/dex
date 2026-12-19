"""A wall-clock 48 kHz mixer. Input events come from the moving Isaac mechanisms."""

from collections import deque

import numpy as np

from .console_listen import RATE, backbeat, cue, listen, target_pitch
from .console_performance import PADS, PARTS, SLIDE, step, validate

HZ = 20
N = RATE // HZ
T = np.arange(N) / N
SIDES = "AB"
# One full turn at 33 1/3 rpm. The same shaft drives slip scratches and nudges.
SECONDS_PER_RADIAN = 1.8 / (2 * np.pi)


def wrap(x):
    return (x + 0.5) % 1 - 0.5


def monitor(sources, heads, rates=(1.0, 1.0)):
    # Pre-fader headphone taps. Only music behind the playheads is analyzed.
    observed = []
    for source, end, rate in zip(sources, heads, rates):
        n = min(len(source), 12 * RATE)
        index = int(end) % len(source)
        x = (
            source[index - n : index]
            if index >= n
            else np.concatenate((source[index - n :], source[:index]))
        )
        try:
            # Audition the preceding phrase at the current physical slider speed.
            # Convert back to source coordinates for delayed phase observations.
            if abs(rate - 1) > 1e-6:
                idx = (len(x) - rate * np.arange(int(len(x) / rate), 0, -1)).astype(int)
                x = x[idx]
            bpm, phase, strength = listen(x)
            observed.append((bpm / rate, phase, strength))
        except ValueError:
            observed.append(None)
    return heads, observed


class SweepFilter:
    """Stereo overlap-add with one block of latency on both channels."""

    window = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))[:, None]
    frequency = np.fft.rfftfreq(2 * N, 1 / RATE)

    def __init__(self):
        self.previous = np.zeros((N, 2))
        self.overlap = np.zeros((N, 2))

    def process(self, pcm, angle):
        frame = np.concatenate((self.previous, pcm)) * self.window
        self.previous = pcm.copy()
        # Centre detent for the physical dial's neutral range. The two
        # adjacent window gains add to one even during a fast filter turn.
        depth = float(np.clip((abs(angle) - 3) / 62, 0, 1))
        if depth:
            cutoff = 30 * 2 ** (6 * depth) if angle > 0 else 20000 * 2 ** (-7 * depth)
            low = 1 / (1 + (self.frequency / cutoff) ** 4)
            gain = 1 - min(1.0, depth * 18) * (low if angle > 0 else 1 - low)
            frame = np.fft.irfft(np.fft.rfft(frame, axis=0) * gain[:, None], axis=0)
        frame *= self.window
        result = self.overlap + frame[:N]
        self.overlap = frame[N:]
        return result


class Deck:
    def __init__(self, source, playing, cue_seconds=None):
        self.source = source
        self.tempo, self.start, self.phase = cue(source)
        if cue_seconds is not None:
            if not 6 <= cue_seconds < len(source) / RATE:
                raise ValueError("Cue needs six seconds of audible pre-roll")
            self.start = round(cue_seconds * RATE)
            bpm, self.phase, _ = listen(source[max(0, self.start - RATE * 12) : self.start])
            if abs(bpm - self.tempo) > 0.9:
                raise ValueError("Unclear beat at the requested cue")
        self.head = self.start
        self.playing = playing
        self.speed = 1.0
        self.nudge = 0.0
        self.travel = 0.0
        self.loop = None
        self.vinyl = None
        self.contact = False
        self.turn_history = deque([0.0, 0.0], maxlen=2)
        self.echo = False
        self.filter = 0.0
        self.sweep = None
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
            self.loop = (
                None if self.loop is not None else (self.head, round(4 * 60 * RATE / self.tempo))
            )
        elif button == "echo":
            self.echo = not self.echo

    def render(self):
        dry = self.head
        rate = self.speed
        distance = N * rate + self.nudge * SECONDS_PER_RADIAN * RATE
        if self.playing:
            self.travel += self.nudge
            self.head += distance
            self.phase = (self.phase + distance / RATE * self.tempo / 60) % 2
            if self.loop is not None:
                start, length = self.loop
                self.head = start + (self.head - start) % length
        self.nudge = 0.0
        # A missed simulator packet is not a release of the platter. Spread
        # each measured displacement over three audio blocks while in contact.
        # The weights sum to one, including the final two blocks after release.
        if self.contact or any(self.turn_history):
            old, previous = self.turn_history
            self.turn_history.append(self.turn if abs(self.turn) > 0.003 else 0.0)
            self.turn = (old + 2 * previous + self.turn_history[-1]) * 0.25
            rotating = True
        else:
            rotating = abs(self.turn) > 0.003
        if rotating:
            if self.vinyl is None:
                self.vinyl = dry
            dry = self.vinyl
            distance = self.turn * SECONDS_PER_RADIAN * RATE
            self.vinyl += distance
            self.reverse += int(distance < 0)
        else:
            self.vinyl = None
        self.turn = 0.0
        if rotating or self.playing:
            cursor = dry + distance * T
            if not rotating and self.loop is not None:
                cursor = start + (cursor - start) % length
            j = np.floor(cursor).astype(np.int64)
            a = (cursor - j)[:, None]
            x = self.gain * (
                self.source[j % len(self.source)] * (1 - a)
                + self.source[(j + 1) % len(self.source)] * a
            )
            if getattr(self, "monitor_enabled", False):
                self.monitor_pcm = x.mean(1).astype(np.float32)
            if self.sweep is None and abs(self.filter) > 0.8:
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
            if getattr(self, "monitor_enabled", False):
                self.monitor_pcm = np.zeros(N, dtype=np.float32)
        if rotating and not distance:
            x.fill(0)
        x[:96] += (self.tail - x[0]) * np.linspace(1, 0, 96)[:, None]
        self.tail = x[-1].copy()
        if self.sweep is not None:
            x = self.sweep.process(x, self.filter)
        delay = round(0.75 * 60 * HZ / (self.tempo * rate))
        self.history.append(x.copy() if self.echo else None)
        for i in range(1, 4):
            if len(self.history) > i * delay:
                old = self.history[-1 - i * delay]
                if old is not None:
                    x += old[:, ::-1] * (0.42**i)
        return x


class Radio:
    def __init__(self, sources, cue_b=None, *, smooth_filters=False):
        self.decks = [Deck(s, i == 0, cue_b if i else None) for i, s in enumerate(sources)]
        if smooth_filters:
            for deck in self.decks:
                deck.sweep = SweepFilter()
        parity = [backbeat(d.source, d.tempo, d.start, d.phase) for d in self.decks]
        self.period = 1 if None in parity else 2
        for d, offset in zip(self.decks, parity):
            if self.period == 2:
                d.phase += offset
            d.initial = d.phase
        self.score = dict.fromkeys(PARTS, 0.0) | {"cross": -SLIDE}
        self.held = set()
        self.matched = False
        self.follower = "B"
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
        return wrap((b.phase - a.phase) / self.period) * self.period

    def correct(self, result, *, tracking=False):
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
            # Overlapping windows are strongly correlated. Avoid steering a
            # moving wheel after a single displaced transient.
            gain = 0.08 if tracking and d.corrections >= 3 else 0.6
            d.phase = (d.phase + gain * error) % 2
            d.tempo = 0.92 * d.tempo + 0.08 * reading[0]
            d.corrections += 1
        if valid:
            self.evidence = self.tick
            self.fresh = True
        return valid

    def motion(self, requested):
        if requested in (step("matchA"), step("matchB")):
            side = requested["control"][-1]
            master, target = self.decks if side == "B" else self.decks[::-1]
            goal = target_pitch(master.tempo * master.speed, target.tempo)
            self.follower = side
            self.matched = False
            return step("pitch" + side, goal)
        validate([requested])
        if requested["control"] in ("syncA", "syncB"):
            raise ValueError("No Sync in listening mode")
        return requested

    def finish(self, requested):
        key = requested["control"]
        if key in ("matchB", "matchA", "pitchB", "pitchA", "cueA", "cueB", "playA", "playB"):
            self.matched = key.startswith("match")

    def advice(self, control):
        """Return a relative hand goal. Never write speed, position or audio here."""
        a, b = self.decks if self.follower == "B" else self.decks[::-1]
        if not (a.playing and b.playing and self.fresh and self.tick - self.evidence < 3 * HZ):
            return None
        if control == "verify":
            return float(
                abs(self.drift()) <= 0.055 and abs(a.tempo * a.speed - b.tempo * b.speed) < 0.7
            )
        if control == "pitch":
            error = 100 * (a.tempo * a.speed / b.tempo - b.speed)
            return float(np.clip(error, -0.9, 0.9))
        if control != "jog":
            raise ValueError("Unknown feedback axis")
        error = self.drift() if self.follower == "B" else -self.drift()
        return float(np.clip(-error * 60 / b.tempo / SECONDS_PER_RADIAN, -0.86, 0.86))

    def apply(self, score, nudge=False):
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
            delta = float(np.arctan2(np.sin(angle), np.cos(angle)))
            if nudge and side == self.follower:
                d.nudge += delta
            else:
                d.turn += delta
        self.score = score

    def render(self):
        a, b = self.decks
        cross = float(np.clip(0.5 + 0.5 * self.score["cross"] / SLIDE, 0, 1))
        theta = (self.last + T * (cross - self.last))[:, None] * (np.pi * 0.5)
        self.last = cross
        x = a.render() * np.cos(theta) + b.render() * np.sin(theta)
        self.tick += 1
        return (np.tanh(x * 1.4) * 30700).astype("<i2")

    def status(self):
        deck = self.decks[SIDES.index(self.follower)]
        return {
            "follower": self.follower,
            "beat_period": self.period,
            "t": self.tick / HZ,
            "bpm": [round(d.tempo * d.speed, 2) for d in self.decks],
            "phase": round(self.drift(), 4),
            "playing": [d.playing for d in self.decks],
            "loop": [d.loop is not None for d in self.decks],
            "pitch": round((deck.speed - 1) * 100, 3),
            "jog": round(float(np.degrees(deck.travel)), 3),
            "match": self.matched,
            "heard": self.tick - self.evidence < 3 * HZ and self.fresh,
            "mix": round(self.last * 100, 1),
            "reverse": [d.reverse for d in self.decks],
        }
