"""Causal performance controller. Its only sensor input is two audio streams."""

from collections import deque

import numpy as np

from .console_listen import HOP, RATE, listen, pulses, target_pitch
from .console_performance import step
from .console_radio import HZ, SECONDS_PER_RADIAN, N, wrap

WINDOW = 7 * HZ


def validate_ear_state(state):
    """Guard both the live request and the recorded model-facing state."""
    fields = {
        "active",
        "proposed",
        "remaining_calls",
        "completed",
        "playing",
        "follower",
        "audio_only",
        "cue_seconds",
    }
    if state.get("reactive"):
        fields.update(("stage", "reactive"))
    if state.get("paced_blend") is True:
        fields.add("paced_blend")
        if state.get("bass_swap") is True:
            fields.add("bass_swap")
    if "intro_remaining_s" in state:
        fields.add("intro_remaining_s")
        remaining = state["intro_remaining_s"]
        if type(remaining) not in (int, float) or not 0 <= remaining <= 48:
            raise ValueError("Invalid cue estimate")
    if "intro_loop_requested" in state:
        fields.add("intro_loop_requested")
        if state["intro_loop_requested"] is not True or "intro_remaining_s" not in state:
            raise ValueError("Unexpected intro loop state")
    if set(state) != fields or state["audio_only"] is not True:
        raise ValueError("Unexpected sensory director inputs")
    for action in [state["active"], state["proposed"], *state["completed"]]:
        if action is not None and (
            not isinstance(action, dict) or set(action) != {"control", "value"}
        ):
            raise ValueError("Unexpected sensory action fields")


def estimate(blocks):
    """Estimate tempo over seven seconds, phase over the most recent four beats."""
    pcm = np.concatenate(blocks)
    bpm, phase, strength = listen(pcm)
    prob, features = pulses(pcm)
    t = (np.arange(len(prob)) + 5.5) * HOP / RATE - len(pcm) / RATE
    weights = prob + 0.8 * features.mean(1)
    recent = t >= -240 / bpm
    # Find the strongest persistent recent pulse near the long-window phase.
    bins = np.rint((-t[recent] * bpm / 60) % 1 * 100).astype(int) % 100
    hist = np.bincount(bins, weights=weights[recent], minlength=100)
    kernel = np.exp(-0.5 * (np.fft.fftfreq(100) * 32) ** 2)
    smooth = np.fft.ifft(np.fft.fft(hist) * np.fft.fft(kernel)).real
    prior = wrap(np.arange(100) / 100 - phase)
    phase = np.argmax(smooth * np.exp(-0.5 * (prior / 0.22) ** 2)) / 100
    return float(bpm), float(phase), float(strength)


def audition(tick, channels, cue=None, elapsed=None, loop=False):
    estimates = []
    for i, blocks in enumerate(channels):
        if i == 1 and cue is not None and elapsed is not None:
            position = cue.locate(blocks, elapsed, loop=loop)
            if position is not None and position < (cue.change or 8):
                estimates.append((cue.bpm, (cue.phase + position * cue.bpm / 60) % 1, 1.0))
                return tick, estimates, position
            if elapsed < 6:
                return tick, None
        if len(blocks) < WINDOW:
            return tick, None
        try:
            estimates.append(estimate(blocks))
        except ValueError:
            return tick, None
    return tick, estimates


class Headphones:
    def __init__(self, cue=None):
        self.cue = cue
        self.cue_start = None
        self.cue_loop = False
        self.cue_epoch = 0
        self.registered = None
        self.loop_anchor = self.exit_bound = None
        self.wheel_only = False
        self.channels = [deque(maxlen=WINDOW), deque(maxlen=WINDOW)]
        self.tick = self.evidence = 0
        self.follower = "B"
        self.matched = False
        self.readings = None
        self.pitch = {s: 0.0 for s in "AB"}
        self.phase = None
        self.steer_tick = -1000
        self.confirmed = False
        self.tempo_gap = 0.0
        self.tracking = False
        self.pending_pitch = 0.0

    def push(self, a, b):
        if any(pcm.shape != (N,) or not np.isfinite(pcm).all() for pcm in (a, b)):
            raise ValueError("Invalid headphone block")
        if self.cue is not None and self.cue_start is None and np.max(np.abs(b)) > 1e-5:
            self.cue_start = self.tick
        for channel, pcm in zip(self.channels, (a, b)):
            if (
                np.max(np.abs(pcm)) < 1.0e-6
                and len(channel) >= 4
                and all(np.max(np.abs(v)) < 1.0e-6 for v in list(channel)[-4:])
            ):
                channel.clear()
                self.readings = None
                self.confirmed = False
                self.tracking = False
                self.evidence = self.tick
            channel.append(pcm.astype(np.float32, copy=True))
        self.tick += 1

    @property
    def playing(self):
        return [any(np.max(np.abs(x)) > 1.0e-5 for x in list(c)[-5:]) for c in self.channels]

    @property
    def fresh(self):
        timeout = 4 * HZ if self.tracking else HZ
        return (
            self.readings is not None and self.tick - self.evidence < timeout and all(self.playing)
        )

    def snapshot(self):
        args = self.tick, [tuple(c) for c in self.channels]
        if self.cue is not None and self.cue_start is not None:
            return (*args, self.cue, (self.tick - self.cue_start) / HZ, self.cue_loop)
        return args

    def correct(self, result):
        tick, values, *position = result
        if (
            values is not None
            and max(self.evidence, self.cue_epoch) < tick <= self.tick
            and all(self.playing)
        ):
            if self.tracking:
                a, b = values if self.follower == "B" else values[::-1]
                if tick - self.steer_tick < (HZ if position else 2 * HZ):
                    return
                observed = wrap(b[1] - a[1])
                elapsed = (tick - self.evidence) / HZ
                predicted = self.phase + elapsed * self.tempo_gap / 60
                diff = wrap(observed - predicted)
                # Offbeats and fills must not cause another wheel turn. After
                # a nudge, confirm its effect from a new acoustic observation.
                if abs(diff) > 0.085 or abs(b[0] - a[0]) > 1.0:
                    return
                self.confirmed = True
                self.phase = wrap(predicted + 0.48 * diff)
                if tick - self.steer_tick > WINDOW:
                    self.tempo_gap = 0.85 * self.tempo_gap + 0.15 * (b[0] - a[0])
            self.readings = values
            self.evidence = tick
            self.registered = (position[0], tick) if position else None
            if self.cue_loop and position and self.exit_bound is None:
                self.loop_anchor = self.registered

    def intro_remaining(self):
        if self.cue is None or self.cue.change is None:
            return None
        if self.cue_start is None:
            return self.cue.change
        estimates = []
        if self.registered is not None:
            pos, tick = self.registered
            if self.tick - tick <= 2 * HZ:
                estimates.append(pos + (self.tick - tick) / HZ)
        if self.exit_bound is not None:
            # A bar can wrap during the button press, before the arm reports
            # release. Do not gain a new bar of budget from an ambiguous wrap.
            estimates.append((self.tick - self.exit_bound) / HZ)
        return max(0.0, self.cue.change - max(estimates)) if estimates else None

    def blend_duration(self):
        """Recheck available time just before moving the crossfader."""
        from .console_phrase import sweep_seconds

        if self.follower != "B" or not self.matched or not self.fresh or self.cue is None:
            return None
        remaining = self.intro_remaining()
        if remaining is None:
            # A short intro may have no detectable repeating section. Allow a
            # gradual blend only when audio still matches the opening bar after
            # its first wrap. A loop request alone is insufficient evidence.
            if not (
                self.cue_loop
                and self.exit_bound is None
                and self.registered
                and self.cue_start is not None
                and self.registered[1] - self.cue_start > 240 * HZ / self.cue.bpm
                and self.tick - self.registered[1] <= 2 * HZ
            ):
                return None
            remaining = float("inf")
        return sweep_seconds(self.cue.bpm, remaining)

    def motion(self, requested):
        key = requested["control"]
        if key == "loopB" and self.cue_loop and self.cue and self.loop_anchor:
            # Last confirmed opening bar *before* the release gesture. Even
            # if correlation drops, its end is an upper bound on progress.
            _, tick = self.loop_anchor
            self.exit_bound = tick - int(np.ceil(240 * HZ / self.cue.bpm))
        if key in ("matchA", "matchB"):
            if not self.fresh:
                raise ValueError("Insufficient recent headphone audio")
            self.follower = key[-1]
            self.matched = False
            self.tracking = False
            a, b = self.pair()
            ratio = target_pitch(a[0], b[0])
            prior = self.pitch[self.follower]
            # Avoid touching an already matched fader. Early registration must
            # agree with cue audio and the reference tempo on this observation.
            self.wheel_only = self.registered is not None and abs(a[0] - b[0]) <= 0.10
            if self.wheel_only:
                ratio = 0.0
            self.pending_pitch = float(np.clip(prior + ratio * (1 + prior / 100), -10.0, 10.0))
            return step("pitch" + self.follower, self.pending_pitch)
        return requested

    def pair(self):
        if self.readings is None:
            raise ValueError("No audible pair")
        return self.readings if self.follower == "B" else self.readings[::-1]

    def finish(self, requested):
        key = requested["control"]
        if key == "cueB":
            self.cue_start = self.registered = None
            self.loop_anchor = self.exit_bound = None
            self.cue_loop = False
            self.cue_epoch = self.tick
        if key == "loopB" and self.cue is not None:
            self.cue_epoch = self.tick
            if self.cue_loop:
                anchor = self.registered or self.loop_anchor
                if anchor is not None:
                    pos, tick = anchor
                    self.cue_start = tick - round(pos * HZ)
                self.loop_anchor = None
            elif self.cue_start is not None:
                # A loop started in mid-track has an unknown anchor.
                self.cue = None
            self.cue_loop = not self.cue_loop
            self.registered = None
        if key == "pitchB" or (key == "matchB" and not self.wheel_only):
            self.cue = self.registered = None
            self.loop_anchor = self.exit_bound = None
            self.cue_epoch = self.tick
        if key.startswith(("match", "pitch", "play", "cue")):
            self.matched = key.startswith("match")
            if not self.matched:
                self.tracking = False
        if self.matched and key.startswith("match"):
            self.pitch[self.follower] = self.pending_pitch
        if key.startswith("pitch"):
            self.pitch[key[-1]] = requested["value"]

    def advice(self, control):
        if not self.fresh:
            return None
        a, b = self.pair()
        if control == "pitch":
            error = float(np.clip(100 * (a[0] / b[0] - 1), -0.9, 0.9))
            if abs(error) >= 0.035:
                self.pending_pitch += error
            return error
        if not self.tracking:
            self.phase = wrap(b[1] - a[1])
            self.tempo_gap = float(np.clip(b[0] - a[0], -0.15, 0.15))
            self.confirmed = True
            self.tracking = True
        phase = wrap(self.phase + (self.tick - self.evidence) / HZ * self.tempo_gap / 60)
        if control == "swap":
            # Start turning just ahead of a beat. Never steer either wheel
            # while both hands are gripping the filters.
            beat = (a[1] + ((self.tick - self.evidence) / HZ + 0.20) * a[0] / 60) % 1
            return float(
                self.matched
                and self.confirmed
                and abs(phase) < 0.065
                and abs(a[0] - b[0]) < 0.7
                and abs(wrap(beat)) < 0.23
            )
        if control == "verify":
            safe = self.confirmed and abs(phase) < 0.055 and abs(b[0] - a[0]) < 0.7
            remaining = self.intro_remaining()
            if (
                safe
                and self.follower == "B"
                and remaining is not None
                and remaining > 6
                and self.registered
            ):
                # Allow for the gripper's response. Anchor four-beat groups
                # to the cued intro, not a simulator clock or annotated grid.
                pos, tick = self.registered
                beat = self.cue.phase + (pos + (self.tick - tick) / HZ + 0.22) * self.cue.bpm / 60
                safe = abs((beat + 2) % 4 - 2) < 0.45
            return float(safe)
        if control != "jog":
            raise ValueError("Unknown audio adjustment")
        if abs(phase) < 0.023 or not self.confirmed:
            return 0.0
        goal = float(np.clip(-phase * 60 / b[0] / SECONDS_PER_RADIAN, -0.86, 0.86))
        self.phase = wrap(self.phase + goal * SECONDS_PER_RADIAN * b[0] / 60)
        self.steer_tick = self.tick
        self.confirmed = False
        return goal

    def state(self, active, planned, remaining, completed):
        result = {
            "active": active,
            "proposed": planned,
            "remaining_calls": remaining,
            "completed": list(completed),
            "playing": self.playing,
            "follower": self.follower if self.matched else None,
            "audio_only": True,
        }
        remaining = self.intro_remaining()
        if remaining is not None:
            result["intro_remaining_s"] = round(remaining, 1)
            if self.cue_loop:
                result["intro_loop_requested"] = True
        return result
