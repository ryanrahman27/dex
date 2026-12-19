"""Local cue pre-listening. Only the sound at the selected cue enters this module."""

from dataclasses import dataclass

import numpy as np

from .console_listen import RATE, listen
from .console_performance import SLIDE
from .console_radio import HZ


def sweep_seconds(bpm, remaining):
    """Time for a full throw, in whole bars when the cue permits it."""
    # Budget for network latency, grip settling and an ambiguous loop exit.
    available = min(14.0, remaining - 4.5)
    bar = 240.0 / bpm
    bars = min(6, int((available + 0.01) / bar))
    return round(bars * bar, 3) if bars * bar >= 3.0 else None


class BlendPace:
    """Limit hand speed using elapsed time and accumulated encoder travel.

    The learned contact policy keeps control of direction, stopping and grip.
    A shorter target takes proportionally less time. Revisions, including a
    reversal, do not restart a time script or force an end position.
    """

    def __init__(self, seconds):
        if type(seconds) not in (int, float) or not 3 <= seconds <= 14.01:
            raise ValueError("Invalid crossfader duration")
        self.speed = 2 * SLIDE / seconds
        self.travel = self.previous = 0.0

    def limit(self, position, elapsed):
        self.travel += abs(position - self.previous)
        self.previous = position
        lag = elapsed - self.travel / self.speed
        # Nominal response of the compliant grasp is ~1/6 of the rate
        # command per 30 Hz tick. Trim the cap from measured progress.
        trim = np.clip(1 + 3 * lag, 0.25, 3.0)
        return min(0.005, self.speed * 6 / 30 * trim)


def intro_end(pcm, bpm):
    """First sustained change after a repeating intro, in seconds, or abstain.

    Compare matching sixteenth notes across the first bars. An arrangement
    change is a conservative handoff deadline, not a vocal classification.
    """
    hop = 60 * RATE / bpm / 4
    starts = np.rint(np.arange(0, len(pcm) - 4096, hop)).astype(int)
    if len(starts) < 128:
        return None
    # Texture between attacks as well as on each attack.
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 4096)[starts]
    power = abs(np.fft.rfft(frames * np.hanning(4096), axis=1)) ** 2
    bands = np.unique(np.rint(np.geomspace(7, 780, 56)).astype(int))
    spec = np.sqrt(np.add.reduceat(power, bands, axis=1)[:, :-1])
    level = np.percentile(spec, 90)
    if level < 1e-6:
        return None
    texture = np.log1p(8 * spec / level)
    # Period must repeat cleanly at least twice before relying on it.
    best = None
    for period in (16, 32, 64):
        delta = np.sqrt(np.mean((texture[period:] - texture[:-period]) ** 2, axis=1))
        baseline = np.percentile(delta[:period], 85)
        if baseline > 0.24:
            continue
        threshold = max(0.28, 2.5 * baseline)
        different = delta > threshold
        changed = np.flatnonzero(np.convolve(different.astype(int), np.ones(6), "valid") >= 4)
        if not len(changed):
            continue
        start = period + int(changed[0])
        if start < 2 * period:
            continue
        if best is None or baseline < best[0]:
            best = baseline, start
    if best is None:
        return None
    return round(best[1] * hop / RATE, 2)


def decimate(pcm):
    return np.asarray(pcm[: len(pcm) // 8 * 8], dtype=np.float32).reshape(-1, 8).mean(1)


@dataclass(frozen=True)
class CueMap:
    bpm: float
    phase: float
    samples: np.ndarray
    change: float | None

    @classmethod
    def hear(cls, audio):
        pcm = np.asarray(audio, dtype=np.float32)
        if pcm.ndim == 2:
            pcm = pcm.mean(1)
        if pcm.ndim != 1 or len(pcm) < 12 * RATE or not np.isfinite(pcm).all():
            return None
        try:
            bpm, phase, _ = listen(pcm[: 8 * RATE])
            check, _, _ = listen(pcm[: 12 * RATE])
        except ValueError:
            return None
        if abs(bpm - check) > 0.12:
            return None
        return cls(
            (bpm + check) / 2, (phase - 8 * bpm / 60) % 1, decimate(pcm), intro_end(pcm, bpm)
        )

    def locate(self, blocks, elapsed, loop=False):
        """Register a live half-second headphone clip against a nearby cue passage."""
        if (
            elapsed < 0.8
            or (not loop and elapsed > len(self.samples) * 8 / RATE)
            or len(blocks) < HZ // 2
        ):
            return None
        y = decimate(np.concatenate(blocks[-HZ // 2 :]))
        rate = RATE // 8
        lo = max(0, round((elapsed - 0.36) * rate) - len(y))
        hi = round((elapsed + 0.36) * rate)
        if loop:
            # A request to loop the stopped cue is only a hypothesis. Confirm
            # the wrap by correlating live audio with the repeated first bar.
            period = round(240 * rate / self.bpm)
            if len(self.samples) < period:
                return None
            x = self.samples[np.arange(lo, hi) % period]
        else:
            x = self.samples[lo:hi]
        if len(x) < len(y) or np.std(y) < 1e-5:
            return None
        y = y - y.mean()
        dot = np.correlate(x, y, "valid")
        energy = np.r_[0.0, np.cumsum(x.astype(float) ** 2)]
        score = dot / np.sqrt(np.maximum(1e-12, (energy[len(y) :] - energy[: -len(y)]) * (y @ y)))
        peak = int(score.argmax())
        # A repeated kick alone can correlate across distinct vocal passages.
        if score[peak] < 0.87:
            return None
        end = lo + peak + len(y)
        return (end % period if loop else end) / rate
