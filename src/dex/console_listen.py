"""CPU inference for the scratch actor, acoustic beat detector and tempo controller."""

from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("checkpoints") / "performance"
RATE = 48000
HOP = 240


@lru_cache
def weights(name):
    with np.load(WEIGHTS / (name + ".npz"), allow_pickle=False) as data:
        return tuple(data.values())


def wrist(yaw, velocity, path, tick, gap):
    (w,) = weights("scratch")
    state = np.array(
        [
            yaw,
            velocity * 10,
            path * 0.5,
            tick / 16 - 1,
            np.clip((gap - 0.0225) * 1000, -1, 1) * 0.1,
            1,
        ]
    )
    return float(0.091 * np.tanh(np.tanh(state @ w[:48].reshape(6, 8)) @ w[48:56] + w[56]))


def pitch(speed_error, phase_error):
    w, b, v, c = weights("bend")
    return float(
        0.12 * np.tanh(v @ np.tanh(w @ [10 * speed_error, 2 * phase_error] + b) + c).item()
    )


def pulses(samples):
    """Onset network at 200 Hz. Audio has no track ID, tempo, beat or transport metadata."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or len(x) < RATE * 6 or not np.all(np.isfinite(x)) or np.std(x) < 0.00015:
        raise ValueError("Need six seconds of audible music")
    mono = x[: len(x) // 4 * 4].reshape(-1, 4).mean(1)
    windows = np.lib.stride_tricks.sliding_window_view(mono, 480)[:: HOP // 4]
    spec = np.abs(np.fft.rfft(windows * np.hanning(480), axis=1))[:, 1:]
    levels = np.stack(
        [np.linalg.norm(a, axis=1) for a in np.split(spec, [3, 5, 9, 16, 30, 59, 119], axis=1)],
        axis=1,
    )
    onset = np.maximum(0, levels[3:] - levels[:-3])
    x = np.minimum(1, onset / (1.0e-5 + np.percentile(onset, 99.8, axis=0)))
    w, b, v, c = weights("ears")

    def conv(x, k, bias):
        win = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((3, 3), (0, 0))), 7, axis=0)
        return win.reshape(len(x), -1) @ k.reshape(len(k), -1).T + bias

    logit = conv(np.maximum(conv(x, w, b), 0), v, c).ravel()
    return 1 / (1 + np.exp(-np.clip(logit, -20, 20))), x


def listen(samples):
    prob, features = pulses(samples)
    energy = prob + 0.55 * features[:, :3].mean(1)
    if energy.sum() < 1.5:
        raise ValueError("No clear pulse")
    # A band-limited period search on neural activations, followed by sub-bin refinement.
    time = (np.arange(len(prob)) + 5.5) * HOP / RATE
    freq = np.fft.rfftfreq(65536, HOP / RATE) * 60

    def spectrum(x):
        return abs(np.fft.rfft(x - x.mean(), 65536))

    harmonic = spectrum(features.mean(1))
    power = spectrum(energy) + 0.65 * harmonic
    for multiple in (2, 4):
        power += np.interp(freq * multiple, freq, harmonic) * 0.85
    valid = (freq >= 84) & (freq <= 164)
    ii = np.argmax(power * valid)
    a, b, c = power[ii - 1 : ii + 2]
    bpm = float((ii + 0.5 * (a - c) / (a - 2 * b + c + 1e-12)) * freq[1])
    phasor = energy @ np.exp(-2j * np.pi * time * bpm / 60)
    confidence = float(abs(phasor) / energy.sum())
    if confidence < 0.065:
        raise ValueError("Ambiguous pulse")
    # Refine the beat at the strongest repeating transient near its circular mean.
    bins = np.rint((time * bpm / 60) % 1 * 100).astype(int) % 100
    histogram = np.bincount(bins, weights=prob + 0.8 * features.mean(1), minlength=100)
    smooth = np.fft.ifft(
        np.fft.fft(histogram) * np.fft.fft(np.exp(-0.5 * (np.fft.fftfreq(100) * 32) ** 2))
    ).real
    distance = (np.arange(100) / 100 + np.angle(phasor) / (2 * np.pi) + 0.5) % 1 - 0.5
    center = np.argmax(smooth * np.exp(-0.5 * (distance / 0.20) ** 2)) / 100
    phase = float((len(samples) / RATE * bpm / 60 - center) % 1)
    return bpm, phase, confidence


def cue(samples):
    """Listen to several pre-roll windows. Reject isolated alternative tempi."""
    if len(samples) < 8 * RATE:
        raise ValueError("Use at least eight seconds of music")
    duration = len(samples) / RATE
    size = min(12 * RATE, len(samples))
    positions = np.linspace(size, min(len(samples), 60 * RATE), 5).astype(int)
    estimates = []
    for end in positions:
        try:
            bpm, phase, strength = listen(samples[end - size : end])
        except ValueError:
            continue
        estimates.append((bpm, phase, strength, int(end) % len(samples)))
    if len(estimates) < 3:
        raise ValueError("Unclear rhythm")
    tempo = float(np.median([b for b, *_ in estimates]))
    good = [r for r in estimates if abs(r[0] - tempo) < 0.7]
    if len(good) < 3:
        raise ValueError("No consistent tempo")
    best = max(good, key=lambda r: r[2] - 0.003 * abs(r[3] / RATE - min(30, duration / 3)))
    return float(np.median([r[0] for r in good])), best[3], best[1]


def backbeat(samples, tempo, end, phase):
    """Classify the most recent pulse by alternating spectral balance in the pre-roll.

    Return 0 for the bass-heavy pulse, 1 for the brighter pulse, or abstain.
    This establishes two-beat parity, not the downbeat of a whole bar.
    """
    contrast = [[], []]
    for beat in range(-23, 1):
        center = round(end + (beat - phase) * 60 * RATE / tempo)
        if center < 1200 or center + 4800 > end:
            continue
        window = samples[center - 1200 : center + 4800]
        mono = window.mean(1) if window.ndim == 2 else window
        spectrum = np.abs(np.fft.rfft(mono))
        bass = np.linalg.norm(spectrum[3:16])
        if bass > 0.1:
            contrast[beat % 2].append(np.log((1e-6 + np.linalg.norm(spectrum[19:1000])) / bass))
    if min(map(len, contrast)) < 4:
        return None
    a, b = map(np.median, contrast)
    if abs(a - b) < 0.48:
        return None
    # Require consistent evidence across bars before treating two beats differently.
    lower, higher = contrast if a < b else contrast[::-1]
    if np.percentile(lower, 75) >= np.percentile(higher, 25):
        return None
    return int(a > b)


def target_pitch(master, incoming):
    """Settle the trained controller at zero phase discrepancy for a physical pitch request."""
    rate = 1.0
    if not 0.9 <= master / incoming <= 1.1:
        raise ValueError("Tempo difference exceeds physical pitch travel")
    for _ in range(6):
        rate += pitch(rate * incoming / master - 1, 0)
    return round(float(np.clip(100 * (rate - 1), -10, 10)), 3)
