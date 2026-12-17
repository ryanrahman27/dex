"""Two-deck monitor mix from measured console travel. No signal goes back to control."""

import wave
from pathlib import Path

import numpy as np

RATE = 48000
BEAT = 0.5


def automation(frames):
    """Plug contact, crossfader, filter frequency and record latch at sensor rate."""
    measures = np.array(
        [[f["score"][k] for k in ("patch", "level", "dial", "key")] for f in frames]
    )
    if not len(measures) or not np.isfinite(measures).all():
        raise ValueError("Expected a finite recording")
    plug, fader, angle, key = measures.T
    routed = np.clip((plug - 0.0225) / 0.001, 0, 1)
    blend = routed * np.clip(0.5 + fader / 0.066, 0, 1)
    cutoff = np.clip(2600 * 2 ** (np.degrees(angle) / 23), 180, 18000)
    return np.array([routed, blend, cutoff, np.maximum.accumulate(key <= -0.007)])


def loop(path, n):
    """Load up to the required length and repeat a beat-aligned PCM loop."""
    with wave.open(str(path), "rb") as src:
        channels = src.getnchannels()
        if src.getsampwidth() != 2 or channels not in (1, 2) or src.getframerate() != RATE:
            raise ValueError("Use a mono or stereo 48 kHz PCM16 WAVE file")
        x = np.frombuffer(src.readframes(n), "<i2").reshape(-1, channels)
    if len(x) < 1:
        raise ValueError("Empty track")
    return np.broadcast_to(x[np.arange(n) % len(x)] / 32768.0, (n, 2))


def records(n, tempo=120.0, transpose=0):
    """Original 120 BPM instrumental. Felt keys, delayed plucks, sub and percussion."""
    period = 60.0 / tempo
    a, b, drums = [np.zeros((n, 2)) for _ in range(3)]
    rng = np.random.default_rng(319)

    def voice(dest, beat, length, midi, volume, pan=0, kind="pluck"):
        i = round(beat * period * RATE)
        t = np.arange(min(n - i, round(RATE * length))) / RATE
        if not len(t):
            return
        phi = 2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t
        env = np.exp(-5 * t / length) * np.minimum(1, t / 0.003)
        if kind == "hat":
            y = np.diff(rng.normal(size=len(t)), prepend=0) * 0.44
        elif kind == "kick":
            y = np.sin(phi + 17 * (1 - np.exp(-48 * t)))
            env = np.exp(-9 * t) * np.minimum(1, t / 0.001)
        elif kind == "snare":
            y = 0.72 * rng.normal(size=len(t)) + 0.44 * np.sin(phi)
            env *= 1 + 0.65 * np.cos(t * 395)
        elif kind == "chord":
            y = np.sin(phi) + 0.55 * np.sin(phi * 1.004) + 0.32 * np.sin(phi * 2.001)
            env = np.minimum(1, t / 0.06) * np.exp(-3.4 * t / length)
        elif kind == "sub":
            y = np.sin(phi) + 0.33 * np.sin(2 * phi) + 0.12 * np.sin(3 * phi)
            env = np.minimum(1, t / 0.008) * np.exp(-3 * t / length)
        else:
            y = np.sin(phi + 1.4 * np.exp(-17 * t) * np.sin(phi * 2.001)) + 0.22 * np.sin(
                phi * 3.003
            )
        dest[i : i + len(t)] += np.outer(volume * y * env, (1 - pan, 1 + pan))

    harmony = [
        (33, 52, 55, 60, 64, 71),
        (29, 52, 57, 60, 64, 67),
        (36, 55, 59, 62, 64, 67),
        (31, 53, 57, 59, 62, 69),
    ]
    for beat in range(0, int(n / RATE / period) + 1, 4):
        root, *chord = [v + transpose for v in harmony[(beat // 4) % 4]]
        for j, m in enumerate(chord):
            voice(a, beat, 3.6, m, 0.055, (-1) ** j * 0.34, "chord")
            voice(b, beat + 0.5, 1.45, m, 0.046, (-1) ** j * 0.25, "chord")
            voice(b, beat + 2.75, 1.2, m, 0.041, (-1) ** j * 0.44, "chord")
        for j in range(4):
            voice(a, beat + j, 0.38, 35, 0.22, kind="kick")
            voice(drums, beat + j, 0.49, 31, 0.51, kind="kick")
            voice(a, beat + j + 0.5, 0.12, 0, 0.052, 0.08, "hat")
            voice(b, beat + j + 0.5, 0.24, 0, 0.102, -0.14, "hat")
            voice(b, beat + j + 0.77, 0.08, 0, 0.041, 0.38, "hat")
            if j % 2:
                for d in (0, 0.021, 0.042):
                    voice(drums, beat + j + d, 0.23, 52, 0.081, 0.18 - d * 8, "snare")
        for dt, octave in [(0, 0), (1.5, 0), (2.5, 12), (3.25, 0)]:
            voice(a, beat + dt, 0.65, root + octave, 0.155, kind="sub")
        for dt, octave in [(0.37, 0), (1.25, 12), (1.75, 0), (2.4, 0), (3.5, 12)]:
            voice(b, beat + dt, 0.48, root + octave, 0.235, kind="sub")
        for j, dt in enumerate([0, 0.75, 1.5, 2.25, 2.75, 3.5]):
            m = chord[[2, 3, 4, 1, 2, 0][j]] + 12
            voice(b, beat + dt, 0.84, m, 0.136, 0.2 * (-1) ** j)
            voice(b, beat + dt + 0.75, 0.68, m, 0.047, -0.36 * (-1) ** j)
            if j % 2 == 0:
                voice(a, beat + dt, 1.1, m - 12, 0.09, -0.24)
    return a, b, drums


def filter_bus(signal, cutoff):
    """Smooth the spectrum over overlapping Hann windows with a moving cutoff."""
    size = 2048
    hop = size // 2
    freqs = np.fft.rfftfreq(size, 1 / RATE)
    out = np.zeros_like(signal)
    pad = np.pad(signal, ((hop, size), (0, 0)))
    win = np.hanning(size + 1)[:-1, None]
    for i in range(0, len(signal) + hop, hop):
        h = 1 / (1 + (freqs / cutoff[min(i, len(signal) - 1)]) ** 4)
        spectrum = np.fft.rfft(pad[i : i + size] * win, axis=0)
        y = np.fft.irfft(spectrum * h[:, None], axis=0)
        lo, hi = max(0, i - hop), min(len(signal), i + hop)
        out[lo:hi] += y[lo - i + hop : hi - i + hop]
    return out


def mix(path, frames, fps, tracks=None):
    n = round(len(frames) * RATE / fps)
    t = np.arange(n) / RATE
    route, blend, cutoff, live = [
        np.interp(t * fps, np.arange(len(v)), v) for v in automation(frames)
    ]
    a, b, drums = records(n)
    if tracks:
        a, b = [loop(f, n) for f in tracks]
    else:
        # A cue tap lets the newly seated channel be heard before raising the fader.
        blend = 0.1 * route + 0.9 * blend
    bus = np.cos(blend[:, None] * np.pi / 2) * a + np.sin(blend[:, None] * np.pi / 2) * b
    result = filter_bus(bus, cutoff)
    if not tracks:
        result += drums * live[:, None]
    result *= (0.68 + 0.32 * live)[:, None]
    result *= np.clip(np.minimum(t / 0.12, (t[-1] - t) / 0.85), 0, 1)[:, None]
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", "NONE"))
        wav.writeframes((np.tanh(1.69 * result) * 30000).astype("<i2").tobytes())


if __name__ == "__main__":
    import argparse

    from taku_live.console_score import load_take

    p = argparse.ArgumentParser()
    p.add_argument("take", type=Path)
    p.add_argument("wave", type=Path)
    p.add_argument("--tracks", nargs=2, type=Path)
    args = p.parse_args()
    frames = load_take(args.take)["frames"]
    mix(args.wave, frames + frames[-1:] * 150, 30, args.tracks)
