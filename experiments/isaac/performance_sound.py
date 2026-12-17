"""Deck playback, beat-grid analysis and stereo rendering from recorded input signals."""

import shutil
import subprocess
import wave

import numpy as np

if __package__:
    from .music import filter_bus, records
else:
    from music import filter_bus, records

from taku_live.console_mix import RATE, TICK


def decode(path):
    """Decode the first ten minutes locally. Treat each input as one audio stream."""
    exe = shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    raw = subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path.resolve()),
            "-map",
            "0:a:0",
            "-t",
            "600",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=100,
    ).stdout
    if len(raw) < RATE * 4:
        raise ValueError("Track is shorter than one second")
    return np.frombuffer(raw, "<i2").reshape(-1, 2).astype(np.float32) / 32768


def grid(samples, bpm=None):
    """Estimate a constant beat period and pulse phase from spectral onsets."""
    mono = np.mean(samples[: RATE * 60], axis=1)
    if len(mono) < RATE * 8 or np.std(mono) < 1e-5:
        raise ValueError("Use at least 8 seconds of music")
    hop = 480
    windows = np.lib.stride_tricks.sliding_window_view(mono, 2048)[::hop]
    power = np.abs(np.fft.rfft(windows * np.hanning(2048), axis=1))[:, :360]
    flux = np.maximum(0, np.diff(np.log1p(5 * power), axis=0)).sum(1)
    flux = np.maximum(0, flux - np.percentile(flux, 65))
    if flux.sum() < 0.001:
        raise ValueError("No clear beat")
    if bpm is None:
        # Compare periodic onset energy with a weak prior against half/double tempo.
        ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
        rates = np.arange(75.0, 176.0, 0.1)
        lag = 6000.0 / rates
        scores = sum(np.interp(lag * k, np.arange(len(ac)), ac) / k**0.4 for k in range(1, 9))
        scores *= 1 - 0.15 * ((rates - 122.0) / 55.0) ** 2
        bpm = round(float(rates[scores.argmax()]), 1)
        if abs(round(bpm) - bpm) < 0.21:
            bpm = round(bpm)
    if not 60 <= bpm <= 190:
        raise ValueError("Tempo outside 60..190 BPM")
    time = (np.arange(len(flux)) * hop + 1024 + hop * 0.5) / RATE
    angle = -np.angle(flux @ np.exp(-2j * np.pi * time * bpm / 60))
    seconds = angle / (2 * np.pi) * 60 / bpm
    if seconds < -0.024:
        seconds += 60 / bpm
    return float(bpm), max(0.0, float(seconds))


def originals():
    # Two distinct 32-beat arrangements. B is a semitone higher at native speed.
    a, _, drums = records(16 * RATE)
    first = (a + 0.52 * drums).astype(np.float32)
    _, b, drums = records(15 * RATE, 128, 1)
    return [first, (b + 0.92 * drums).astype(np.float32)]


def render_channel(samples, rows, side, tempo, origin=0):
    source = np.asarray(samples)
    if source.ndim != 2 or source.shape[1] != 2 or not len(source):
        raise ValueError("Invalid stereo source")
    n = len(rows) * TICK
    audio = np.zeros((n, 2), dtype=np.float32)
    phase = np.arange(TICK) / TICK
    last = None
    for i, row in enumerate(rows):
        d = row[side]
        a, b = (origin + np.array([d["start"], d["end"]]) * 60 / tempo) * RATE
        cursor = a + phase * (b - a)
        idx = np.floor(cursor).astype(np.int64)
        mix = (cursor - idx)[:, None]
        y = source[idx % len(source)] * (1 - mix) + source[(idx + 1) % len(source)] * mix
        if not (d["playing"] or d["scratch"]):
            y.fill(0.0)
        if last is not None and (abs(a - last) > 1 or d["playing"] != rows[i - 1][side]["playing"]):
            # Suppress clicks on cue jumps, slip return, sync and transport changes.
            ramp = np.linspace(0.0, 1.0, 144)[:, None]
            audio[i * TICK - 144 : i * TICK] *= 1 - ramp
            y[:144] *= ramp
        audio[i * TICK : (i + 1) * TICK] = y
        last = b

    def curve(key):
        return np.interp(np.arange(n) / TICK, np.arange(len(rows)), [r[side][key] for r in rows])

    filters = curve("filter") / 65
    if filters.min() < -0.01:
        low = filter_bus(audio, 20000 * 2 ** (7 * np.minimum(filters, 0)))
        audio = np.where((filters < 0)[:, None], low, audio)
    if filters.max() > 0.01:
        high = audio - filter_bus(audio, 30 * 2 ** (6 * np.maximum(filters, 0)))
        audio = np.where((filters > 0)[:, None], high, audio)
    if any(r[side]["echo"] for r in rows):
        dry = audio * curve("echo")[:, None]
        for i, row in enumerate(rows):
            delay = round(0.75 * RATE * 60 / row[side]["bpm"])
            for k in range(1, 5):
                start = i * TICK + delay * k
                if start >= n:
                    break
                audio[start : start + TICK] += dry[
                    i * TICK : i * TICK + min(TICK, n - start), :: (-1 if k % 2 else 1)
                ] * (0.49**k)
    return audio


def mix(dest, rows, bpm, tracks=None, offsets=(0.0, 0.0)):
    if tracks is None:
        if list(bpm) != [120, 128]:
            raise ValueError("Provide both requested tracks")
        tracks = originals()
    if len(tracks) != 2:
        raise ValueError("Supply exactly two tracks")
    n = len(rows) * TICK
    wave_out = np.zeros((n, 2))
    blend = np.interp(np.arange(n) / TICK, np.arange(len(rows)), [r["cross"] for r in rows])
    for i, side in enumerate(("A", "B")):
        signal = render_channel(tracks[i], rows, side, bpm[i], offsets[i])
        weight = np.cos(blend * np.pi / 2) if not i else np.sin(blend * np.pi / 2)
        wave_out += signal * weight[:, None]
    t = np.arange(n) / RATE
    wave_out *= np.clip(np.minimum(t / 0.035, (t[-1] - t) / 0.75), 0.0, 1.0)[:, None]
    with wave.open(str(dest), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", "NONE"))
        f.writeframes((np.tanh(wave_out * 1.27) * 30000).astype("<i2").tobytes())
