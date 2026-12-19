"""Open practice pair and optional local preparation of the original radio edits."""

import subprocess

import numpy as np

from dex.console_radio import RATE

CUE_B = 8.388
# The same opening downbeat after all eight four-second extension blocks.
# The preceding drums are available for analysis but never play on the master.
SHORT_INTRO_CUE_B = 32.388


def extended_intro(b):
    """The performance used this specific 32 s drum extension before loading B."""
    start, bar, fade = round(0.354 * RATE), 4 * RATE, round(0.027 * RATE)
    if len(b) < start + 3 * bar:
        raise ValueError("The intro edit requires the first 12.354 seconds of deck B")
    out = np.empty((len(b) + 8 * bar, 2), dtype=np.float32)
    out[:start] = b[:start]
    alpha = np.linspace(0, 1, fade)[:, None]
    for i in range(9):
        src = start + (i % 2) * 2 * bar
        dest = start + i * bar
        size = bar if i < 8 else len(b) - src
        out[dest : dest + size] = b[src : src + size]
        if i:
            out[dest - fade : dest] = (
                out[dest - fade : dest] * (1 - alpha) + b[src - fade : src] * alpha
            )
    return out


def reference_pair(paths):
    """Use the bundled FFmpeg float decoder. The ordinary dashboard uses PCM16."""
    from imageio_ffmpeg import get_ffmpeg_exe

    def read(path):
        raw = subprocess.check_output(
            [
                get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(path.resolve()),
                "-vn",
                "-map",
                "0:a:0",
                "-t",
                "600",
                "-ar",
                str(RATE),
                "-ac",
                "2",
                "-f",
                "f32le",
                "-",
            ],
            timeout=100,
        )
        return np.frombuffer(raw, "<f4").reshape(-1, 2)

    return [read(paths[0]), extended_intro(read(paths[1]))]


def practice_pair():
    """Two original 120 BPM grooves. All sounds are synthesized here, with no samples."""
    return [_groove(0), _groove(1)]


def _groove(deck):
    rng = np.random.default_rng(461 + deck)
    beat = RATE // 2
    audio = np.zeros((128 * RATE, 2), dtype=np.float32)
    # Match the two beat origins of the reference performance.
    origin = round((0.055, 0.390)[deck] * RATE)
    t = np.arange(beat) / RATE
    tau = 2 * np.pi

    def hit(at, signal, pan=0.0):
        i = origin + round(at * beat)
        n = min(len(signal), len(audio) - i)
        if n > 0:
            audio[i : i + n, 0] += (1 - pan) * signal[:n]
            audio[i : i + n, 1] += (1 + pan) * signal[:n]

    def note(at, midi, level, length, pan=0.0):
        x = t[: round(length * beat)]
        phase = tau * 440 * 2 ** ((midi - 69) / 12) * x
        env = (1 - np.exp(-600 * x)) * np.exp(-6 * x / length) * np.minimum(1, (x[-1] - x) * 250)
        hit(
            at,
            level * env * (np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)),
            pan,
        )

    kick = (
        0.79 * np.sin(tau * ((54 - 5 * deck) * t + 2.7 * (1 - np.exp(-56 * t)))) * np.exp(-10 * t)
    )
    for b in range(256):
        hit(b, kick)
        if b % 2:
            clap = np.diff(rng.normal(size=7201)) * np.exp(-32 * t[:7200])
            hit(b + 0.012, 0.073 * clap, 0.16 if deck else -0.16)
        for j in range(1, 4):
            hat = np.diff(rng.normal(size=4801)) * np.exp(-(48 if j == 2 else 105) * t[:4800])
            hit(b + j / 4 + 0.026 * (j % 2), (0.035 if j == 2 else 0.016) * hat, 0.24 * (-1) ** j)
        if b % 4 in (0, 3):
            hit(
                b + 0.763,
                0.17
                * np.sin(tau * (166 + deck * 51) * t + 1.1 * (1 - np.exp(-60 * t)))
                * np.exp(-18 * t),
                -0.3,
            )
        root = (33, 36, 31, 38)[(b // 8) % 4] if not deck else 33
        note(b + 0.49, root, 0.36, 0.5)
        if (b + deck) % 4 == 2:
            note(b + 0.77, root + 12, 0.14, 0.21)
        # Keep the second intro sparse, then bring in a second plucked motif.
        if deck and b < 72:
            continue
        melody = (69, 72, 76, 74, 72, 67, 64, 67) if not deck else (76, 81, 79, 76, 72, 74, 71, 67)
        if b % 8 not in (3, 7):
            tone = melody[(b // 2) % len(melody)]
            note(b + 0.25, tone, 0.16, 0.74, 0.21)
            note(b + 0.625, tone, 0.065, 0.7, -0.38)
            if b % 2:
                note(b + 0.78, tone - 12, 0.1, 0.55, -0.15)
        if b % 4 == 0:
            for j, n in enumerate((57, 60, 64, 67)):
                note(b + 0.125, n, 0.076, 1.0, (j - 1.5) * 0.17)
    return audio
