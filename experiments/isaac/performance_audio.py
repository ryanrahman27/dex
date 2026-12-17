"""Evaluate measured physical input, then produce a stereo performance."""

import json

from taku_live.console_mix import assess, measures, transport


def evaluate(episode, out, tracks=None):
    from performance_sound import decode, grid, mix

    result = assess(episode)
    bpm = episode["performance"]["bpm"]
    frames = episode["frames"]
    rows = transport(frames, bpm)
    result["audio"] = measures(rows)
    (out / "transport.json").write_text(json.dumps(rows))
    if tracks or bpm == [120, 128]:
        sources = [decode(p) for p in tracks] if tracks else None
        offsets = [grid(s, b)[1] for s, b in zip(sources, bpm)] if tracks else (0, 0)
        mix(out / "mix.wav", transport(frames + frames[-1:] * 150, bpm), bpm, sources, offsets)
    return result
