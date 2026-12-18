"""Rebuild the paired-filter recording on CPU, or rehearse the requests in Isaac."""

import hashlib
import json
import subprocess
import threading
import wave
from pathlib import Path

from experiments.isaac.duet_audio import CUE_B, practice_pair, reference_pair
from experiments.isaac.duet_benchmark import measure, reproduce
from experiments.isaac.film_motion import read_rows
from taku_live.console_booth import ROOT, arguments, command
from taku_live.console_live import WORKER
from taku_live.console_radio import RATE
from taku_live.console_score import load_take

TAKE = ROOT / "benchmarks" / "bass-swap"
MOVIE = ROOT / "docs" / "media" / "bass-swap.mp4"


def rebuild(out, sources, movie=True):
    """Keep every recorded motion and event time. Only replace the soundtrack."""
    rows = read_rows(TAKE)
    ep = load_take(TAKE)
    stats = measure(rows, ep)
    pcm = b"".join(reproduce(rows, ep, sources, cue_b=CUE_B))
    digest = hashlib.sha256(pcm).hexdigest()
    reference = json.loads((TAKE / "audit.json").read_text())["pcm_sha256"]
    with wave.open(str(out / "master.wav"), "wb") as audio:
        audio.setparams((2, 2, RATE, 0, "NONE", "NONE"))
        audio.writeframes(pcm)
    result = {
        "recording_seconds": stats["seconds"],
        "mechanism_checks": len(stats["mechanisms"]),
        "paired_filter_ticks": stats["paired_filter_ticks"],
        "pcm_sha256": digest,
        "matches_original_audio": digest == reference,
    }
    (out / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
    if movie:
        from imageio_ffmpeg import get_ffmpeg_exe

        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-v",
                "error",
                "-nostdin",
                "-n",
                "-i",
                str(MOVIE),
                "-i",
                str(out / "master.wav"),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "224k",
                "-movflags",
                "+faststart",
                str(out / "mix.mp4"),
            ],
            check=True,
        )
    return result


def rehearse(cmd, out, sources):
    """Replay the *requests* on a fresh scene. Motion and timing must be generated again."""
    from taku_live.console_session import perform

    log = json.loads((TAKE / "report.json").read_text())
    moves = [row["move"] for row in log["completed"]]

    def show(packet):
        if "pcm" not in packet or round(packet["meters"]["t"] * 20) % 100 == 0:
            print(packet["stage"], packet.get("skill", ""), flush=True)

    perform(
        cmd,
        sources,
        out,
        show,
        threading.Event(),
        manual=moves,
        seed=log["seed"],
        reactive=True,
        sensory=True,
        phrase_aware=True,
        bass_swap=True,
        cue_b=CUE_B,
        tail=36,
    )
    report = json.loads((out / "report.json").read_text())
    if report["result"] != "Set complete" or [c["move"] for c in report["completed"]] != moves:
        raise RuntimeError(f"Incomplete rehearsal. Inspect {out / 'report.json'}")
    print("Isaac job", report["job"])


def main():
    parser = arguments()
    parser.description = __doc__
    parser.add_argument("--out", type=Path, required=True, help="New local output directory")
    parser.add_argument(
        "--tracks",
        nargs=2,
        type=Path,
        metavar=("A", "B"),
        help="Original radio edits. Applies the specific drum extension to B.",
    )
    args = parser.parse_args()
    cmd = command(args, WORKER)
    if args.out.exists():
        parser.error("Use a new output directory")
    sources = reference_pair(args.tracks) if args.tracks else practice_pair()
    args.out.mkdir(parents=True)
    if cmd:
        rehearse(cmd, args.out, sources)
    else:
        print(json.dumps(rebuild(args.out, sources), indent=2))
        print("Replay", args.out / "mix.mp4")


if __name__ == "__main__":
    main()
