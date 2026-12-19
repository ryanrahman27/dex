"""Browser monitor for the live listening controller and recorded sessions."""

import base64
import gzip
import html as markup
import json
import os
import queue
import secrets
import threading
import time
import wave
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .console_booth import ROOT, arguments, command, protect_session
from .console_conductor import DEFAULT, INTRO, INTRO_GOAL
from .console_desk import BUTTONS, Desk, Selection
from .console_radio import HZ, N
from .console_session import EAR_LIMIT, perform

WORKER = "experiments/isaac/listening_worker.py"
RECORDS = [ROOT / "assets" / "records" / (k + ".mp3") for k in ("USUAN1100240", "USUAN1500026")]


class RequestSet(BaseModel):
    goal: str = Field(default="", max_length=360)


def replay(folder, emit, stop):
    timeline = folder / "timeline.jsonl"
    with (
        (
            timeline.open() if timeline.exists() else gzip.open(folder / "timeline.jsonl.gz", "rt")
        ) as trace,
        wave.open(str(folder / "master.wav"), "rb") as audio,
    ):
        started = time.monotonic()
        for i, line in enumerate(trace):
            if stop.wait(max(0.0, started + i / HZ - time.monotonic())):
                break
            packet = json.loads(line)
            packet.pop("inputs", None)
            packet["pcm"] = base64.b64encode(audio.readframes(N)).decode()
            packet["stage"] = "Replay"
            emit(packet)
    emit({"finished": True, "stage": "Replay ended"})


def app_for(
    cmd=None,
    sources=None,
    client=None,
    limit=10,
    recording=None,
    seed=226,
    original=True,
    intro_cue=None,
    continuous=False,
    by_ear=False,
    reactive=False,
    sensory=False,
    phrase_aware=False,
    bass_swap=False,
    skydive=False,
):
    if skydive:
        if not cmd or client is not None or by_ear or continuous or recording is not None:
            raise ValueError("Desktop direction requires its own Isaac worker")
        reactive = sensory = phrase_aware = bass_swap = True
    if reactive and not (by_ear or skydive):
        raise ValueError("Reactive direction requires by-ear mode")
    continuous = continuous or by_ear
    if not cmd and recording is None:
        raise ValueError("Select an Isaac worker or recording")
    if continuous and client is None:
        raise ValueError("Continuous direction requires Astra")
    tail = 26 if intro_cue is not None else 4
    goal = DEFAULT if intro_cue is None else INTRO_GOAL
    if skydive:
        goal = ""
        # If the last gesture releases a cued drum loop, keep recording long
        # enough to hear the incoming song beyond the extended intro.
        tail = 36 if intro_cue is not None else 12
    if by_ear:
        goal = ""
        tail = 36 if bass_swap else 18
    elif continuous:
        tail = 10
        goal = "Make a smooth two-handed transition from A into B. Keep the beats aligned and the vocals apart. Choose the gestures and timing. Finish on B alone with its loop off."
    if not cmd and (recording / "report.json").is_file():
        report = json.loads((recording / "report.json").read_text())
        if report.get("by_ear"):
            goal = "Astra chose the music controls by ear."
        elif report.get("instruction"):
            goal = report["instruction"]
        elif [r["move"] for r in report.get("completed", [])] == INTRO:
            goal = INTRO_GOAL
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = secrets.token_hex(24)
    protect_session(app, token)
    guard = threading.Lock()
    current = []
    downloads = {}

    @app.get("/")
    def page():
        html = Path(__file__).with_name("live.html").read_text(encoding="utf-8")
        mode = "skydive" if skydive else "astra" if client else "manual" if cmd else "replay"
        controls = ""
        if skydive:
            controls = "".join(
                f'<button disabled data-skill="{key}">{title}</button>'
                for key, (title, _) in BUTTONS.items()
            )
        return HTMLResponse(
            html.replace("SESSION_TOKEN", token)
            .replace("SESSION_MODE", mode)
            .replace("SESSION_BUTTONS", controls)
            .replace("SESSION_LIMIT", str(limit))
            .replace("SESSION_CONTINUOUS", "true" if continuous else "false")
            .replace("SESSION_EAR", "true" if by_ear else "false")
            .replace("SESSION_REACTIVE", "true" if reactive else "false")
            .replace("SESSION_CREDIT", "true" if original else "false")
            .replace("SESSION_GOAL", markup.escape(goal))
        )

    @app.get("/audio/{name}")
    def audio(name: str):
        if name not in downloads:
            raise HTTPException(404)
        return FileResponse(downloads[name], media_type="audio/wav", filename="dex.wav")

    @app.post("/stop")
    def stop():
        session = current[:]
        if session:
            session[0][0].set()
        return {"ok": True}

    @app.post("/gesture")
    def gesture(selection: Selection):
        if not skydive:
            raise HTTPException(404)
        session = current[:]
        if session:
            live, desk = session[0]
            if not live.is_set() and desk.submit(selection):
                return {"ok": True}
        raise HTTPException(409, "Await the next available gesture")

    @app.post("/session")
    def start(take: RequestSet):
        if (client and not by_ear and not take.goal.strip()) or (
            (not client or by_ear) and take.goal
        ):
            raise HTTPException(422, "Check the session mode and prompt")
        if not guard.acquire(blocking=False):
            raise HTTPException(409, "A set is already playing")
        name = secrets.token_hex(12)
        folder = ROOT / "runs" / "radio" / name if cmd else recording
        live = threading.Event()
        desk = Desk() if skydive else None
        current[:] = [(live, desk)]
        packets = queue.Queue(maxsize=160)

        def emit(msg):
            if not live.is_set():
                try:
                    packets.put_nowait(msg)
                except queue.Full:
                    live.set()

        def run():
            try:
                if cmd:
                    perform(
                        cmd,
                        sources,
                        folder,
                        emit,
                        live,
                        client=client,
                        goal=take.goal,
                        limit=limit,
                        seed=seed,
                        manual=INTRO
                        if not skydive and client is None and intro_cue is not None
                        else None,
                        desk=desk,
                        continuous=continuous,
                        by_ear=by_ear,
                        reactive=reactive,
                        sensory=sensory,
                        phrase_aware=phrase_aware,
                        bass_swap=bass_swap,
                        demo_tracks=original,
                        cue_b=intro_cue,
                        tail=tail,
                    )
                else:
                    replay(folder, emit, live)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, wave.Error) as exc:
                emit(
                    {
                        "stage": "Session interrupted. Check the SSH connection, music and worker logs. "
                        + type(exc).__name__,
                        "finished": True,
                    }
                )
            finally:
                if desk is not None:
                    desk.close()
                current.clear()
                if not live.is_set():
                    try:
                        packets.put(None, timeout=0.2)
                    except queue.Full:
                        live.set()
                guard.release()

        def feed():
            try:
                while not live.is_set():
                    try:
                        item = packets.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    if item.get("finished") and (folder / "master.wav").exists():
                        downloads[name] = folder / "master.wav"
                        item["save"] = "/audio/" + name
                    yield json.dumps(item, separators=(",", ":")) + "\n"
            finally:
                live.set()

        threading.Thread(target=run, daemon=True).start()
        return StreamingResponse(
            feed(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
        )

    return app


def main():
    from getpass import getpass

    import uvicorn

    parser = arguments()
    parser.set_defaults(port=8794)
    director = parser.add_mutually_exclusive_group()
    director.add_argument("--astra", action="store_true")
    director.add_argument(
        "--skydive",
        action="store_true",
        help="Show desktop gesture controls with an Isaac worker, or present the recorded set locally",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Keep reviewing the next gesture with overlapping audio and time-stamped camera views during arm motion",
    )
    parser.add_argument(
        "--by-ear",
        action="store_true",
        help="Let Astra choose the mix from audio and controls with no brief or camera inputs",
    )
    parser.add_argument(
        "--reactive",
        action="store_true",
        help="Use fast two-arm motion and let Astra update continuous controls in flight",
    )
    parser.add_argument("--limit", type=int, default=10, help="Paid calls per set (default 10)")
    parser.add_argument("--seed", type=int, default=226)
    parser.add_argument("--replay", type=Path)
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--tracks", type=Path, nargs=2)
    audio.add_argument(
        "--practice-pair", action="store_true", help="Synthesize the two open demo tracks"
    )
    audio.add_argument(
        "--reference-pair",
        type=Path,
        nargs=2,
        metavar=("A", "B"),
        help="Use the original radio edits with the demo's 32-second extension on B",
    )
    parser.add_argument(
        "--short-intro",
        action="store_true",
        help="With --reference-pair, cue the original opening of Move and skip the extra drums",
    )
    parser.add_argument(
        "--intro-cue",
        type=float,
        help="Set B's cue in seconds. Only the local preset forces a loop and release.",
    )
    parser.add_argument(
        "--sensory",
        action="store_true",
        help="Use an RGB survey on a randomized deck and match from streaming headphone audio",
    )
    parser.add_argument(
        "--phrase-aware",
        action="store_true",
        help="Pre-listen locally to up to 48 seconds of B to anticipate the intro change",
    )
    parser.add_argument(
        "--bass-swap",
        action="store_true",
        help="Ask Astra to trade bass with a two-handed filter gesture during a matched blend",
    )
    args = parser.parse_args()
    if args.short_intro and not args.reference_pair:
        parser.error("--short-intro requires --reference-pair A B")
    if args.skydive:
        if args.replay or args.continuous or args.by_ear:
            parser.error("Use --skydive separately from --replay, --continuous and --by-ear")
        if not (args.vm or args.isaac_python):
            if any(
                (
                    args.tracks,
                    args.intro_cue is not None,
                    args.practice_pair,
                    args.reference_pair,
                    args.sensory,
                    args.reactive,
                    args.bass_swap,
                    args.phrase_aware,
                )
            ):
                parser.error("Changing music or controlling skills requires an Isaac worker")
            from .console_desk import screening

            uvicorn.run(screening(), host="127.0.0.1", port=args.port, access_log=False)
            return
        args.sensory = args.phrase_aware = args.bass_swap = args.reactive = True
        if not args.tracks and not args.reference_pair:
            args.practice_pair = True
    if args.bass_swap and not (args.skydive or (args.phrase_aware and args.by_ear and args.astra)):
        parser.error("--bass-swap requires --phrase-aware --by-ear --astra")
    if args.phrase_aware and not args.sensory:
        parser.error("--phrase-aware requires --sensory")
    if args.sensory and args.astra and not args.by_ear:
        parser.error("--sensory with --astra needs --by-ear")
    if args.reactive and not (args.by_ear or args.skydive):
        parser.error("--reactive requires --by-ear")
    if args.by_ear and not args.astra:
        parser.error("--by-ear requires --astra")
    cap = EAR_LIMIT if args.by_ear else 20
    if not 1 <= args.limit <= cap:
        parser.error(f"--limit must be between 1 and {cap}")
    if args.continuous and not args.astra:
        parser.error("--continuous requires --astra")
    cmd = command(args, WORKER)
    if not cmd and not args.replay:
        args.replay = ROOT / "benchmarks" / "duet"
    if bool(cmd) == bool(args.replay) or (args.astra and not cmd):
        parser.error("Use --vm HOST, --isaac-python PATH or --replay SESSION_DIR")
    special = args.practice_pair or args.reference_pair is not None
    if special and (not args.bass_swap or args.intro_cue is not None):
        parser.error("Demo pairs require --bass-swap and set their own B cue")
    if not cmd and (args.tracks or special or args.intro_cue is not None):
        parser.error("Track and cue options require an Isaac worker")
    sources = client = None
    if cmd and special:
        from experiments.isaac.duet_audio import (
            CUE_B,
            SHORT_INTRO_CUE_B,
            practice_pair,
            reference_pair,
        )

        sources = practice_pair() if args.practice_pair else reference_pair(args.reference_pair)
        args.intro_cue = SHORT_INTRO_CUE_B if args.short_intro else CUE_B
    elif cmd:
        from experiments.isaac.performance_sound import decode

        tracks = args.tracks or RECORDS
        if not all(t.is_file() for t in tracks):
            parser.error("Run python scripts/fetch_records.py or pass --tracks A B")
        sources = [decode(p) for p in tracks]
        if args.intro_cue is not None and not 6 <= args.intro_cue < len(sources[1]) / 48000:
            parser.error("Choose a time in B with at least six seconds of pre-roll")
    if args.astra:
        from openai import OpenAI

        if args.sensory:
            inputs = "mix and cue audio, estimated playback and gesture history"
        elif args.by_ear:
            inputs = "mix and cue audio and control state"
        else:
            inputs = "music excerpts, camera images and the goal"
        print(f"Each set can send up to {args.limit} paid requests with {inputs} to OpenAI.")
        key = (
            os.getenv("OPENAI_API_KEY", "").strip()
            or getpass("OpenAI API key (session only) ").strip()
        )
        if not key:
            raise SystemExit("No key entered")
        client = OpenAI(
            api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=45
        )
        del key
    uvicorn.run(
        app_for(
            cmd,
            sources,
            client,
            args.limit,
            args.replay,
            args.seed,
            not args.tracks
            and not special
            and (
                cmd is not None
                or args.replay.resolve()
                in (ROOT / "benchmarks" / "listening", ROOT / "benchmarks" / "duet")
            ),
            args.intro_cue,
            args.continuous,
            args.by_ear,
            args.reactive,
            args.sensory,
            args.phrase_aware,
            args.bass_swap,
            args.skydive,
        ),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
