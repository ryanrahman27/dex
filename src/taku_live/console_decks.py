"""Local performance desk for replay, manual set lists and Astra on Isaac Sim."""

import json
import os
import secrets
import subprocess
import threading
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from .console_booth import ROOT, arguments, command, execute, protect_session
from .console_mix import RATE, edit_timeline, measures, transport
from .console_performance import DEFAULT_BPM, DEMO, local, plan, validate
from .console_score import load_take

FILES = ROOT / "benchmarks/performance"
WORKER = "experiments/isaac/performance_worker.py"


def render(video, dest, frames, bpm, pair=None):
    from imageio_ffmpeg import get_ffmpeg_exe

    from experiments.isaac.performance_sound import mix

    songs = [s[0] for s in pair] if pair else None
    offsets = [s[2] for s in pair] if pair else [0.0, 0.0]
    wav = dest.with_suffix(".wav")
    mix(wav, edit_timeline(frames, bpm), bpm, songs, offsets)
    if video is None:
        return
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-i",
            wav,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
        timeout=160,
    )


def wave_track(data, bpm=None):
    from experiments.isaac.performance_sound import grid

    with wave.open(BytesIO(data), "rb") as src:
        if (
            src.getsampwidth() != 2
            or src.getnchannels() not in (1, 2)
            or src.getframerate() != RATE
        ):
            raise ValueError("Use 48 kHz mono or stereo PCM16 WAV")
        n = src.getnframes()
        if not 8 * RATE <= n <= 600 * RATE:
            raise ValueError("Use 8 seconds to 10 minutes of music")
        x = (
            np.frombuffer(src.readframes(n), "<i2")
            .reshape(n, src.getnchannels())
            .astype(np.float32)
            / 32768
        )
    x = np.broadcast_to(x, (n, 2))
    return x, *grid(x, bpm)


class Take(BaseModel):
    goal: str = Field(default="", max_length=360)
    moves: list[dict] | None = Field(default=None, max_length=20)


def app_for(cmd=None, client=None, pair=None):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    token = secrets.token_hex(24)
    protect_session(app, token)
    videos = {
        "set": ROOT / "docs/media/taku-decks.mp4",
        "trial": ROOT / "docs/media/taku-compare.mp4",
    }
    recordings = {}
    songs = list(pair) if pair else [None, None]
    lock = threading.Lock()
    state = {
        "connected": bool(cmd),
        "astra": bool(client),
        "busy": False,
        "phase": "Ready" if cmd else "Replay mode",
        "goal": DEMO,
        "video": "set",
        "moves": json.loads((FILES / "plan.json").read_text())["moves"],
        "score": json.loads((FILES / "tuned/score.json").read_text()),
    }

    def update(**data):
        with lock:
            state.update(data)

    @app.get("/")
    def page():
        html = Path(__file__).with_name("decks.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("SESSION_TOKEN", token))

    @app.get("/media/{key}")
    def media(key: str):
        if key not in videos:
            raise HTTPException(404)
        return FileResponse(videos[key], media_type="video/mp4")

    @app.get("/state")
    def status():
        with lock:
            return {
                **state,
                "bpm": [s[1] if s else DEFAULT_BPM[i] for i, s in enumerate(songs)],
                "loaded": [s is not None for s in songs],
            }

    @app.get("/audio/{key}")
    def audio(key: str):
        if key not in recordings:
            raise HTTPException(404)
        return FileResponse(recordings[key], media_type="audio/wav")

    @app.post("/tracks/reset")
    def clear():
        with lock:
            if state["busy"]:
                raise HTTPException(409)
            songs[:] = [None, None]
        return {"ok": True}

    @app.post("/tracks/{deck}")
    async def upload(deck: str, request: Request, bpm: float | None = None):
        if deck not in ("A", "B"):
            raise HTTPException(400)
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 120_000_000:
                raise HTTPException(413, "Use a smaller WAV file")
            raw.extend(chunk)
        try:
            track = wave_track(raw, bpm)
        except (ValueError, EOFError, wave.Error, OverflowError) as exc:
            raise HTTPException(
                422,
                "Use a 48 kHz PCM16 WAV with a clear beat, at least eight seconds long. Check the BPM.",
            ) from exc
        with lock:
            if state["busy"]:
                raise HTTPException(409)
            songs["AB".index(deck)] = track
        return {"bpm": track[1]}

    def perform(take, tracks, bpm):
        try:
            if cmd:
                if take.moves is not None:
                    doc = local(take.moves, bpm)
                else:
                    try:
                        doc = plan(client, take.goal, (FILES / "survey.jpg").read_bytes(), bpm)
                    except (OpenAIError, ValueError):
                        update(
                            phase="Astra could not plan this set. Check the request and API access."
                        )
                        return
            else:
                doc = local(bpm=bpm)
            update(
                moves=doc["moves"],
                phase="Connecting to Isaac" if cmd else "Reusing the recorded controls",
            )
            folder = ROOT / "runs/dj" / secrets.token_hex(10)
            folder.mkdir(parents=True)
            frames = []
            if cmd:
                (folder / "plan.json").write_text(json.dumps(doc, indent=2))
                video = folder / "motion.mp4"
                if not execute(cmd, doc, video, update, sensors=frames):
                    update(phase="Incomplete set. Review the measured actions.")
                    return
                (folder / "inputs.json").write_text(json.dumps(frames))
            else:
                video = None
                frames = load_take(FILES / "tuned")["frames"]
                replay = json.loads((FILES / "tuned/score.json").read_text())
                replay["audio"] = measures(transport(frames, bpm))
                update(score=replay)
            update(phase="Mixing the tracks on this computer")
            dest = folder / "set.mp4"
            render(video, dest, frames, bpm, tracks)
            recordings[folder.name] = dest.with_suffix(".wav")
            if cmd:
                videos[folder.name] = dest
            update(
                video=folder.name if cmd else "set",
                audio=folder.name,
                phase="Ready to play" if cmd else "Remix ready in the audio player",
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, KeyError):
            update(phase="Set failed. Check the worker logs and audio format.")
        finally:
            update(busy=False)

    @app.post("/take", status_code=202)
    def submit(take: Take):
        if take.moves is not None:
            try:
                validate(take.moves)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        if not cmd and (take.moves is not None or take.goal):
            raise HTTPException(403, "Replay only")
        if cmd and take.moves is None and (not client or not take.goal.strip()):
            raise HTTPException(422, "Use a score or enable Astra")
        with lock:
            if state["busy"]:
                raise HTTPException(409, "A set is in progress")
            if sum(s is None for s in songs) == 1:
                raise HTTPException(422, "Load both tracks or restore the originals")
            tracks = list(songs) if songs[0] is not None else None
            bpm = [s[1] for s in songs] if tracks else list(DEFAULT_BPM)
            state.update(
                busy=True, phase="Planning the performance", score=None, job=None, moves=[]
            )
        threading.Thread(target=perform, args=(take, tracks, bpm), daemon=True).start()
        return {"accepted": True}

    return app


if __name__ == "__main__":
    from getpass import getpass

    import uvicorn

    parser = arguments()
    parser.set_defaults(port=8792)
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--tracks", type=Path, nargs=2)
    parser.add_argument("--bpms", type=float, nargs=2)
    args = parser.parse_args()
    cmd = command(args, WORKER)
    pair = None
    if args.tracks:
        from experiments.isaac.performance_sound import decode, grid

        pair = []
        for i, f in enumerate(args.tracks):
            samples = decode(f)
            pair.append((samples, *grid(samples, args.bpms[i] if args.bpms else None)))
    client = None
    if cmd and not args.manual:
        from openai import OpenAI

        key = (
            os.getenv("OPENAI_API_KEY", "").strip()
            or getpass("OpenAI API key (hidden for this session) ").strip()
        )
        if not key:
            raise SystemExit("Enter a key or use --manual")
        client = OpenAI(
            api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=90
        )
        del key
    uvicorn.run(app_for(cmd, client, pair), host="127.0.0.1", port=args.port, access_log=False)
