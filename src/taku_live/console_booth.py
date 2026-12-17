"""Loopback-only prompt desk. The API key stays in the local process."""

import argparse
import base64
import json
import os
import re
import secrets
import subprocess
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from .console_plan import generate, validate_receipt

ROOT = Path(__file__).resolve().parents[2]
PHOTO = ROOT / "benchmarks/booth/plan.jpg"
WORKER = "experiments/isaac/booth_worker.py"


def command(args, worker=WORKER):
    if args.isaac_python:
        # Preserve the venv symlink so Python loads the Isaac packages.
        return [str(args.isaac_python.absolute()), worker]
    if not args.vm:
        return None
    if not re.fullmatch(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.vm):
        raise ValueError("Use an SSH host alias or user@host")
    if not all(re.fullmatch(r"/[a-zA-Z0-9_./-]+", s) for s in (args.remote_root, args.remote_env)):
        raise ValueError("Use absolute POSIX paths without spaces")
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
    ]
    if args.port_ssh:
        cmd += ["-p", str(args.port_ssh)]
    if args.control_path:
        cmd += ["-S", args.control_path]
    return [
        *cmd,
        args.vm,
        f"cd {args.remote_root} && . {args.remote_env} && PYTHONPATH=src python {worker}",
    ]


def execute(cmd, receipt, video, update, *, sensors=None):
    if sensors is None:
        validate_receipt(receipt, receipt["plan"])
    else:
        from .console_performance import receipt_ok

        receipt_ok(receipt)
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    env["PYTHONPATH"] = str(ROOT / "src")
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    done = False
    with (
        video.open("wb") as dest,
        subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            cwd=ROOT,
        ) as proc,
    ):
        try:
            proc.stdin.write(json.dumps(receipt).encode() + b"\n")
            proc.stdin.close()
            while line := proc.stdout.readline(150000):
                msg = json.loads(line)
                if "video" in msg:
                    if dest.tell() > 128 * 1024 * 1024:
                        raise ValueError("Video too large")
                    dest.write(base64.b64decode(msg["video"], validate=True))
                elif "sensors" in msg and sensors is not None:
                    if len(sensors) + len(msg["sensors"]) > 6500:
                        raise ValueError("Oversized recording")
                    sensors.extend({"score": s} for s in msg["sensors"])
                elif msg.get("complete"):
                    done = True
                else:
                    update(**{k: v for k, v in msg.items() if k in ("job", "phase", "score")})
        except Exception:
            proc.kill()
            raise
        if proc.wait() or (done and dest.tell() == 0):
            raise RuntimeError("Worker error")
    return done


def protect_session(app, token):
    @app.middleware("http")
    async def protect(request: Request, call_next):
        from fastapi.responses import PlainTextResponse

        host = request.headers.get("host", "")
        if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?", host):
            return PlainTextResponse("Loopback only", status_code=403)
        if request.method == "POST" and (
            request.headers.get("origin") != "http://" + host
            or request.headers.get("x-booth") != token
        ):
            return PlainTextResponse("Invalid origin", status_code=403)
        res = await call_next(request)
        res.headers["Cache-Control"] = "no-store"
        res.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'unsafe-inline'; "
            f"script-src 'nonce-{token}'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        return res


class Prompt(BaseModel):
    goal: str = Field(min_length=3, max_length=240)


def app_for(cmd=None, client=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = secrets.token_hex(24)
    files = {
        "set": ROOT / "docs/media/taku-astra.mp4",
        "trial": ROOT / "docs/media/taku-compare.mp4",
    }
    lock = threading.Lock()
    state = {"live": bool(cmd), "busy": False, "phase": "Ready" if cmd else "Replay mode"}

    def update(**items):
        with lock:
            state.update(items)

    protect_session(app, token)

    @app.get("/")
    def home():
        html = Path(__file__).with_name("booth.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("BOOTH_TOKEN", token))

    @app.get("/media/{name}")
    def media(name: str):
        path = files.get(name)
        if not path or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/state")
    def progress():
        with lock:
            return state.copy()

    def work(goal):
        try:
            receipt = {}
            try:
                plan = generate(
                    client, "gpt-6.3-astra", goal, PHOTO.read_bytes(), receipt=receipt, booth=True
                )
            except ValueError:
                update(phase="Unsupported take. Check targets and use each control once.")
                return
            except OpenAIError:
                update(phase="Astra request failed. Check API access and connectivity.")
                return
            update(plan=plan, phase="Connecting to Isaac Sim")
            dest = ROOT / "runs/dj"
            dest.mkdir(parents=True, exist_ok=True)
            uid = secrets.token_hex(10)
            video = dest / (uid + ".mp4")
            (dest / (uid + ".json")).write_text(json.dumps(receipt, indent=2))
            if execute(cmd, receipt, video, update):
                files[uid] = video
                update(video=uid, phase="Your mix is ready")
            else:
                update(phase="Task incomplete. See the measured checks below.")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            update(phase="Worker unavailable. Check SSH, the Isaac environment and job logs.")
        finally:
            update(busy=False)

    @app.post("/take", status_code=202)
    def take(p: Prompt):
        if not cmd:
            raise HTTPException(403, "Replay only")
        if len(p.goal.strip()) < 3:
            raise HTTPException(422)
        with lock:
            if state["busy"]:
                raise HTTPException(409)
            state.update(
                busy=True, phase="Astra is planning", score=None, plan=None, video=None, job=None
            )
        threading.Thread(target=work, args=(p.goal.strip(),), daemon=True).start()
        return {"accepted": True}

    return app


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vm", help="SSH alias or user@host")
    mode.add_argument("--isaac-python", type=Path, help="Local Isaac Sim Python executable")
    parser.add_argument("--remote-root", default="/workspace/taku-live")
    parser.add_argument("--remote-env", default="/workspace/taku-runtime/isaac-env.sh")
    parser.add_argument("--control-path")
    parser.add_argument("--port-ssh", type=int)
    parser.add_argument("--port", type=int, default=8790)
    return parser


def options():
    return arguments().parse_args()


if __name__ == "__main__":
    from getpass import getpass

    import uvicorn

    args = options()
    cmd = command(args)
    client = None
    if cmd:
        from openai import OpenAI

        key = (
            os.getenv("OPENAI_API_KEY", "").strip()
            or getpass("OpenAI API key (hidden, this session only) ").strip()
        )
        if not key:
            raise SystemExit("Missing API key")
        client = OpenAI(
            api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=90
        )
        del key
    uvicorn.run(app_for(cmd, client), host="127.0.0.1", port=args.port, access_log=False)
