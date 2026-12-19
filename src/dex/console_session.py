"""Coordinate a single robot, a wall-clock audio stream and an asynchronous conductor."""

import base64
import json
import os
import queue
import subprocess
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from openai import APIConnectionError, OpenAIError

from .console_conductor import MANUAL, decide, decide_by_ear, valid
from .console_desk import choices, headphone_meters
from .console_radio import HZ, RATE, Radio, monitor
from .console_revisions import ADJUSTABLE

EAR_INTERVAL = 1.5
EAR_LIMIT = 96


def connection_delay(decisions):
    """Back off on consecutive failures. A successful listen resets the streak."""
    streak = 0
    for turn in reversed(decisions):
        if turn.get("error") != "APIConnectionError":
            break
        streak += 1
    return (0, 0.35, 0.75, 1.5)[streak] if streak <= 3 else None


def ready_for_swap(pilot, past):
    requests = {m["control"]: m["value"] for m in past}
    return (
        pilot.matched
        and pilot.follower == "B"
        and 40 <= requests.get("cross", 0) <= 60
        and 20 <= requests.get("filterB", 0) <= 30
        and "bassSwap" not in requests
    )


def ear_state(mixer, active, planned, remaining, completed):
    """Keep music estimates, images, track metadata and prompts out of the request."""
    meters = mixer.status()
    return {
        "active": active,
        "proposed": planned,
        "remaining_calls": remaining,
        "completed": completed.copy(),
        "playing": meters["playing"],
        "loop": meters["loop"],
        "cross": meters["mix"],
        "echo": [deck.echo for deck in mixer.decks],
        "filter": [round(float(d.filter), 1) for d in mixer.decks],
        "pitch": [round((d.speed - 1) * 100, 2) for d in mixer.decks],
        "follower": mixer.follower if mixer.matched else None,
    }


@contextmanager
def remote(cmd, config):
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        cwd=Path(__file__).resolve().parents[2],
    ) as proc:
        inbox = queue.Queue(maxsize=512)

        def reader():
            try:
                while line := proc.stdout.readline(140000):
                    inbox.put(json.loads(line))
            except (ValueError, OSError):
                pass
            finally:
                inbox.put({"eof": True})

        def send(item):
            proc.stdin.write(json.dumps(item).encode() + b"\n")
            proc.stdin.flush()

        threading.Thread(target=reader, daemon=True).start()
        try:
            send(config)
            yield inbox, send
        finally:
            try:
                if proc.poll() is None:
                    send(None)
                    proc.stdin.close()
                    proc.wait(timeout=20)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    proc.kill()


def recent_views(history, start):
    """Keep the sweep of booth motion and the most recent wrist close-up."""
    scenes = [item for item in history if item[1] == "scene"]
    recent = [item for item in scenes if item[0] >= start] or scenes[-1:]
    if len(recent) > 4:
        recent = [recent[i] for i in np.linspace(0, len(recent) - 1, 4).round().astype(int)]
    wrist = [item for item in history if item[1] == "wrist"]
    return [(f"{name} at {tick / HZ:.2f}s", data) for tick, name, data in recent + wrist[-1:]]


def perform(
    cmd,
    sources,
    folder,
    emit,
    stop,
    *,
    client=None,
    goal="",
    manual=None,
    limit=10,
    seed=226,
    demo_tracks=False,
    cue_b=None,
    tail=4,
    continuous=False,
    by_ear=False,
    reactive=False,
    sensory=False,
    phrase_aware=False,
    bass_swap=False,
    desk=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    if bass_swap and not phrase_aware:
        raise ValueError("Paired filters require phrase-aware matching")
    if by_ear and (not continuous or goal):
        raise ValueError("By-ear direction requires continuous mode and an empty goal")
    if continuous and (client is None or manual is not None):
        raise ValueError("Continuous direction requires a live model and no manual sequence")
    if desk is not None:
        if client is not None or manual is not None or goal or not (sensory and bass_swap):
            raise ValueError("Desktop control requires a dedicated sensory session")
    elif client is None:
        manual = MANUAL if manual is None else manual
        if not 1 <= len(manual) <= 18:
            raise ValueError("Expected 1 to 18 gestures")
        for item in manual:
            if valid(item, bass_swap=bass_swap)["control"] in ("listen", "end"):
                raise ValueError("Expected a physical action")
    elif by_ear:
        if not 1 <= limit <= EAR_LIMIT:
            raise ValueError("Invalid by-ear request limit")
    elif not (1 <= limit <= 20 and 0 < len(goal.strip()) <= 360):
        raise ValueError("Invalid live request")
    started = time.monotonic()
    emit({"stage": "Listening to the cue channels"})
    if not 0 <= tail <= 45:
        raise ValueError("Choose up to 45 seconds of outro")
    mixer = Radio(sources, cue_b=cue_b, smooth_filters=bass_swap)
    if phrase_aware and not sensory:
        raise ValueError("Cue-aware matching requires sensory control")
    if sensory:
        from .console_headphones import Headphones, audition, validate_ear_state

        if client and not by_ear:
            raise ValueError("Sensory direction requires by-ear mode")
        cue_map = None
        if phrase_aware:
            from .console_phrase import CueMap

            deck = mixer.decks[1]
            cue_map = CueMap.hear(deck.source[deck.start : deck.start + 48 * RATE])
        pilot = Headphones(cue_map)
        for deck in mixer.decks:
            deck.monitor_enabled = True
    else:
        pilot = mixer
    interval = EAR_INTERVAL if by_ear else 7 if continuous else 5
    if by_ear:
        deck = mixer.decks[1]
        preview = deck.source[(deck.start + np.arange(3 * RATE)) % len(deck.source)]
        cue_pcm = (np.tanh(preview * deck.gain * 1.4) * 30700).astype("<i2").tobytes()
        (folder / "cue-b.pcm").write_bytes(cue_pcm)
    config = {"seed": seed, "bpm": mixer.bpm, "reactive": reactive}
    if sensory:
        config.update(sensory=True, bpm=[120, 120])
    if phrase_aware:
        config["phrase_aware"] = True
    if bass_swap:
        config["bass_swap"] = True
    report = {
        **config,
        "instruction": goal,
        "continuous": continuous,
        "by_ear": by_ear,
        "review_interval": interval,
        "cue_seconds": [d.start / RATE for d in mixer.decks],
        "explicit_cue_b": cue_b is not None,
        "demo_tracks": demo_tracks,
        "loops": [],
        "decisions": [],
        "completed": [],
        "feedback": [],
        "source": "dashboard" if desk is not None else "astra" if client else "manual",
    }
    if desk is not None:
        report.update(interface="skydive", operator="unverified", review_interval=None)

    def save(final=False):
        tmp = folder / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2))
        # A Windows reader can temporarily block rename on a WSL mount.
        # Defer a checkpoint instead of interrupting a physical gesture.
        for attempt in range(11):
            try:
                tmp.replace(folder / "report.json")
                return
            except PermissionError:
                if not final:
                    return
                if attempt == 10:
                    raise
                time.sleep(0.1)

    def finish(status):
        report.update(result=status, final=mixer.status(), buttons=mixer.events)
        save(final=True)
        emit({"stage": status, "finished": True, "ticks": mixer.tick})

    emit({"stage": "Opening Isaac Sim on the GPU", "tempo": mixer.bpm})
    with remote(cmd, config) as (inbox, send):
        # A new RTX host may need several minutes to build its first shader cache.
        next_update = 5
        while True:
            if stop.is_set():
                return finish("Stopped")
            elapsed = time.monotonic() - started
            if elapsed > (600 if desk is not None else 120):
                raise TimeoutError("Isaac startup timeout")
            if desk is not None and elapsed >= next_update:
                emit({"stage": f"Loading the robot on the GPU · {int(elapsed)} s"})
                next_update = int(elapsed) + 5
            try:
                msg = inbox.get(timeout=0.25)
            except queue.Empty:
                continue
            if "ready" in msg:
                if bass_swap and not msg.get("bass_swap"):
                    raise RuntimeError("Update Isaac worker to use paired filters")
                if phrase_aware and not msg.get("phrase_aware"):
                    raise RuntimeError("Update Isaac worker to use cue-aware matching")
                if phrase_aware and not msg.get("paced_blend"):
                    raise RuntimeError("Update Isaac worker to use paced crossfades")
                if sensory and not msg.get("sensory"):
                    raise RuntimeError("Sensory mode requires a matching Isaac worker")
                if reactive and not msg.get("reactive"):
                    raise RuntimeError("Update the Isaac worker to enable live revisions")
                break
            raise RuntimeError("Isaac failed to start")
        report["job"] = msg["ready"]
        views = {"scene": msg["scene"]}
        latest = views.copy()
        history = deque([(0, "scene", msg["scene"])], maxlen=256)
        skill = "ready"
        arm = None
        both = False
        active = planned = pending = hearing = None
        past = []
        blocked = False
        stop_reason = "Set complete"
        calls = 0
        last_heard = last_call = 0
        done_at = None
        rolling = deque(maxlen=HZ * 24)
        frame_events = []
        clock = time.monotonic()
        latencies = []
        with (
            wave.open(str(folder / "master.wav"), "wb") as audio,
            (folder / "timeline.jsonl").open("w") as log,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            audio.setparams((2, 2, RATE, 0, "NONE", "NONE"))
            while not stop.is_set():
                if mixer.tick > 300 * HZ:
                    return finish("Time limit")
                if done_at is not None and mixer.tick >= done_at:
                    return finish(stop_reason)
                wait = clock + mixer.tick / HZ - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                latencies.append(max(0, time.monotonic() - clock - mixer.tick / HZ))
                while not inbox.empty():
                    msg = inbox.get_nowait()
                    if any(k in msg for k in ("eof", "error", "closed")):
                        report["failure"] = msg.get("error", "Isaac disconnected")
                        return finish("Isaac interrupted the session")
                    if "score" in msg:
                        skill = msg["skill"]
                        arm, both = msg["arm"], msg["both"]
                        events = len(mixer.events)
                        mixer.apply(msg["score"], msg["nudge"])
                        for tick, key in mixer.events[events:]:
                            if key.startswith("loop"):
                                loop = mixer.decks[int(key.endswith("B"))].loop
                                report["loops"].append({"tick": tick, "key": key, "samples": loop})
                        frame_events.append(msg["score"])
                        for k in ("scene", "wrist"):
                            if k in msg:
                                latest[k] = views[k] = msg[k]
                                history.append((mixer.tick, k, msg[k]))
                    elif "revised" in msg:
                        turn = report["decisions"][msg["id"] - 1]
                        if (
                            not reactive
                            or active is None
                            or msg["segment"] != len(past)
                            or active["control"] != msg["revised"]["control"]
                            or turn.get("edit_segment") != len(past)
                            or "applied" in turn
                            or msg["revised"] != turn["action"]
                        ):
                            raise ValueError("Unexpected target acknowledgement")
                        active = msg["revised"]
                        turn.update(applied=mixer.tick / HZ, edit_stage=msg["stage"])
                    elif "adjust" in msg or "steering" in msg:
                        steering = "steering" in msg
                        control = "jog" if steering else msg["adjust"]
                        value = pilot.advice(control)
                        report["feedback"].append(
                            {
                                "axis": control,
                                "delta": value,
                                **(
                                    {"heard": pilot.readings, "heard_at": pilot.evidence / HZ}
                                    if sensory
                                    else {}
                                ),
                                "meters": mixer.status(),
                                "both": both,
                            }
                        )
                        if steering:
                            if value is not None:
                                send({"steer": value, "segment": msg["steering"]})
                        elif phrase_aware and control == "verify" and value == 1:
                            duration = pilot.blend_duration()
                            report["feedback"][-1]["sweep_s"] = duration
                            send({"verified": True, "sweep_s": duration})
                        else:
                            send(value if value is not None else 0.0)
                    elif "done" in msg:
                        if sensory:
                            if msg["done"] != {"released": True}:
                                raise ValueError("Expected an encoder release acknowledgement")
                        elif not msg["passed"]:
                            report["miss"] = msg["done"]
                            return finish("Motion check failed")
                        mixer.finish(active)
                        if sensory:
                            pilot.finish(active)
                        past.append(active)
                        report["completed"].append(
                            {"move": active, "reading": msg["done"], "t": mixer.tick / HZ}
                        )
                        active = None
                        arm, both = None, False
                        save()
                        skill = "ready"
                if hearing and hearing.done():
                    if sensory:
                        pilot.correct(hearing.result())
                        mixer.evidence, mixer.fresh = pilot.evidence, pilot.fresh
                    else:
                        mixer.correct(hearing.result(), tracking=reactive)
                    hearing = None
                if sensory and hearing is None and mixer.tick % 6 == 0:
                    hearing = pool.submit(audition, *pilot.snapshot())
                elif not sensory and mixer.tick % HZ == 0 and hearing is None:
                    hearing = pool.submit(
                        monitor, sources, mixer.heads, tuple(d.speed for d in mixer.decks)
                    )
                if pending is not None and pending.done():
                    decision = report["decisions"][-1]
                    try:
                        nxt, proof = pending.result()
                        decision.update(proof, action=nxt, received=mixer.tick / HZ)
                        last_heard = last_call
                        planned = None if nxt["control"] == "listen" else nxt
                        previous = decision["active"]
                        if reactive and previous and previous["control"] == nxt["control"]:
                            planned = None
                            if (
                                nxt["control"] in ADJUSTABLE
                                and nxt != previous
                                and active is not None
                                and active["control"] == nxt["control"]
                                and len(past) == len(decision["completed"])
                            ):
                                decision["edit_segment"] = len(past)
                                send({"id": calls, "segment": len(past), "revise": nxt})
                    except (OpenAIError, ValueError, TypeError, KeyError, AttributeError) as exc:
                        decision.update(error=type(exc).__name__, received=mixer.tick / HZ)
                        planned = None
                        delay = (
                            connection_delay(report["decisions"])
                            if by_ear
                            else (
                                4 if sum("error" in x for x in report["decisions"]) <= 1 else None
                            )
                        )
                        if (
                            isinstance(exc, APIConnectionError)
                            and calls < limit
                            and delay is not None
                        ):
                            # Re-listen with the latest master. Each new call
                            # still counts against the authorized request cap.
                            last_call = mixer.tick + round((delay - interval) * HZ)
                        else:
                            stop_reason = "Astra unavailable"
                            blocked = True
                    pending = None
                    save()
                offer = None
                if done_at is None and mixer.tick >= 2 * HZ:
                    if blocked:
                        if active is None:
                            done_at = mixer.tick + 4 * HZ
                    elif desk is not None:
                        if active is None and planned is None:
                            allowed = choices(pilot, past, ready_for_swap(pilot, past))
                            planned, offer = desk.poll(allowed)
                            if planned:
                                report["decisions"].append(
                                    {"at": mixer.tick / HZ, "action": planned}
                                )
                            else:
                                skill = "ready"
                    elif not client:
                        if active is None and not planned:
                            planned = (
                                manual[len(past)]
                                if len(past) < len(manual)
                                else {"control": "end", "value": 0}
                            )
                    elif (
                        pending is None
                        and (
                            planned is None or (continuous and active is not None and calls < limit)
                        )
                        and (not calls or mixer.tick - last_call >= interval * HZ)
                    ):
                        if calls >= limit:
                            stop_reason = "Request limit"
                            blocked = True
                        else:
                            offset = min(
                                len(rolling),
                                max(4 * HZ if by_ear else 0, mixer.tick - last_heard + HZ),
                            )
                            recent = b"".join(list(rolling)[-offset:])
                            context = {
                                "completed": past.copy(),
                                "active": active,
                                "meters": mixer.status(),
                                "skill": skill,
                            }
                            pictures = list(views.items())
                            if by_ear:
                                if sensory:
                                    state = pilot.state(active, planned, limit - calls - 1, past)
                                    if phrase_aware:
                                        state["paced_blend"] = True
                                    if bass_swap:
                                        state["bass_swap"] = True
                                else:
                                    state = ear_state(
                                        mixer, active, planned, limit - calls - 1, past
                                    )
                                if reactive:
                                    state.update(reactive=True, stage=skill)
                                cue = (
                                    cue_pcm
                                    if (
                                        not pilot.playing[1] and not past
                                        if sensory
                                        else not mixer.decks[1].playing
                                        and mixer.decks[1].head == mixer.decks[1].start
                                    )
                                    else b""
                                )
                                state["cue_seconds"] = len(cue) / (4 * RATE)
                                if sensory:
                                    validate_ear_state(state)
                                context.update(proposed=planned, view_times=[], controls=state)
                                request = (decide_by_ear, client, state, recent, cue)
                            elif continuous:
                                pictures = recent_views(history, mixer.tick - offset)
                                context.update(
                                    proposed=planned,
                                    remaining_calls=limit - calls - 1,
                                    hands="both" if both else arm,
                                    view_times=[label for label, _ in pictures],
                                )
                            report["decisions"].append({"at": mixer.tick / HZ, **context})
                            calls += 1
                            last_call = mixer.tick
                            if not by_ear:
                                request = (decide, client, goal, context, recent, pictures)
                            pending = pool.submit(*request)
                    # A fresh response can replace the queued gesture. Never start
                    # the older proposal while the review is still in flight.
                    if active is None and planned and pending is None and not blocked:
                        key = planned["control"]
                        if key == "end":
                            if client or desk is not None:
                                report["decisions"][-1]["accepted"] = mixer.tick / HZ
                            done_at = mixer.tick + round(tail * HZ)
                            planned = None
                        elif key == "bassSwap" and not (bass_swap and ready_for_swap(pilot, past)):
                            if not client:
                                raise ValueError(
                                    "Paired filters require matched, blended decks and a B bass cut"
                                )
                            planned = None
                            skill = "prepare bass cut, match and center fader first"
                        elif len(past) >= 18:
                            return finish("Gesture limit")
                        elif (
                            (key == "cross" and pilot.matched)
                            or (sensory and key in ("matchA", "matchB"))
                        ) and (not pilot.fresh or mixer.tick - pilot.evidence > HZ * 3):
                            skill = "listening"
                            if mixer.tick / HZ - (past and report["completed"][-1]["t"] or 0) > 15:
                                return finish("Could not verify alignment")
                        else:
                            if client or desk is not None:
                                report["decisions"][-1]["accepted"] = mixer.tick / HZ
                            active = planned
                            planned = None
                            action = pilot.motion(active)
                            if sensory:
                                mixer.follower = pilot.follower
                            mode = "solo"
                            if key in ("matchA", "matchB"):
                                mode = "align" if sensory and pilot.wheel_only else "match"
                                if phrase_aware:
                                    report.setdefault("matching", []).append(
                                        {
                                            "mode": mode,
                                            "t": mixer.tick / HZ,
                                            "heard": pilot.readings,
                                        }
                                    )
                            elif key == "cross" and pilot.matched:
                                mode = "ride"
                            send({**action, "mode": mode, "follower": pilot.follower})
                            skill = "approach"
                for side, deck in zip("AB", mixer.decks):
                    deck.contact = bool(
                        active
                        and active["control"] == "jog" + side
                        and skill in ("scratch", "return")
                    )
                pcm = mixer.render().tobytes()
                if sensory:
                    pilot.push(*(d.monitor_pcm for d in mixer.decks))
                audio.writeframesraw(pcm)
                rolling.append(pcm)
                item = {
                    "meters": mixer.status(),
                    "active": active,
                    "skill": skill,
                    "calls": calls,
                    "thinking": pending is not None,
                    "api_errors": sum("error" in x for x in report["decisions"]),
                    "completed": len(past),
                    "stage": "On air",
                    "arm": arm,
                    "both": both,
                    **latest,
                }
                if desk is not None:
                    item["available"] = offer["enabled"] if offer else []
                    item["outro"] = done_at is not None
                    item["monitor"] = {
                        **headphone_meters(pilot),
                        "filters": [round(float(d.filter), 1) for d in mixer.decks],
                        "echo_a": mixer.decks[0].echo,
                        "fresh": pilot.fresh,
                        "matched": pilot.matched,
                        "intro": pilot.intro_remaining(),
                    }
                log.write(
                    json.dumps({**item, "inputs": frame_events}, separators=(",", ":")) + "\n"
                )
                latest = {}
                frame_events = []
                # Session tickets are ephemeral UI data. Never write them into a replay.
                if desk is not None:
                    item["desk"] = offer
                emit({**item, "pcm": base64.b64encode(pcm).decode()})
                if mixer.tick % HZ == 0:
                    report["audio_late_ms"] = {
                        "p99": round(1000 * float(np.percentile(latencies, 99)), 2),
                        "max": round(1000 * max(latencies), 2),
                    }
            finish("Stopped")
