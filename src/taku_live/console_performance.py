"""Physical controls, bounded DJ scores and a two-deck Astra interface."""

import hashlib
import json
import math
from base64 import b64encode

# Nominal panel addresses in metres. Left/right are from the audience.
PANEL = (0.249, -0.202, 0.683)
PADS = ("cue", "play", "sync", "loop", "echo")
SLIDERS = ("cross", "pitch")
KNOBS = ("jog", "filter")
PARTS = {"cross": (-0.090, 0.0)}
for side, sign in (("A", -1), ("B", 1)):
    for name, x, y in [
        ("cue", -0.09, 0.103),
        ("play", -0.09, 0.165),
        ("loop", -0.09, 0.227),
        ("jog", 0, 0.165),
        ("filter", 0, 0.055),
        ("pitch", 0.088, 0.068),
        ("sync", 0.083, 0.160),
        ("echo", 0.074, 0.220),
    ]:
        PARTS[name + side] = (x, sign * y)
LIMITS = {
    **dict.fromkeys(PADS, (0, 0)),
    "jog": (1, 6),
    "filter": (-65, 65),
    "cross": (0, 100),
    "pitch": (-10, 10),
    "wait": (1, 16),
}
SLIDE = 0.033
DEFAULT_BPM = (120, 128)
DEMO = "Play B, beatmatch it to A, blend to 45% B, scratch B twice, turn A's filter to +32 degrees, then crossfade all the way to B."


def kind(part):
    return part if part in ("cross", "wait") else part[:-1]


def step(control, value=0):
    return {"control": control, "value": value}


def example():
    return [
        step("playB"),
        step("syncB"),
        step("cross", 45),
        step("jogB", 2),
        step("filterA", 32),
        step("cross", 100),
    ]


def validate(moves):
    if not isinstance(moves, list) or not 1 <= len(moves) <= 20:
        raise ValueError("Expected 1 to 20 DJ operations")
    for item in moves:
        if not isinstance(item, dict) or set(item) != {"control", "value"}:
            raise ValueError("Expected control and value")
        part, value = item["control"], item["value"]
        if not isinstance(part, str) or (part not in PARTS and part != "wait"):
            raise ValueError("Unknown deck control")
        k = kind(part)
        low, high = LIMITS[k]
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            raise ValueError("Out of range " + part)
        if k in ("jog", "wait") and int(value) != value:
            raise ValueError("Expected an integer beat or stroke count")
    if all(m["control"] == "wait" for m in moves):
        raise ValueError("No deck operations")
    return moves


def receipt_ok(doc):
    if not isinstance(doc, dict) or set(doc) != {"model", "instruction", "moves", "photo", "bpm"}:
        raise ValueError("Invalid set")
    if (
        doc["model"] not in ("local", "gpt-6.3-astra")
        or not isinstance(doc["instruction"], str)
        or len(doc["instruction"]) > 360
    ):
        raise ValueError("Bad planner")
    if (
        not isinstance(doc["bpm"], list)
        or len(doc["bpm"]) != 2
        or not all(type(b) in (float, int) and 60 <= b <= 190 for b in doc["bpm"])
    ):
        raise ValueError("Expected two tempos in 60..190")
    if doc["model"] == "local" and doc["photo"] is not None:
        raise ValueError("Unexpected photograph")
    if doc["model"] != "local" and (
        not doc["instruction"].strip()
        or not isinstance(doc["photo"], str)
        or len(doc["photo"]) != 64
        or not all(ch in "0123456789abcdef" for ch in doc["photo"])
    ):
        raise ValueError("Missing instruction or survey checksum")
    validate(doc["moves"])
    return doc


def local(moves=None, bpm=DEFAULT_BPM):
    return receipt_ok(
        {
            "model": "local",
            "instruction": "",
            "moves": example() if moves is None else moves,
            "photo": None,
            "bpm": list(bpm),
        }
    )


def plan(client, instruction, photo, bpm=DEFAULT_BPM):
    if not 1 <= len(instruction.strip()) <= 360:
        raise ValueError("Empty or long request")
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["moves"],
        "properties": {
            "moves": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["control", "value"],
                    "properties": {
                        "control": {"type": "string", "enum": [*PARTS, "wait"]},
                        "value": {"type": "number"},
                    },
                },
            }
        },
    }
    result = client.responses.create(
        model="gpt-6.3-astra",
        store=False,
        instructions=f"""Sequence a two-deck DJ performance. A plays at {bpm[0]} BPM, B is stopped at its opening cue at {bpm[1]} BPM. Crossfader starts on A. Use only controls from the schema, at most 20 moves, in the requested order. Each physical gesture takes several beats. Each deck has independent controls.
play toggles play/pause. cue stops and returns to the first beat. sync matches tempo and beat phase to the playing other deck. Press play before sync for the incoming deck. loop toggles a four beat loop. echo toggles a delay. Give those switches value 0. pitch sets percent -10..10 and cancels sync on that deck. filter sets an angle -65..65, negative low pass, positive high pass. jog scratches 1..6 complete back-and-forth strokes, with slip return. cross is absolute percent B (0 A, 100 B). wait holds for 1..16 whole beats. Make scratches audible, blend toward that deck first if needed. Honor explicit values. For a transition between tempos use the sync button unless explicitly asked for manual pitch. Do not re-press a playing deck to start it. Return empty moves for unsupported requests. Never produce motor instructions.""",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": instruction},
                    {
                        "type": "input_image",
                        "image_url": "data:image/jpeg;base64," + b64encode(photo).decode(),
                    },
                ],
            }
        ],
        tools=[{"type": "function", "name": "perform", "parameters": schema, "strict": True}],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    calls = [x for x in result.output if x.type == "function_call"]
    if result.status != "completed" or len(calls) != 1 or calls[0].name != "perform":
        raise ValueError("Expected one DJ score")
    return receipt_ok(
        {
            "model": result.model,
            "instruction": instruction,
            "moves": json.loads(calls[0].arguments)["moves"],
            "photo": hashlib.sha256(photo).hexdigest(),
            "bpm": list(bpm),
        }
    )
