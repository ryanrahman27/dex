"""Bounded high-level plans. The model cannot supply actuator commands."""

import json
import math
import re
from base64 import b64encode
from pathlib import Path

TASKS = ("patch", "level", "dial", "key")


def validate(plan):
    if not isinstance(plan, dict) or set(plan) != {"tasks", "level", "angle"}:
        raise ValueError("Expected tasks, level and angle")
    tasks = plan["tasks"]
    if not isinstance(tasks, list) or not tasks or any(t not in TASKS for t in tasks):
        raise ValueError("Unknown or missing operation")
    if len(set(tasks)) != len(tasks):
        raise ValueError("Each control can be operated once in a take")
    for field, lo, hi in [("level", 0, 100), ("angle", -75, 75)]:
        v = plan[field]
        if type(v) not in (float, int) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"Invalid {field}")
    return plan


def validate_receipt(receipt, plan):
    if not isinstance(receipt, dict) or set(receipt) != {
        "model",
        "instruction",
        "plan",
        "image_sha256",
    }:
        raise ValueError("Invalid planner record")
    if validate(receipt["plan"]) != validate(plan):
        raise ValueError("Mismatched plan and receipt")
    if not isinstance(receipt["model"], str) or not re.fullmatch(
        r"[A-Za-z0-9._-]{1,100}", receipt["model"]
    ):
        raise ValueError("Missing planner model")
    digest = receipt["image_sha256"]
    if digest is not None and (
        not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError("Invalid image digest")
    if not isinstance(receipt["instruction"], str) or not receipt["instruction"].strip():
        raise ValueError("Missing planner instruction")
    return receipt


def generate(client, model, goal, image=None, *, receipt=None, booth=False):
    content = [{"type": "input_text", "text": goal}]
    if image is not None:
        content.append(
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64," + b64encode(image).decode("ascii"),
            }
        )
    params = {
        "tasks": {"type": "array", "items": {"type": "string", "enum": list(TASKS)}},
        "level": {"type": "number"},
        "angle": {"type": "number"},
    }
    mapping = (
        " The DJ booth has a guided patch cable, a deck blend fader (level), a filter dial "
        "(angle), and a record key that starts the beat. There is no transport control, "
        "song lookup, scratching or tempo change. Follow only supported requests."
        if booth
        else ""
    )
    result = client.responses.create(
        model=model,
        store=False,
        instructions="""Plan one take on a simulated recording console. Use the requested order.
        The optional photo is a survey view. patch seats a guided plug, level sets a fader from
        0 to 100 percent, dial sets an absolute signed angle from -75 to 75 degrees, key presses
        the spring record switch. Use each at most once. Use 0 for unused numerical arguments.
        Return empty tasks if the request is ambiguous, out of range or unsupported.
        Only select controls and goals. No motor or sensor commands."""
        + mapping,
        input=[{"role": "user", "content": content}],
        tools=[
            {
                "type": "function",
                "name": "take",
                "description": "Request a console take",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": params,
                    "required": list(params),
                    "additionalProperties": False,
                },
            }
        ],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    calls = [item for item in result.output if item.type == "function_call"]
    if result.status != "completed" or len(calls) != 1 or calls[0].name != "take":
        raise ValueError("No valid take")
    plan = validate(json.loads(calls[0].arguments))
    if receipt is not None:
        import hashlib

        receipt.update(
            model=result.model,
            instruction=goal,
            plan=plan,
            image_sha256=hashlib.sha256(image).hexdigest() if image else None,
        )
        validate_receipt(receipt, plan)
    return plan


if __name__ == "__main__":
    import argparse

    from openai import OpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("goal")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/take.json"))
    parser.add_argument(
        "--receipt",
        type=Path,
        help="Save the returned model name, request text, input checksum and plan",
    )
    args = parser.parse_args()
    image = args.image.read_bytes() if args.image else None
    import os
    from getpass import getpass

    key = (
        os.getenv("OPENAI_API_KEY", "").strip()
        or getpass("OpenAI API key (hidden for this call only) ").strip()
    )
    if not key:
        raise SystemExit("No API request was made")
    receipt = {}
    take = generate(
        OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0),
        args.model,
        args.goal,
        image,
        receipt=receipt,
    )
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(take, indent=2))
    print(take)
