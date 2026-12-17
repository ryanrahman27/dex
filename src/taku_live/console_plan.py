"""Bounded high-level plans. The model cannot supply actuator commands."""

import json
import math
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


def generate(client, model, goal, image=None):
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
    result = client.responses.create(
        model=model,
        store=False,
        instructions="""Plan one take on a simulated recording console. Use the requested order.
        The optional photo is a survey view. patch seats a guided plug, level sets a fader from
        0 to 100 percent, dial sets an absolute signed angle from -75 to 75 degrees, key presses
        the spring record switch. Use each at most once. Use 0 for unused numerical arguments.
        Return empty tasks if the request is ambiguous, out of range or unsupported.
        Only select controls and goals. No motor or sensor commands.""",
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
    return validate(json.loads(calls[0].arguments))


if __name__ == "__main__":
    import argparse

    from openai import OpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("goal")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/take.json"))
    args = parser.parse_args()
    image = args.image.read_bytes() if args.image else None
    take = generate(OpenAI(), args.model, args.goal, image)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(take, indent=2))
    print(take)
