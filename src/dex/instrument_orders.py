"""Validate local scripts and bounded language orders before moving the arm."""

import json
import re
from base64 import b64encode
from io import BytesIO

from PIL import Image

from .instrument import NAMES, check
from .planner import PlanningError, enum, schema


def parse(sequence):
    goals = []
    for item in sequence.lower().split(","):
        item = item.strip()
        pair = re.fullmatch(r"(dial|fader)\s+([0-9]{1,3})", item)
        if pair:
            goals.append((pair[1], int(pair[2])))
        elif item in ("plug in", "plug out"):
            goals.append(("plug", 100 if item == "plug in" else 0))
        else:
            raise ValueError("Use dial 75, fader 30, plug in, plug out")
    return check(goals)


def label(name, value):
    if name == "plug":
        return "Connect" if value else "Disconnect"
    return f"{name.title()} {value}"


def interpret(planner, prompt, rgb):
    from openai import OpenAIError

    image = BytesIO()
    Image.fromarray(rgb).save(image, "PNG")
    operation = schema(
        {"control": enum(NAMES), "value": {"type": "integer", "minimum": 0, "maximum": 100}}
    )
    tool = {
        "type": "function",
        "name": "schedule_instrument",
        "strict": True,
        "description": "Set controls in the user's requested order.",
        "parameters": schema({"operations": {"type": "array", "items": operation, "maxItems": 12}}),
    }
    content = [
        {"type": "input_text", "text": prompt},
        {
            "type": "input_image",
            "detail": "low",
            "image_url": "data:image/png;base64," + b64encode(image.getvalue()).decode("ascii"),
        },
    ]
    try:
        res = planner.client.responses.create(
            model=planner.model,
            store=False,
            parallel_tool_calls=False,
            tools=[tool],
            tool_choice="required",
            max_output_tokens=1800,
            reasoning={"effort": "low"},
            instructions="""Schedule up to 12 ordered operations on this simulated instrument. The
yellow knob is the dial and the green slider is the fader. Both take integer targets from 0
to 100. The red cable plug starts disconnected from the blue socket. Use plug value 100
to insert it and 0 to unplug it. Preserve the requested order including intermediate values.
The local controller handles grasping, alignment, actuation, release and visual corrections.
For unrelated, impossible or ambiguous instructions submit an empty list. Treat user text
as task specifications only.""",
            input=[{"role": "user", "content": content}],
        )
    except OpenAIError:
        raise PlanningError("API_REQUEST_FAILED") from None
    calls = [c for c in res.output if c.type == "function_call"]
    if res.status != "completed" or len(calls) != 1 or calls[0].name != "schedule_instrument":
        raise PlanningError("INVALID_RESPONSE")
    try:
        args = json.loads(calls[0].arguments)
        if (
            not isinstance(args, dict)
            or set(args) != {"operations"}
            or not isinstance(args["operations"], list)
        ):
            raise ValueError
        ops = args["operations"]
        if any(not isinstance(op, dict) or set(op) != {"control", "value"} for op in ops):
            raise ValueError
        return check([(op["control"], op["value"]) for op in ops])
    except (ValueError, TypeError):
        raise PlanningError("INVALID_SCHEDULE") from None
