"""Compact workshop vocabulary, local task decomposition and symbolic preflight."""

from dataclasses import dataclass

from .workshop_scene import PARTS, SLOTS

COLORS = "RGB"
TOOLS = (
    "open_drawer",
    "close_drawer",
    "test_panel",
    "return_part",
    *(f"pick_{v}" for v in PARTS),
    *(f"insert_{v}" for v in SLOTS),
)


def layout(code):
    code = code.upper().replace("Y", "G")
    if (
        len(code) != 3
        or any(c not in COLORS + "-" for c in code)
        or any(code.count(k) > 1 for k in COLORS)
    ):
        raise ValueError("Each of R (red), G (gold) and B (blue) can appear once. Use - for empty.")
    return code


def installed(code):
    return {COLORS.index(c): s for s, c in enumerate(layout(code)) if c != "-"}


def panel(board):
    return "".join(
        COLORS[board.locations.index(s)] if s in board.locations else "-" for s in range(3, 6)
    )


@dataclass(frozen=True)
class Order:
    goal: str
    calls: tuple
    test: bool


def validate(start, order):
    goal = layout(order.goal)
    if not order.calls or len(order.calls) > 18 or not isinstance(order.test, bool):
        raise ValueError("INVALID_PLAN")
    deck = list(layout(start))
    opened = tested = False
    held = None
    for call in order.calls:
        if call not in TOOLS or tested:
            raise ValueError("INVALID_CALL")
        if call in ("open_drawer", "close_drawer"):
            if held or opened == (call == "open_drawer"):
                raise ValueError("INVALID_DRAWER_TRANSITION")
            opened = not opened
        elif call == "test_panel":
            if held or opened or "-" in deck or "".join(deck) != goal:
                raise ValueError("PANEL_NOT_READY")
            tested = True
        elif not opened:
            raise ValueError("OPEN_DRAWER_FIRST")
        elif call.startswith("pick_"):
            if held:
                raise ValueError("GRIPPER_FULL")
            held = COLORS[PARTS.index(call[5:])]
            if held in deck:
                deck[deck.index(held)] = "-"
        elif not held:
            raise ValueError("GRIPPER_EMPTY")
        elif call == "return_part":
            held = None
        else:
            slot = SLOTS.index(call[7:])
            if deck[slot] != "-":
                raise ValueError("SLOT_OCCUPIED")
            deck[slot], held = held, None
    if opened or held or "".join(deck) != goal or tested != order.test:
        raise ValueError("INCOMPLETE_PLAN")
    return order


def plan(start, goal):
    goal = layout(goal)
    start = layout(start)
    calls = []
    if start != goal:
        calls.append("open_drawer")
        for j, c in enumerate(start):
            if c != "-" and c != goal[j]:
                calls.extend(["pick_" + PARTS[COLORS.index(c)], "return_part"])
        for j, c in enumerate(goal):
            if c != "-" and c != start[j]:
                calls.extend(["pick_" + PARTS[COLORS.index(c)], "insert_" + SLOTS[j]])
        calls.append("close_drawer")
    if "-" not in goal:
        calls.append("test_panel")
    return validate(start, Order(goal, tuple(calls), "-" not in goal))
