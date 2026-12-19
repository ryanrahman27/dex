"""One visible gesture at a time. A browser click cannot identify its operator."""

import secrets
import threading

from pydantic import BaseModel, ConfigDict, Field

from .console_conductor import valid
from .console_performance import step


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket: str = Field(pattern=r"^[a-f0-9]{24}$")
    button: str = Field(min_length=1, max_length=24)


# The browser submits a button ID. Only the server can specify a physical target.
BUTTONS = {
    "cut": ("Cut bass B", step("filterB", 26)),
    "loop": ("Toggle loop B", step("loopB")),
    "play": ("Play B", step("playB")),
    "match": ("Match B", step("matchB")),
    "center": ("Blend to 50%", step("cross", 50)),
    "swap": ("Swap bass", step("bassSwap", 26)),
    "full": ("Blend to 100%", step("cross", 100)),
    "reset": ("Restore bass B", step("filterB", 0)),
    "echo": ("Toggle echo A", step("echoA")),
    "scratch": ("Scratch A", step("jogA", 1)),
    "quarter": ("Blend to 25%", step("cross", 25)),
    "finish": ("Finish set", step("end")),
}


def choices(pilot, past, swap_ready):
    """Use the same headphone estimates and request history as the controller."""
    allowed = {"finish"}
    if len(past) >= 18:
        return allowed
    last = {move["control"]: move["value"] for move in past}
    allowed.update(("loop", "echo"))
    if not pilot.matched:
        allowed.add("scratch")
    if "bassSwap" not in last:
        allowed.add("reset" if last.get("filterB") else "cut")
    if "playB" not in last:
        allowed.add("play")
    if pilot.fresh:
        allowed.add("match")
        if pilot.matched:
            if last.get("cross") != 25:
                allowed.add("quarter")
            if last.get("cross") != 50:
                allowed.add("center")
            if last.get("cross") != 100:
                allowed.add("full")
            if swap_ready:
                allowed.add("swap")
    return allowed


def headphone_meters(pilot):
    """Show the same acoustic observations the robot uses, including loss of signal."""
    if not pilot.fresh:
        return {"bpm": None, "phase_ms": None}
    a, b = pilot.readings
    phase = (b[1] - a[1] + 0.5) % 1.0 - 0.5
    return {
        "bpm": [round(float(x[0]), 2) for x in (a, b)],
        "phase_ms": round(float(phase * 60000 / a[0]), 1),
    }


class Desk:
    """Exchange single-use tickets between the HTTP thread and the audio loop."""

    def __init__(self):
        self._lock = threading.Lock()
        self._offered = set()
        self._ticket = None
        self._pending = None
        self._expired = None

    def submit(self, selection):
        with self._lock:
            if selection.ticket != self._ticket or selection.button not in self._offered:
                return False
            self._pending = selection.button
            self._ticket = None
            self._offered = set()
            return True

    def poll(self, available):
        with self._lock:
            if self._pending:
                button, self._pending = self._pending, None
                # Freshness may have expired between seeing a button and pressing it.
                if button in available:
                    self._expired = None
                    return valid(BUTTONS[button][1].copy(), bass_swap=True), None
                self._expired = BUTTONS[button][0]
            if available != self._offered:
                self._offered = set(available)
                self._ticket = secrets.token_hex(12) if available else None
            if self._ticket:
                return None, {
                    "ticket": self._ticket,
                    "enabled": sorted(self._offered),
                    "expired": self._expired,
                }
            return None, None

    def close(self):
        with self._lock:
            self._pending = self._ticket = None
            self._offered = set()


def screening():
    """A separate read-only player for the published performance."""
    from pathlib import Path

    from fastapi import FastAPI
    from fastapi.responses import FileResponse, HTMLResponse

    from .console_booth import ROOT, protect_session

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = secrets.token_hex(24)
    protect_session(app, token)

    @app.get("/")
    def page():
        html = Path(__file__).with_name("screening.html").read_text(encoding="utf-8")
        return HTMLResponse(html.replace("SESSION_TOKEN", token))

    @app.get("/film")
    def film():
        return FileResponse(ROOT / "docs/media/bass-swap.mp4", media_type="video/mp4")

    @app.get("/cover")
    def cover():
        return FileResponse(ROOT / "docs/media/bass-swap.jpg")

    return app
