"""Exercise the local DJ pages in Chrome with recorded worker readings, without model calls."""

import base64
import json
import queue
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import uvicorn
from playwright.sync_api import expect, sync_playwright

from dex import console_live, console_session
from dex.console_booth import ROOT
from dex.console_desk import screening
from dex.console_score import load_take
from experiments.isaac.duet_audio import CUE_B, practice_pair


@contextmanager
def serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    loop = threading.Thread(target=server.run, daemon=True)
    loop.start()
    try:
        for _ in range(150):
            if server.started:
                break
            loop.join(0.05)
        if not server.started:
            raise RuntimeError("Server failed to start")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        loop.join(5)


@contextmanager
def recorded_worker(cmd, config):
    """Inject captured readings into the real audio loop. No new physics here."""
    inbox = queue.Queue()
    frames = load_take(ROOT / "benchmarks/bass-swap")["frames"][1:]
    image = base64.b64encode((ROOT / "docs/media/bass-swap.jpg").read_bytes()).decode()
    inbox.put(dict(ready="browser-test", scene=image, paced_blend=True, **config))
    segments = iter(
        enumerate(["filterB", "loopB", "playB", "pitchB", "cross", "bassSwap", "loopB", "cross"])
    )

    def send(msg):
        index, control = next(segments)
        assert msg["control"] == control
        for f in frames:
            if f["segment"] == index:
                inbox.put({k: f[k] for k in ("score", "skill", "arm", "both", "nudge")})
        inbox.put({"done": {"released": True}})

    yield inbox, send


def main():
    out = ROOT / "runs/dj-browser"
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as playwright, tempfile.TemporaryDirectory() as temp:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        with serve(screening(), 8777) as url:
            page.goto(url)
            page.get_by_role("button", name="Bass swap").click()
            expect(page.locator("#state")).to_have_text("Bass swap")
            expect(page.locator("video")).to_have_js_property("paused", False)
            deadline = time.monotonic() + 18
            while page.locator("video").evaluate("v => v.currentTime") < 62.25:
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        page.locator("video").evaluate(
                            "v => [v.currentTime, v.readyState, v.error?.message]"
                        )
                    )
                page.wait_for_timeout(80)
            page.screenshot(path=out / "chapters.png")
            expect(page.locator("#hold")).to_have_text("Resume", timeout=8000)
            page.get_by_role("button", name="Play full set").click()
            expect(page.locator("#state")).to_have_text("Full set")
            page.goto("about:blank")

        app = console_live.app_for(
            cmd=["test"], sources=practice_pair(), intro_cue=CUE_B, skydive=True, original=False
        )
        with (
            patch.object(console_live, "ROOT", Path(temp)),
            patch.object(console_session, "remote", recorded_worker),
            serve(app, 8778) as url,
        ):
            page.goto(url)
            page.locator("#start").click()
            for i, button in enumerate(
                ["cut", "loop", "play", "match", "center", "swap", "loop", "full", "finish"]
            ):
                target = page.locator('[data-skill="' + button + '"]')
                expect(target).to_be_enabled(timeout=25000)
                expect(page.locator("#calls")).to_have_text(str(i))
                if button == "swap":
                    page.screenshot(path=out / "controls.png")
                target.click()
                expect(target).to_be_disabled()
            expect(page.locator("#status")).to_have_text("Set complete", timeout=45000)
            expect(page.locator("#save")).to_be_visible()
            report = json.loads(next(Path(temp).glob("runs/radio/*/report.json")).read_text())
            assert report["source"] == "dashboard" and len(report["completed"]) == 8
            print(
                "Browser clicks and simulated releases",
                len(report["decisions"]),
                len(report["completed"]),
            )
            assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
