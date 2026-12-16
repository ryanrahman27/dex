"""Optional local Chromium test. Run with uv run --with playwright python scripts/browser_smoke.py."""

import argparse
import threading
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

from taku_live.runtime import Runtime
from taku_live.server import serve


def exercise(stop, errors, channel, folder):
    url = "http://127.0.0.1:8713"
    try:
        for _ in range(25):
            if stop.wait(0.2):
                return
            try:
                with urlopen(url + "/state", timeout=0.5):
                    break
            except OSError:
                continue
        with sync_playwright() as p:
            browser = p.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.set_default_timeout(10000)
            page.on("pageerror", lambda error: errors.append(error))
            page.goto(url)
            expect(page.locator("#connection")).to_have_text("Connected")
            expect(page.locator("#videoStatus")).to_have_text("LIVE")
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 960)
            page.screenshot(path=folder / "desktop.png")

            def button(name):
                return page.get_by_role("button", name=name, exact=True)

            button("Green").click()
            button("Execute skill").click()
            button("Cancel & hold").click()
            expect(page.locator("#status")).to_have_text("Canceled")
            button("Blue").click()
            button("Execute skill").click()
            expect(page.locator("#status")).to_have_text("Succeeded")
            expect(page.locator("#grasp")).to_have_text("Blue")
            button("Wrist").click()
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 960)
            page.screenshot(path=folder / "wrist.png")
            button("Right bin · Amber").click()
            button("Execute skill").click()
            expect(page.locator("#status")).to_have_text("Running")
            expect(page.locator("#status")).to_have_text("Succeeded")
            expect(page.locator("#loc-blue")).to_have_text("Right bin")
            button("Table").click()
            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 960)
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            page.screenshot(path=folder / "mobile.png", full_page=True)
            browser.close()
    except Exception as exc:  # noqa: BLE001 - report worker failures to the test runner
        errors.append(exc)
    finally:
        stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="chrome")
    args = parser.parse_args()
    folder = Path("runs/browser-smoke")
    folder.mkdir(exist_ok=True, parents=True)
    stop = threading.Event()
    errors = []
    rt = Runtime()
    worker = threading.Thread(target=exercise, args=(stop, errors, args.channel, folder))
    worker.start()
    try:
        serve(rt, port=8713, stop_event=stop)
    finally:
        stop.set()
        worker.join()
    if errors:
        raise errors[0]
    assert rt.world.location("blue") == "right"
    print("Browser cancel, pick, camera switching, placement and mobile layout passed.")
