"""Optional local Chromium test. Run with uv run --with playwright python scripts/browser_smoke.py."""

import argparse
import threading
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

from taku_live.orchestration import Orchestrator
from taku_live.planner import Decision
from taku_live.runtime import Runtime
from taku_live.server import serve


class TestPlanner:
    model = "test planner"

    def decide(self, observation, image):
        assert observation["goal"] == "Pick green and hold it."
        goals = {"blue": "skip", "red": "skip", "green": "gripper"}
        if image:
            assert image.startswith(b"\xff\xd8")
            assert set(observation) == {"goal", "locked_goals", "recent_results"}
            if observation["recent_results"]:
                return Decision("done", goals=goals)
        return Decision("pick", "green", goals)


def exercise(stop, errors, channel, folder, vision, servo, direct, adaptive, reactive):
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
            label = "Policy RGB" if servo else "Overhead"
            expect(page.locator("#grasp")).to_have_text(label if vision else "Blue")
            button("Wrist").click()
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 960)
            page.screenshot(path=folder / "wrist.png")
            button("Right bin · Amber").click()
            button("Execute skill").click()
            expect(page.locator("#status")).to_have_text("Running")
            expect(page.locator("#status")).to_have_text("Succeeded")
            if vision:
                expect(page.locator("#objects")).to_be_hidden()
                expect(page.locator("#visualHint")).to_be_visible()
            else:
                expect(page.locator("#loc-blue")).to_have_text("Right bin")
            button("Table").click()
            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 960)
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            page.screenshot(path=folder / "mobile.png", full_page=True)
            selector = page.get_by_label("Controller", exact=True)
            selector.select_option("openai")
            goal = page.get_by_label("Task for Taku")
            goal.fill("Pick green and hold it.")
            page.screenshot(path=folder / "mission-mobile.png", full_page=True)
            assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            page.set_viewport_size({"width": 1440, "height": 960})
            button("Policy RGB" if servo else "Overhead" if vision else "Overview").click()
            expect(page.locator("#feed")).to_have_js_property("naturalWidth", 128 if servo else 960)
            button("Start mission").click()
            expect(page.locator("#agentStatus")).to_have_text("Executing")
            if servo:
                if adaptive or reactive:
                    expect(page.locator("#backend")).to_have_text(
                        "REACTIVE" if reactive else "DUAL RGB"
                    )
                    expect(page.locator("#tracking")).to_have_text("Wrist")
                else:
                    expect(page.locator("#tracking")).to_have_text(
                        "Direct control" if direct else "Tracking"
                    )
                assert int(page.locator("#reads").inner_text()) > 0
            page.screenshot(path=folder / "mission.png")
            expect(page.locator("#agentStatus")).to_have_text(
                "Reported done" if vision else "Completed", timeout=12000
            )
            expect(page.locator("#grasp")).to_have_text(label if vision else "Green")
            selector.select_option("skydive")
            expect(page.locator("#desktopHint")).to_be_visible()
            expect(page.locator("#mission")).to_be_hidden()
            expect(page.locator("#grasp")).to_have_text(label if vision else "Green")
            button("Left bin · Teal").click()
            button("Execute skill").click()
            expect(page.locator("#status")).to_have_text("Running")
            expect(page.locator("#status")).to_have_text("Succeeded")
            if not vision:
                expect(page.locator("#loc-green")).to_have_text("Left bin")
            page.screenshot(path=folder / "handoff.png")
            browser.close()
    except Exception as exc:  # noqa: BLE001 - report worker failures to the test runner
        errors.append(exc)
    finally:
        stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--servo", action="store_true")
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--reactive", action="store_true")
    args = parser.parse_args()
    folder = Path(
        "runs/browser-reactive"
        if args.reactive
        else "runs/browser-adaptive"
        if args.adaptive
        else "runs/browser-direct"
        if args.direct
        else "runs/browser-servo"
        if args.servo
        else "runs/browser-vision"
        if args.vision
        else "runs/browser-smoke"
    )
    folder.mkdir(exist_ok=True, parents=True)
    stop = threading.Event()
    errors = []
    rt = Runtime(
        vision=args.vision,
        servo=args.servo,
        direct=args.direct,
        adaptive=args.adaptive,
        reactive=args.reactive,
        moving_trays=args.reactive,
    )
    control = Orchestrator(rt, planner=TestPlanner())
    worker = threading.Thread(
        target=exercise,
        args=(
            stop,
            errors,
            args.channel,
            folder,
            rt.vision,
            bool(rt.encoder),
            args.direct,
            args.adaptive,
            args.reactive,
        ),
    )
    worker.start()
    try:
        serve(rt, port=8713, stop_event=stop, control=control)
    finally:
        stop.set()
        worker.join()
    if errors:
        raise errors[0]
    assert rt.world.location("blue") == "right"
    assert rt.world.location("green") == "left"
    print("Browser controls, mobile layout, simulated planner and desktop handoff passed.")
