"""Exercise the real SDK against an in-memory transport, never a billable endpoint."""

import json
from threading import Event, Thread
from types import SimpleNamespace

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient

from taku_live.orchestration import Command, Goal, Orchestrator, Switch
from taku_live.planner import Decision, OpenAIPlanner, PlanningError, parse_call, tools_for
from taku_live.runtime import Rejected, Request
from taku_live.server import Frames, app_for

BLUE = {"blue": "left", "red": "skip", "green": "skip"}


def fake_planner(*steps):
    steps = iter(steps)
    return SimpleNamespace(model="offline", decide=lambda obs, image: next(steps))


def start(rt, planner, **kwargs):
    agent = Orchestrator(rt, "openai", planner, **kwargs)
    agent.start(Goal(generation=0, goal="Move blue to teal"))
    return agent


def run_skill(rt):
    assert rt.active
    for _ in range(950):
        rt.tick()
        if not rt.active:
            return
    pytest.fail("Robot never reached a terminal result")


def response(action, **args):
    return {
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "offline",
        "output": [
            {
                "type": "function_call",
                "call_id": "call_A",
                "id": "fc_1",
                "status": "completed",
                "name": action,
                "arguments": json.dumps(args),
            }
        ],
    }


def sdk(handler):
    client = httpx2.Client(transport=httpx2.MockTransport(handler), trust_env=False)
    return OpenAIPlanner(
        openai.OpenAI(
            api_key="unused",
            http_client=client,
            base_url="https://api.openai.com/v1",
            max_retries=0,
        )
    )


def test_six_actions_with_sdk_and_verified_grades(rt):
    requests = []
    goals = {"blue": "left", "green": "left", "red": "right"}
    commands = iter(
        [
            ("pick", "red"),
            ("place", "right"),
            ("pick", "blue"),
            ("place", "left"),
            ("pick", "green"),
            ("place", "left"),
        ]
    )

    def handler(request):
        payload = json.loads(request.content)
        requests.append((request.url.path, payload))
        action, target = next(commands)
        return httpx2.Response(200, json=response(action, target=target, goals=goals))

    agent = Orchestrator(rt, "openai", sdk(handler), max_decisions=6)
    agent.start(Goal(generation=0, goal="Red in amber first. Blue and green in teal."))
    for _ in range(6):
        agent.advance()
        run_skill(rt)
    agent.advance()
    assert agent.status == "completed"
    assert rt.state()["locations"] == goals and rt.world.held is None
    assert len(requests) == 6
    for i, (path, payload) in enumerate(requests):
        assert path == "/v1/responses"
        assert not payload["store"] and not payload["parallel_tool_calls"]
        assert payload["tool_choice"] == "required"
        assert all(t["strict"] for t in payload["tools"])
        assert {t["name"] for t in payload["tools"]} == {
            "done",
            "blocked",
            "place" if i % 2 else "pick",
        }
        content = payload["input"][0]["content"]
        assert len(content) == 1
        observed = json.loads(content[0]["text"])
        assert len(observed["recent_results"]) == i
        assert observed["locked_goals"] == (goals if i else None)
        assert "qpos" not in observed and "wall_ns" not in observed


@pytest.mark.parametrize("case", ["bad_tool", "two", "truncated", "argument", "empty", "bad_goals"])
def test_malformed_decisions(case):
    call = SimpleNamespace(
        type="function_call", name="pick", arguments=json.dumps({"target": "blue", "goals": BLUE})
    )
    result = SimpleNamespace(status="completed", output=[call])
    if case == "bad_tool":
        call.name = "reset"
    if case == "two":
        result.output.append(call)
    if case == "truncated":
        result.status = "incomplete"
    if case == "argument":
        call.arguments = json.dumps({"target": "blue", "goals": BLUE, "joint": 1})
    if case == "empty":
        result.output = []
    if case == "bad_goals":
        call.arguments = json.dumps({"target": "blue", "goals": {"blue": "left"}})
    with pytest.raises(PlanningError):
        parse_call(result, tools_for({"pick": ["blue"], "place": []}))


@pytest.mark.parametrize(
    ("decision", "reason"),
    [
        (Decision("done", goals=BLUE), "GOAL_UNVERIFIED"),
        (Decision("pick", "green", BLUE), "UNRELATED_PICK"),
        (Decision("pick", "blue", dict.fromkeys(BLUE, "left")), "IMPOSSIBLE_GOALS"),
        (Decision("blocked", reason="AMBIGUOUS_GOAL"), "AMBIGUOUS_GOAL"),
    ],
)
def test_refuses_unverified_or_invalid_actions(rt, decision, reason):
    agent = start(rt, fake_planner(decision))
    agent.advance()
    assert agent.reason == reason and not rt.active


def test_decision_limit(rt):
    agent = start(rt, fake_planner(Decision("pick", "blue", BLUE)), max_decisions=1)
    agent.advance()
    run_skill(rt)
    agent.advance()
    assert agent.reason == "DECISION_LIMIT" and rt.world.held == "blue"


def test_vision_is_explicit_and_error_is_redacted(rt):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx2.Response(401, json={"error": {"message": "sensitive error", "type": "auth"}})

    agent = start(rt, sdk(handler), vision=True)
    agent.advance(lambda stamp: b"jpeg")
    assert bodies[0]["input"][0]["content"][1]["image_url"] == "data:image/jpeg;base64,anBlZw=="
    assert agent.reason == "API_AUTH" and not rt.active
    assert "sensitive" not in str([agent.state(), rt.history])
    assert "Move blue to teal" not in str(rt.history)


@pytest.mark.parametrize("action", ["switch", "stop", "replace", "disturb"])
def test_pending_decision_cannot_move_after_change(rt, action):
    entered, release = Event(), Event()

    def slow(observation, image):
        entered.set()
        release.wait(4)
        return Decision("pick", "blue", BLUE)

    agent = start(rt, SimpleNamespace(model="slow", decide=slow))
    worker = Thread(target=agent.advance)
    worker.start()
    try:
        assert entered.wait(1)
        rt.tick()
        if action == "switch":
            agent.switch(Switch(mode="skydive", generation=1))
        if action == "stop":
            agent.stop(Command(generation=1))
        if action == "replace":
            agent.start(Goal(generation=1, goal="Pick red"))
        if action == "disturb":
            rt.perturb("green")
    finally:
        release.set()
        worker.join(2)
    assert not worker.is_alive() and not rt.active
    assert all(e["status"] != "RUNNING" for e in rt.history)


def test_revised_goal_while_carrying(rt):
    revised = {**BLUE, "blue": "right"}
    agent = start(
        rt,
        fake_planner(
            Decision("pick", "blue", BLUE),
            Decision("place", "left", BLUE),
            Decision("place", "right", revised),
        ),
    )
    agent.advance()
    run_skill(rt)
    agent.advance()
    for _ in range(40):
        rt.tick()
    agent.start(Goal(generation=1, goal="Put blue in the right bin instead"))
    assert not rt.active and rt.world.held == "blue"
    for _ in range(40):
        rt.tick()
    agent.ready_at = 0
    agent.advance()
    run_skill(rt)
    agent.advance()
    assert agent.status == "completed" and rt.world.location("blue") == "right"


def test_perturb_and_retry(rt):
    pick = Decision("pick", "blue", BLUE)
    agent = start(rt, fake_planner(pick, pick, Decision("place", "left", BLUE)))
    agent.advance()
    for _ in range(8):
        rt.tick()
    rt.perturb("blue")
    run_skill(rt)
    agent.advance()
    assert agent.outcomes[-1]["reason"] == "TARGET_MOVED"
    for _ in range(60):
        rt.tick()
    agent.ready_at = 0
    for _ in range(2):
        agent.advance()
        run_skill(rt)
    agent.advance()
    assert agent.status == "completed" and rt.world.location("blue") == "left"


def test_handoff_api_and_stale_clients(rt):
    agent = Orchestrator(rt, "openai", fake_planner(Decision("pick", "blue", BLUE)))
    with TestClient(
        app_for(rt, Frames(), control=agent),
        base_url="http://127.0.0.1:8000",
        headers={"X-Taku": "dashboard"},
    ) as client:
        command = {"goal": "Move blue to teal", "generation": 0}
        assert client.post("/mission", json=command).status_code == 202
        assert client.post("/mission", json=command).status_code == 409
        agent.advance()
        assert rt.active
        manual = Request(
            request_id="manual", skill="pick", target="red", expected_scene_revision=rt.revision
        )
        assert (
            client.post("/skills", json=manual.model_dump()).json()["detail"]
            == "AGENT_OWNS_CONTROL"
        )
        assert (
            client.post("/controller", json={"mode": "skydive", "generation": 1}).status_code == 200
        )
        assert not rt.active and agent.mode == "skydive"
        assert client.post("/mission/stop", json={"generation": 1}).status_code == 409
        assert client.post("/skills", json=manual.model_dump()).status_code == 409
        assert (
            client.post(
                "/skills",
                json={
                    **manual.model_dump(),
                    "request_id": "new",
                    "expected_scene_revision": rt.revision,
                },
            ).status_code
            == 202
        )
        run_skill(rt)
        assert rt.world.held == "red"


def test_offline_modes_never_enable_api(rt):
    agent = Orchestrator(rt, "skydive")
    with pytest.raises(Rejected, match="API_DISABLED"):
        agent.switch(Switch(mode="openai", generation=0))
    assert agent.state()["model"] is None
    agent.advance()
    assert not rt.active


def test_visual_sdk_static_tools_and_no_state_disclosure(model, tmp_path):
    from taku_live.evaluation import grade_claims
    from taku_live.recording import Recorder
    from taku_live.runtime import Runtime
    from taku_live.sim import World

    folder = tmp_path / "mission"
    recorder = Recorder(folder)
    rt = Runtime(world=World(42, model), vision=True, recorder=recorder)
    payloads = []
    actions = iter([("pick", "blue"), ("place", "left"), ("done", None)])

    def handler(request):
        payloads.append(json.loads(request.content))
        name, target = next(actions)
        params = {"target": target} if target else {}
        return httpx2.Response(200, json=response(name, goals=BLUE, **params))

    planner = sdk(handler)
    planner.model = "gpt-6.3-astra"
    agent = start(rt, planner)
    try:
        for i in range(3):
            agent.advance(lambda stamp: b"camera")
            while rt.active:
                rt.capture_if_needed()
                rt.tick()
            body = payloads[i]
            assert body["model"] == planner.model
            assert body["tools"] == payloads[0]["tools"]
            assert {tool["name"] for tool in body["tools"]} == {"pick", "place", "done", "blocked"}
            content = body["input"][0]["content"]
            assert content[1]["type"] == "input_image"
            obs = json.loads(content[0]["text"])
            assert set(obs) == {"goal", "locked_goals", "recent_results"}
            assert len(obs["recent_results"]) == i
            for outcome in obs["recent_results"]:
                assert set(outcome) == {"skill", "target", "status", "reason"}
        assert agent.status == "reported" and rt.world.location("blue") == "left"
        # A later false completion claim gets the same live status. Only the grader knows.
        false_goal = {**BLUE, "blue": "right"}
        second = start(rt, fake_planner(Decision("done", goals=false_goal)))
        second.advance(lambda stamp: b"camera")
        assert second.status == "reported"
    finally:
        rt.close()
        recorder.close()
    grades = grade_claims(folder)
    assert [g["success"] for g in grades] == [True, False]


def test_blind_or_leaking_visual_request_stops_before_network(rt):
    def forbidden(request):
        pytest.fail("Unexpected network request")

    planner = sdk(forbidden)
    agent = start(rt, planner, vision=True)
    agent.advance(lambda stamp: None)
    assert agent.reason == "CAMERA_UNAVAILABLE" and agent.calls == 0
    with pytest.raises(PlanningError, match="INVALID_OBSERVATION"):
        planner.decide({**agent.observe(), "available": {}, "held": "red"}, b"image")
