# Natural-language control with the OpenAI API

For [reactive manipulation](reactive.md), run `uv run --locked taku serve --reactive --moving-trays --controller openai --model gpt-6.3-astra --port 8002`. Pick a model available to your API project. Try “Put blue and green in teal and red in amber.” The simulator moves each tray during its first placement. A local policy handles motion between planner calls. In this mode **Reported done** is a visual claim. Use `uv run taku grade RUN_FOLDER` to check it offline.

Run `uv run taku serve --adaptive --controller openai --model gpt-6.3-astra --port 8002` for [two-camera picking](adaptive.md) and direct placement. The planner receives the table view between skills. The high-rate images used for control stay on the local machine.

To let the planner chain [direct joint policies](direct.md), run `uv run taku serve --direct --controller openai --model gpt-6.3-astra --port 8002`. This mode supplies a table image, the instruction and decision history to the planner between skills. The local actor sees the higher-rate policy camera and robot encoders. Use a model available to your API project.

For continuous visual feedback, run `uv run taku serve --controller openai --model gpt-6.3-astra --servo`. This uses the same image-based planner contract as `--vision` and runs the learned camera controller locally at 25 Hz of simulation time. Local control frames do not create API calls. See [the servo guide](servo.md).

Use this controller to give Taku a goal in a Windows, macOS or Linux browser. The Python server calls the [Responses API](https://developers.openai.com/api/docs/guides/function-calling) and dispatches one validated skill at a time. The desktop controller remains available from the same page.

## First run

Complete [the local setup](../README.md#run-it). Create an [API key](https://platform.openai.com/api-keys) for a project with available API credits and check [billing](https://platform.openai.com/settings/organization/billing/overview). The [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) covers account setup. API usage is billed separately from a ChatGPT subscription.

```sh
uv run taku serve --controller openai --seed 42
```

If `OPENAI_API_KEY` is absent, an interactive terminal prompts for the key with input hidden. It stays in server memory for the session. In a noninteractive environment supply the variable using your secret manager. Keep the key out of chat, source files, command arguments, screenshots and the dashboard.

1. Open [the dashboard](http://127.0.0.1:8000). Select the overview or wrist view. No model requests run until you start a mission.
2. Enter “Put blue and green in teal and red in amber.” Click **Start mission**. Check the interpreted destinations below the task field. Left is teal and right is amber from the robot's perspective.
3. Watch **Planning** and **Executing**, the call count and the actual block locations. Each skill must terminate before another decision. **Completed** means the measured scene satisfies the model's interpretation. Check that interpretation against your intent.
4. To change the task, enter the entire replacement goal and click **Replace goal**. For example, “Put blue in amber and green and red in teal.” The previous goal is cleared. Include a destination for any held object.
5. Use **Stop & hold** to stop planning and interrupt a motion. Closing the tab leaves the server running. Press Ctrl+C in the terminal to end the server.

The workcell supports moving these three blocks into bins or ending with one held. A bin holds two. It cannot return an object to a precise table coordinate or perform a temporary move to an unspecified destination. Use the manual controller for an intermediate rearrangement when needed.

## Switch controllers without resetting

| Controller | Operation | Credentials |
| --- | --- | --- |
| OpenAI API | Enter a goal in the dashboard. The server asks the model for one action after each result. | API-enabled server and project key |
| Manual | Select skills with visible buttons. | None |
| Skydive | Start the desktop agent separately on a supported device and give it the goal. It uses those same buttons. | Eligible ChatGPT desktop session |

Use the **Controller** menu at the top of the page. Switching cancels the in-progress motion, invalidates the old goal, preserves the world and stops new API decisions. Inspect the gripper first. A grasp can slip during a hold. An API request already sent may still be billed. Its reply cannot dispatch a skill after the switch.

To run only the desktop interface, use `uv run taku serve --controller skydive`. See the [desktop handoff guide](skydive.md). A session started in manual or Skydive mode disables API missions entirely. Start with `--controller openai` to enable all three options for one session.

## Model, observations and limits

The default is [GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) with low reasoning effort. Override `--model` with a Responses model supporting low effort, strict function tools and, if selected, image input. Account access varies. To use [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) with visual planning and visual skills, run

```sh
uv run taku serve --controller openai --vision --model gpt-6.3-astra --max-decisions 8
```

- Both modes send the current goal, declared destinations and up to six recent results. The API receives no raw joint arrays, filesystem access, desktop capture or microphone stream.
- Without `--vision`, the model also sees measured block locations, held block and available skill targets. The runtime checks measured completion.
- With `--vision`, scene information comes from a fresh table JPEG at low detail. All targets are always offered. The browser camera selection is independent. No video is streamed. Allow a final `done` call after the last skill. **Reported done** is an unverified claim. Use [offline grading](vision.md#check-a-mission-afterward) to check it.
- A new or replacement goal allows 12 decisions by default. Set `--max-decisions` from 1 to 50. SDK retries are disabled. Each decision has a 1,024 output-token cap and a 25-second SDK timeout. This limits requests per goal, not total account spend. Quotas and errors stop the mission. A slow in-flight request can delay planning for a replacement goal.
- Requests set `store=false`. The live loopback state endpoint shows the current goal to connected local clients. The simulation trace records mode, interpreted goals, skill outcomes and decision latency. It omits free-form mission text, raw model replies and credentials. Keep the server private. Local processes can access it.
- The model interprets natural language. A wrong interpretation can still pass a physical grade. Review the displayed goals and stop if needed.

## Local mission API

An API-enabled server accepts these loopback writes with the `X-Taku: dashboard` header and JSON content type. Read `controller.generation` from `GET /state` before each change. Substitute that number for `N` below.

| Request | JSON body |
| --- | --- |
| Start or replace | `POST /mission` with `{"goal":"Put blue in teal","generation":N}` |
| Stop | `POST /mission/stop` with `{"generation":N}` |
| Hand off | `POST /controller` with `{"mode":"skydive","generation":N}` |

The controller generation changes on handoff, replacement and stop. The scene revision protects individual skill requests. The worker snapshots measured state under the simulation lock, releases it for image capture and network I/O, then checks generation, revision and the observation again before dispatch. Stale decisions are discarded. The controller rejects competing direct skill submissions in OpenAI mode. Repeated actions that failed twice are blocked.

Each request is independent. The server offers strict `pick`, `place`, `done` and `blocked` functions. Only the state-assisted baseline filters tools by scene. The first actionable response declares destinations for all three colors. Unrequested blocks use `skip`. The runtime locks this mapping, rejects unrelated picks, destinations outside the declared plan and impossible capacity. In vision mode the model must infer which block is held. No API tool can write a pose, request a reset or issue a sequence.

## Troubleshooting and validation

| Symptom | Check |
| --- | --- |
| OpenAI API is disabled | Start the server with `--controller openai`. |
| API auth, access or model | Check the key's project and model permissions. Restart to change credentials. |
| API limit | Check project quota, credits and rate limits before resubmitting. |
| API timeout or connection | Check network access to the API. Inspect the actual scene before retrying. |
| Camera timeout | Verify the live view, or relaunch without `--vision`. |
| Blocked or goal unverified | Review the held block, destination capacity and interpreted goal. Rephrase or switch to manual. |

`uv run pytest -q tests/test_orchestration.py` sends real SDK requests to an in-memory test transport and uses the MuJoCo workcell. `uv run --with playwright python scripts/browser_smoke.py` exercises the live dashboard with a test planner and a real camera snapshot. Neither test contacts a paid model or launches Skydive. Live-agent performance must be measured separately.
