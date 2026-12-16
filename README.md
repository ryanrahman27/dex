# Taku Live

**Give an agent a robot with two learned skills. Change the task while the robot is working.**

Taku Live runs a simulated Dyna Taku in **MuJoCo 4.0.1**. Give the OpenAI API a task in plain language, use the manual controls, or hand the same dashboard to Skydive on a supported desktop. Each controller chooses one skill at a time. The robot handles motion and contact checks locally.

[![Taku Live sorting bench with live MuJoCo video and skill controls](docs/media/dashboard.png)](docs/media/sort-seed42.mp4)

[Watch the 15-second simulation replay](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/sort-seed42.mp4) · [OpenAI API](docs/openai.md) · [Skydive](docs/skydive.md) · [Architecture](docs/architecture.md) · [Train policies](docs/training.md) · [Results](benchmarks/README.md)

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Run these commands from a terminal. The first setup downloads Python 3.12, the locked dependencies and approximately 68 MB of verified robot assets.

```sh
git clone https://github.com/ryanrahman27/taku-live.git
cd taku-live
uv sync --locked
uv run python scripts/fetch_assets.py
uv run taku serve --seed 42
```

Open [the local dashboard](http://127.0.0.1:8000). Select **Pick → Blue → Execute skill**. Wait for **Succeeded** and check the gripper. Select **Place → Left bin · Teal → Execute skill**. Try moving the same block to the other bin. **Cancel & hold** interrupts a skill without resetting the scene. Stop the server with Ctrl+C.

The dashboard and video export need a working OpenGL context. Physics, training and evaluation run headlessly on a CPU. No cloud credentials, account or GPU are required for the local workflow.

### Give the robot a goal

Stop the manual server first. Run this command in an interactive terminal.

```sh
uv run taku serve --controller openai
```

The server reads `OPENAI_API_KEY` or prompts for a hidden, session-only [API key](https://platform.openai.com/api-keys). Open [the dashboard](http://127.0.0.1:8000), enter “Put blue and green in the left bin and red in the right bin” and click **Start mission**. The model receives measured state, selects one available action and sees the outcome before choosing again. Add `--vision` to include a table image. API usage is billed separately and capped at 12 model calls per submitted goal by default.

Use **Replace goal** with a complete revised instruction or **Stop & hold** to interrupt. To hand off, select **Controller → Skydive** and give the remaining goal to the desktop app. The workcell and checkpoints stay loaded. The switch cannot launch or grant access to Skydive. [Read the setup and data flow guide](docs/openai.md).

### Run the same experiment without a browser

```sh
uv run taku inspect
uv run taku demo --seed 42 --out runs/first
uv run taku replay runs/first --camera wrist
uv run taku demo --reverse --classical
uv run taku evaluate --seed 20000 --count 10
uv run pytest -q
```

Choose a new output directory for each recorded episode. Use `--video` with `demo` to encode an overview immediately. The scripted caller selects six atomic actions. Its final grade comes from the settled positions of all three blocks.

## What works today

- **Physical manipulation.** Seven dynamic arm joints, a coupled parallel gripper, free rigid blocks and two open trays. Blocks move under gravity and contact. There are no scripted attachments.
- **Two learned policies.** Separate [pick and place checkpoints](src/taku_live/checkpoints) trained by episodic cross-entropy policy search. Each policy learns feedback weights and motion parameters within a hand-designed phase sequence. A classical baseline uses the same controller.
- **Interruptible execution.** One owner at a time, revision checks, duplicate protection, explicit cancellation, timeouts and verified terminal events. Three camera angles, a live timeline and replayable state traces.
- **Measured results.** The trained and classical backends each completed 20/20 scripted sorting trials and 10/10 scripted recovery trials on seeds 20000–20009. These are small, sim-state-assisted tests in one workcell. See [the full trial records and limitations](benchmarks/README.md).

## Where Skydive fits

The dashboard is the desktop interface. Give the goal and corrections directly to Skydive on a supported device. [The setup guide](docs/skydive.md) includes a starting instruction, a live change of plan, and a scoring protocol. Automated tests exercise the real SDK against simulated responses and switch controllers in Chrome while the robot holds a block. Live OpenAI model decisions and a live Skydive session remain unvalidated. The linked replay uses the scripted caller.

## Scope and next experiments

This release fixes the base, torso and left arm. Policies read simulator geometry and contacts. Each bin has two slots. The three blocks share one mass and shape. Contact or alignment failures can still occur outside the tested domain.

1. Measure actual desktop orchestration, live correction latency and recovery with the same seeds.
2. Expand training across block sizes, mass, friction and starting arm poses. Test a camera-conditioned policy with separate perception and grading inputs.
3. Add a drawer and a button with physical success checks, then validate navigation and carrying between stations before combining them into a coffee task.

See [contributing](CONTRIBUTING.md), [the local API](docs/architecture.md#local-api) and [third-party notices](THIRD_PARTY_NOTICES.md). Project code and bundled policy parameters are MIT licensed. Simulation only. This independent project has no hardware interface or affiliation with the upstream organizations.
