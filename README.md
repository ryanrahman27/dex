# Taku Live

**Give an agent a robot with reusable skills. Mix two records, tune an instrument, connect a cable, assemble a console or sort moving trays.**

## Two hands on the mix | Astra 6.3 and Isaac Sim 6

> Start B, match it to A by ear with the pitch slider, crossfade to 50% B once aligned, scratch B twice, then finish at 100% B.

[![Taku operating the jog wheel and the crossfader together](docs/media/taku-duet.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-duet.mp4)

[Watch with sound](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-duet.mp4) · [Use your music](docs/duet.md) · [Continuous Astra direction](docs/duet.md#continuous-astra-direction) · [Astra decisions](benchmarks/duet/report.json) · [Six record pairs](benchmarks/duet/trials.json)

Astra directed a 108-second set from audio clips and live camera views. The left hand adjusted the pitch fader and nudged the incoming jog wheel. The right moved the crossfader. Playback follows measured controls with both Sync buttons disabled. Replaying those inputs reproduced the stereo samples exactly. The [benchmark](docs/duet.md#results) covers simultaneous motion, timing and two failures that changed the controller.

Run `uv run python -m taku_live.console_live` and open [the replay monitor](http://127.0.0.1:8794). The soundtrack uses “Enter the Party” and “EDM Detection Mode” by [Kevin MacLeod](https://incompetech.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The excerpts were repitched, scratched and mixed.

## Earlier single-arm set | Astra 6.3, audio feedback and a learned scratch

> Start B, match it to A by ear with the pitch slider, crossfade to 50% B once aligned, scratch B twice, then finish at 100% B.

[![Taku controlling two decks from audio and vision](docs/media/taku-listening.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-listening.mp4)

[Watch with sound](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-listening.mp4) · [Listen to the WAV](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/benchmarks/listening/master.wav) · [Run a live set](docs/listening.md) · [Decisions and physical readings](benchmarks/listening/report.json)

Astra received rolling audio clips, live cameras and meter readings. It asked for two more listens while Taku adjusted the tempo. A trained wrist policy reversed the platter twice. The arm completed all five gestures in Isaac Sim 6. The mixer streamed 48 kHz stereo throughout. The film re-renders the recorded poses on the audio clock.

Run `uv run python -m taku_live.console_live --replay benchmarks/listening` from the repository and open [the replay monitor](http://127.0.0.1:8794). For a new performance, see [live setup and limitations](docs/listening.md#play-a-new-set).

“Enter the Party” and “EDM Detection Mode” by [Kevin MacLeod](https://incompetech.com/) are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The excerpts were repitched, scratched and mixed.

## Earlier two-deck demo | Hardware Sync

> Play B, beatmatch it to A, blend to 45% B, scratch B twice, turn A's filter to +32 degrees, then crossfade all the way to B.

[![Taku mixing two tracks in Isaac Sim](docs/media/taku-decks.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-decks.mp4)

[Watch in 1080p with sound](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-decks.mp4) · [Load your own tracks or prompt Astra](docs/performance.md) · [Astra plan](benchmarks/performance/plan.json) · [Measured results](benchmarks/performance/tuned/score.json)

Astra chose six moves. The arm pressed Sync to align 128 BPM with 120, moved the crossfader, scratched the incoming track and finished on B. The mixer reads the physical controls at 30 Hz. All 17 worked across three recorded sequences. The [guide](docs/performance.md#what-is-learned) explains the learned RGB and motor skills, fixed panel layout and automatic beat grid.

Run `uv run python -m taku_live.console_decks` from the checkout and open [the player](http://127.0.0.1:8792) to remix the recorded gestures with two WAV files. New arm motion requires Isaac Sim.

## The listening room | Astra 6.3 and RGB skills in Isaac Sim 6

Ask Taku to patch in a deck, blend two tracks, tune a filter and hit record. Astra planned this take from one instruction and a survey image. The arm used RGB feedback to operate four physical controls. Their measured motion drives the stereo mix.

[![Taku at the DJ booth](docs/media/taku-astra.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-astra.mp4)

[Watch the set](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-astra.mp4) · [Skills vs. generated code](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-compare.mp4) · [Prompt your own take](docs/booth.md) · [Recordings](benchmarks/booth)

In one matched comparison the RGB skills passed all four checks. Astra's direct motion program passed three and missed the dial. [See the timing and limitations](docs/booth.md#one-comparison-two-interfaces). Run `uv run python -m taku_live.console_booth` and open [the replay dashboard](http://127.0.0.1:8790) to hear both clips without a GPU or API key.

## Signal chain | RGB control in Isaac Sim 6

A Taku arm seats a guided plug, sets the fader, turns the dial and presses record. Watch the wrist images and seven joint commands beside the RTX footage. The released take uses a local plan. The [Astra adapter](docs/rgb.md#give-astra-a-request) can select the sequence and targets from language and an optional photograph.

[![Taku operating the four controls with RGB feedback](docs/media/taku-rgb.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-rgb.mp4)

[Watch in 1080p](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-rgb.mp4) | [Run and retrain](docs/rgb.md) | [Measured results](benchmarks/rgb) | [Checkpoints](src/taku_live/checkpoints/rgb)

The video shows the original RGB controller. After tuning, the adaptive controller with recovery completed **6/6 new trials** across three console designs. [See the camera images and failure analysis](docs/rgb.md#how-well-did-it-transfer).

## Earlier depth baseline | Isaac Sim 6

Watch a Dyna Taku use camera depth and joint feedback to seat a guided plug, move a fader, turn a dial and press record in one continuous PhysX run. The film uses RTX path tracing. The [Isaac guide](docs/isaac.md) explains the learned controllers, the calibrated vision system and the parts of the sequence specified by hand.

[![The Taku arm at a studio console, with close-ups of the four controls](docs/media/taku-isaac.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-isaac.mp4)

[Watch the 1080p film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-isaac.mp4) · [Run in Isaac](docs/isaac.md) · [Recorded poses and scores](benchmarks/isaac) · [Source](experiments/isaac)

## Desktop experiments

The earlier desktop dashboards use **MuJoCo 4.0.1**. Give the OpenAI API a task in plain language, use local controls, or hand the dashboard to Skydive on a supported desktop. The robot handles motion and contact checks locally.

[![Taku Live sorting bench with live MuJoCo video and skill controls](docs/media/dashboard.png)](docs/media/sort-seed42.mp4)

[Watch the adaptive pick film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/adaptive-pick.mp4) · [OpenAI API](docs/openai.md) · [Skydive](docs/skydive.md) · [Architecture](docs/architecture.md) · [Train policies](docs/training.md) · [Results](benchmarks/README.md)

## Run the desktop dashboard

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. Run these commands from a terminal. The first setup downloads Python 3.12, the locked dependencies and approximately 68 MB of verified robot assets.

```sh
git clone https://github.com/ryanrahman27/taku-live.git
cd taku-live
uv sync --locked
uv run python scripts/fetch_assets.py
uv run taku serve --seed 42
```

Open [the local dashboard](http://127.0.0.1:8000). Select **Pick → Blue → Execute skill**. Wait for **Succeeded** and check the gripper. Select **Place → Left bin · Teal → Execute skill**. Try moving the same block to the other bin. **Cancel & hold** interrupts a skill without resetting the scene. Stop the server with Ctrl+C.

The dashboard, video export and RGB experiments need a working OpenGL context. State-based training and evaluation also work without a display. Local runs require no cloud credentials.

### Find and turn a knob with the full arm

[![Taku turning a raised, tilted knob with a learned seven-joint controller](docs/media/taku-joint.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-joint.mp4)

Start the [full-arm viewer](http://127.0.0.1:8018) after fetching the assets above.

```sh
uv run --locked taku arm-dial --serve --port 8018
```

Set **Goal °** to **45** and click **Randomize**. The seven-joint right arm starts away from the knob. It finds the center in an overview image, refines the approach through its palm camera, grasps the knob and turns it by friction. Try **Long turn** for a 152° move with a regrasp. Use **Knock dial** and **Run arm** to test a disturbance.

The default controller predicts joint changes directly. It uses a calibrated RGB-D image, palm RGB and hand sensors. The reach and withdrawal networks run without waypoints or a runtime IK solver. A PPO policy controls the grasp and turn. Fixture height, shaft tilt and camera mounts vary with the seed. In 512 held-out simulated trials the arm finished within 5° every time, including 96 trials with a 5 mm fixture shift during approach.

[Watch the 18-second demo](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-joint.mp4) · [What is learned, limits and training](docs/joint-dial.md) · [Trial results](benchmarks/joint/summary.json) · [Fixed-height baseline](docs/arm-dial.md)

### Markerless dial control with an isolated wrist

[![A simulated gripper turning a dial beside the policy camera and angle measurements](docs/media/selector.jpg)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/selector.mp4)

Try the **Isaac Lab trained wrist and gripper policy** locally in MuJoCo 4. It takes a fresh camera reading and hand measurements every 1/30 simulated second. The dial rotates through pad contact. This experiment starts with the wrist aligned above the shaft.

```sh
uv run --locked taku rotary --serve --kick --shift --locate --port 8017
```

Open the [dial viewer](http://127.0.0.1:8017). Leave **Shift camera 5 mm** enabled, toggle **Locate center**, and run the same target twice. Try **Blank the camera** as a control. The viewer computes the entire trial locally before replay.

[Path-traced replay](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/selector.mp4) · [Learned components and limits](experiments/rotary/README.md) · [GPU results](benchmarks/rotary/isaac.json) · [Local transfer](benchmarks/rotary/shifted.json)

### Contact lab

The older full-arm bench below uses colored visual references, programmed motion sequences and fitted control parameters. The markerless experiment above runs separately.

[![Taku driving the instrument bench](docs/media/instrument.png)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/instrument.mp4)

[Watch a measured rollout](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/instrument.mp4) · [Primitive API and training](docs/instrument.md) · [Evaluation](benchmarks/README.md#instrument-bench)

```sh
uv run --locked taku instrument --serve --port 8015
```

Open [Contact Lab](http://127.0.0.1:8015) and try **Cycle**. The robot grips a rotating crank, tunes a fader on an angled track and inserts a plug with a flexible lead. **Recover** adds physical disturbances and missing image data. Use `dial 75, plug in, fader 17, plug out, dial 35, plug in` to set your own sequence. Each step builds on the last.

For language orders, run `uv run --locked taku instrument --serve --port 8016 --controller openai --model gpt-6.3-astra`. Each nonempty instruction makes one paid request. The language planner selects setpoints. A local controller composes the motion primitives and checks the camera after release.

### Assembly workshop

[![Taku carrying a red switch module from an open drawer toward a console](docs/media/workshop.png)](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/workshop.mp4)

[Watch the workshop film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/workshop.mp4) · [Skill dictionary, prompts and training](docs/workshop.md) · [Rollout log](benchmarks/workshop/release.json)

```sh
uv run --locked taku workshop --serve --port 8012
```

Open [Studio 03](http://127.0.0.1:8012) and select **Build** or **Rewire**, then **Run work order**. The robot grips the green drawer handle, retrieves the switch modules, seats their stems in the numbered sockets, closes the drawer and presses the spring-loaded test switch. Rewire starts with three misplaced modules and takes 15 skills.

For language planning, run `uv run --locked taku workshop --serve --port 8013 --controller openai --model gpt-6.3-astra`. Open [the prompt-enabled workshop](http://127.0.0.1:8013). Each nonempty instruction makes one paid request. The model specifies the skill sequence. Local checks reject an invalid schedule before movement.

### Tower of Hanoi

[Watch the uncut transfer at 2×](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/hanoi.mp4) · [Prompts, training and limitations](docs/hanoi.md) · [Physical evaluation](benchmarks/hanoi/release.json)

```sh
uv run --locked taku hanoi --serve --port 8009
```

Open the [stacking dashboard](http://127.0.0.1:8009), select **Tour**, then **Start new scene**. The robot rebuilds the tower on C, then B, then A in one uninterrupted episode. A local planner reads the board from RGB after every transfer and chains height-conditioned lift and stack policies. **Reorder** splits the tower, changes the order of the pieces across the stations and rebuilds it. To enable paid natural-language goals, add `--controller openai --model gpt-6.3-astra`.

The local planner and policies passed 180/180 randomized simulation missions on two held-out piece profiles, including 36 tours of 42 skill calls each. The workcell uses fixed colors, three known station regions and an independent simulator check at every handoff.

### Reactive pick and place

[Watch two full-speed transfers](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/reactive-transfer.mp4) · [Training and evaluation](docs/reactive.md) · [Results and failure cases](benchmarks/README.md#reactive-transfers)

```sh
uv run --locked taku demo --reactive --moving-trays --seed 42
uv run --locked taku serve --reactive --moving-trays --port 8007
```

On the [local dashboard](http://127.0.0.1:8007), select **Table** and look for **REACTIVE**. Pick blue, place it in teal and watch the tray slide during the reach. Put green in the same tray to see the policy choose the remaining space. The arm can withdraw and reacquire a disturbed object, track a moving tray and decline to open over a full one. The actor sends a single command every 40 ms of simulation time from RGB and joint measurements. Omit `--moving-trays` to use the standard layout.

The controller passed [384/384 fresh simulation tasks](benchmarks/README.md#release-evaluation), including 48 three-object chains and 48 full-tray refusals. The tests use a calibrated tabletop, distinct colors, two known tray designs and a scripted caller. For API orchestration with the same skills, add `--controller openai --model gpt-6.3-astra` and choose an available port. Only API missions require billing.

### Adaptive picking from two cameras

```sh
uv run taku demo --adaptive --seed 42
uv run taku serve --adaptive --port 8006
```

On the [local dashboard](http://127.0.0.1:8006), look for **DUAL RGB**. Pick a color, then place it in a tray. The new pick actor reads simultaneous external and wrist images, the requested appearance and arm encoders. It can correct a reach during descent and retry once after an empty grasp. The existing direct policy handles placement. Use `--controller openai --model gpt-6.3-astra` for API planning or `--controller skydive` for desktop control.

The [randomized workcells](docs/adaptive.md) vary object shape, dimensions, mass, friction, appearance, camera position and the starting arm pose. They run separately from the standard sorting dashboard. The new policy passed [125 of 128 combined stress trials](benchmarks/README.md#adaptive-picking), including two second attempts. The target must be visually distinctive. Placement still assumes fixed trays.

### Direct joint control from live RGB

```sh
uv run taku demo --direct --seed 42
uv run taku serve --direct --port 8005
```

Open [the direct controller](http://127.0.0.1:8005) and choose **Policy RGB**. Try **Pick → Blue**, then **Place → Left bin · Teal**. Every 40 ms of simulation, a recurrent network reads the image, joint positions and velocities, finger gap, target and elapsed skill time. It predicts seven joint positions, a gripper command and a stop score. Both skills share a camera encoder. A separate planner chooses the order of the skills.

The [bundled policy](src/taku_live/checkpoints/direct/direct.npz) learned from demonstrations followed by eight on-policy actor-critic updates. It completed 20/20 reference sorts from the standard starting pose with three colored blocks and two fixed trays. Its timing closely follows the demonstrations.

[Watch the sort](docs/media/direct-seed42.mp4) · [See the policy viewpoint](docs/media/direct-camera-seed42.mp4) · [Training and limitations](docs/direct.md) · [Live versus frozen camera trials](benchmarks/README.md#direct-joint-control)

### Continuous visual feedback with inverse kinematics

```sh
uv run taku demo --servo --seed 42
uv run taku serve --servo --controller openai --model gpt-6.3-astra --port 8002
```

Open [mission control](http://127.0.0.1:8002) and select **Policy RGB**. The local controller reads a new 128 × 128 image and seven joint encoders every 40 ms of simulated time. A trained convolutional network estimates the next horizontal correction. The robot tracks the target during approach and holds its last reliable estimate during contact. Each update emits one command. The high-level planner only runs between skills.

For a local session without an API key use `uv run taku serve --servo`. For desktop control add `--controller skydive`. [How training, reaction time and the single-frame comparison work](docs/servo.md).

### Single-frame vision baseline

Run a local six-skill sort first. Then start a separate interactive session with Astra.

```sh
uv run taku demo --vision --seed 42
uv run taku serve --vision --controller openai --model gpt-6.3-astra --port 8002
```

Open [the vision dashboard](http://127.0.0.1:8002). The planner gets a fresh table image, your instruction, its declared goals, a fixed skill menu and recent outcomes. The two skills use a calibrated overhead RGB image and arm encoders. Each has its own trained neural network. **Reported done** is the model’s assessment. Use `uv run taku grade runs/<session>` to score its claims offline.

For local buttons run `uv run taku serve --vision`. For desktop control add `--controller skydive`. All three paths use the same visual policies. [See the observation boundary, checkpoints, training and limitations](docs/vision.md).

### Use the simulator-assisted baseline

Stop the manual server first. Run this command in an interactive terminal.

```sh
uv run taku serve --controller openai
```

The server reads `OPENAI_API_KEY` or prompts for a hidden, session-only [API key](https://platform.openai.com/api-keys). Open [the dashboard](http://127.0.0.1:8000), enter “Put blue and green in the left bin and red in the right bin” and click **Start mission**. This baseline sends measured state and a filtered action menu. The visual backends (`--vision`, `--servo`, `--direct` and `--adaptive`) switch to image-based planning. API usage is billed separately and capped at 12 model calls per submitted goal by default.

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
- **Direct motor policies.** The [RGB-to-joint actor](docs/direct.md) handles picking and placing without a runtime motion sequencer or inverse kinematics. The [original policies](docs/training.md) use episodic cross-entropy search within a hand-designed phase sequence.
- **Visual policies.** Two additional [neural checkpoints](src/taku_live/checkpoints/vision) completed 20/20 scripted sorts. Training reduced mean simulated duration from 26.75 to 24.65 seconds on the same camera-based controller.
- **Interruptible execution.** One owner at a time, revision checks, duplicate protection, explicit cancellation and timeouts. Four camera angles, a live timeline and replayable state traces.
- **Measured results.** The trained and classical backends each completed 20/20 scripted sorting trials and 10/10 scripted recovery trials on seeds 20000–20009. These are small, sim-state-assisted tests in one workcell. See [the full trial records and limitations](benchmarks/README.md).

## Where Skydive fits

The dashboard is the desktop interface. Give the goal and corrections directly to Skydive on a supported device. [The setup guide](docs/skydive.md) includes a starting instruction, a live change of plan, and a scoring protocol. Automated tests exercise the real SDK against simulated responses and switch controllers in Chrome while the robot holds a block. Live OpenAI model decisions and a live Skydive session remain unvalidated. The linked replay uses the scripted caller.

## Scope and next experiments

This release fixes the base, torso and left arm. Each bin has two slots. The three blocks share one mass and shape. The visual backend assumes a calibrated camera, stable colors and known table height. The original baseline reads simulator geometry and contacts.

1. Measure actual desktop orchestration, live correction latency and recovery with the same seeds.
2. Generalize placement to movable trays, train on repeated colors and occlusions, and test recovery from a dropped object during transport.
3. Add a drawer and a button with physical success checks, then validate navigation and carrying between stations before combining them into a coffee task.

See [contributing](CONTRIBUTING.md), [the local API](docs/architecture.md#local-api) and [third-party notices](THIRD_PARTY_NOTICES.md). Project code and bundled policy parameters are MIT licensed. Simulation only. This independent project has no hardware interface or affiliation with the upstream organizations.
