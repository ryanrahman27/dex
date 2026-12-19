# Dex

**Dex is a two-armed robot DJ in Isaac Sim 6.** The name sounds like “decks” and comes from dexterity. Astra 6.3 listens to the mix and calls one gesture at a time. Dex finds the controls in RGB, checks the beat in its headphones and moves the simulated knobs, buttons, wheel and fader. Their measured travel drives the audio.

[![Dex at a two-deck controller. Click to play the full set.](docs/media/bass-swap.jpg)](https://github.com/ryanrahman27/dex/raw/refs/heads/main/docs/media/bass-swap.mp4)

[Watch the full set with sound · 1:41 · 33 MiB](https://github.com/ryanrahman27/dex/raw/refs/heads/main/docs/media/bass-swap.mp4) · [Run it](#run-it) · [Architecture](#architecture) · [Learned vs programmed](#what-is-learned) · [Reproduce in Isaac](#run-a-new-set-in-isaac) · [Inspect the data](benchmarks/bass-swap/)

**Watch the hands at 0:41.** With both records playing and the crossfader near the middle, one hand removes the bass from A while the other brings it back on B. The two filters move together for 12 control steps. Listen for the low end changing sides while the rest of the mix stays up.

The film is a 60 fps RTX render of a recorded live session. We replaced the commercial tracks with two original practice tracks for the public video, running them through the same recorded controls. Astra heard the original music. The [session log](benchmarks/bass-swap/report.json), [audio verification](benchmarks/bass-swap/audit.json) and [arm traces](benchmarks/bass-swap/) let you inspect the take separately from its soundtrack.

## Run it

Choose how much of the experiment to repeat.

| Goal | What runs again | Requirements |
| --- | --- | --- |
| [Rebuild the mix](#rebuild-the-mix-on-cpu) | The audio engine, using the recorded motions and timing. Video frames are reused. | CPU, Git and uv |
| [Recover the original audio](#use-the-original-recordings) | The original intro edit and the same mixer, with a PCM hash check | Your own matching recordings |
| [Rehearse the eight requests](#rehearse-without-an-api-key) | Fresh cameras, policy inference, contacts, audio feedback and physics | Linux RTX machine with Isaac Sim |
| [Direct a set with Skydive](docs/skydive.md#direct-a-live-dj-set) | A desktop operator chooses one gesture at a time from the camera views and deck meters | Same GPU setup and an eligible desktop session |
| [Let Astra direct a new set](#let-astra-direct-a-new-set) | All of the above plus new musical decisions | Same GPU setup and paid model access |
| [Render or audit the motion](#verify-and-render) | Full arm clearance checks on CPU, optional new camera render on GPU | Robot meshes, Isaac only for rendering |

<details>
<summary>Updating an existing checkout to Dex</summary>

Run these commands from the existing project root. You can keep the current directory name.

```sh
git remote set-url origin https://github.com/ryanrahman27/dex.git
git pull --ff-only
uv sync --locked
```

The Python package and CLI are both `dex`. Use `uv run --locked python -m dex.console_live` for the listening room and `uv run --locked dex --help` for the desktop tools. The dashboard header is now `X-Dex`. The SSH helper uses `DEX_DECKS` and `DEX_MANUAL`.

Update the GPU checkout to the same commit. The default worker paths are `/workspace/dex` and `/workspace/dex-runtime/isaac-env.sh`. If your existing worker lives elsewhere, pass `--remote-root` and `--remote-env` explicitly to the Python launcher. The underlying Dyna Taku meshes, checkpoint formats and saved motion traces are unchanged.

</details>

### Rebuild the mix on CPU

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Run from a terminal. The project pins Python 3.12 and locks the client dependencies. No API key, song downloads, robot assets or Isaac installation are needed for this step.

```sh
git clone --depth 1 https://github.com/ryanrahman27/dex.git
cd dex
uv sync --locked
uv run --locked python -m experiments.isaac.duet_demo --out runs/practice
```

Open **`runs/practice/mix.mp4`**. You also get `master.wav` at 48 kHz stereo and `replay.json`. Use a fresh `--out` directory each time. The program refuses to overwrite a take.

Expect **101.4 seconds, 9 mechanism checks and 12 paired filter ticks**. The practice pair should report `matches_original_audio: false`. That field compares the generated PCM with the private commercial mix. The practice tracks are [synthesized from scratch](experiments/isaac/duet_audio.py) at 120 BPM. They share the reference beat spacing but have a different arrangement. Replaying actions on them measures whether the mixer reproduces the recorded moves. Only a fresh run can show how Astra responds to those sounds.

### Use the original recordings

The reference session put **I Adore You** by HUGEL, Topic and Arash featuring Daecolm on A, and the **Move** version featuring Camila Cabello by Adam Port, Stryv, Keinemusik, Orso and Malachiii on B. Supply your own authorized copies of the matching edits, in that order. Start with the unextended files.

```sh
uv run --locked python -m experiments.isaac.duet_demo --tracks "/music/I Adore You.mp3" "/music/Move.mp3" --out runs/reference
```

The [preparation code](experiments/isaac/duet_audio.py) decodes stereo float32 at 48 kHz. We deliberately gave B a longer drum intro. Starting at 0.354 s, the edit alternates two four-second regions beginning at 0.354 and 8.354 s, eight regions in total, with 27 ms crossfades. Then the original resumes from 0.354 s. This adds **32 seconds** before the live set begins. The cues are 24 s on A and 8.388 s on the prepared B. A separate loop is engaged and released by the robot during the set.

For a new performance, add [`--short-intro`](docs/skydive.md#bring-in-the-opening-vocal-sooner) to the live dashboard’s `--reference-pair` command. It cues the prepared B track at 32.388 s, equivalent to 0.388 s in the original file. This skips 24 seconds of extra drums while keeping the same loop audio and pre-roll for analysis. The original benchmark retains its recorded cues.

The reference inputs have 10,276,781 and 10,192,771 stereo frames respectively **after** preparation. `matches_original_audio: true` means the reconstructed 16-bit PCM matches the [reference SHA-256](benchmarks/bass-swap/audit.json) byte for byte, before AAC encoding. Different masters, leading silence, encoder padding or decoder builds can change the hash. A false result still leaves the local preview available. Keep recordings and outputs in `runs/` or outside the checkout.

## Architecture

The controller separates **what to do musically**, **how to move**, and **what sound the instrument makes**. The language model can ask for a 26° filter cut. It has no operation that sets the filter gain directly.

```mermaid
flowchart TD
    A["Astra 6.3 · next gesture"] -->|one validated request| B["Local session and gesture scheduler"]
    B -->|target or revision| C["Isaac worker · skill state machines"]
    D["Overhead RGB, wrist RGB and robot encoders"] --> E["Learned perception, reach, contact and motor models"]
    C --> E
    E -->|joint and jaw targets| F["PhysX · two arms and a movable deck"]
    F --> D
    F -->|measured instrument travel| G["Local two-deck audio engine"]
    G -->|overlapping master clips and initial cue| A
    G -->|separate headphone channels| H["Beat, phase and intro estimates"]
    H -->|pitch, nudge, timing and readiness| B
    B -->|history and estimated state| A
    F -.-> I["Recorded poses, scoring and offline film"]
```

| Clock | Work done | Source |
| --- | --- | --- |
| Musical decisions | In reactive mode the session can start a new request about every 1.5 s, with one request in flight. Latency and available actions affect the interval. | [Session](src/dex/console_session.py) · [model contract](src/dex/console_conductor.py) |
| Audio | Every 50 ms the local mixer renders 2,400 stereo samples at 48 kHz, consuming any new instrument measurements. Music keeps playing between worker packets. | [Radio](src/dex/console_radio.py) · [headphones](src/dex/console_headphones.py) |
| Motion | Each arm receives one incremental target for seven joints and two jaws at 30 Hz of simulation time. Six physics substeps per target give 180 Hz. | [Worker](experiments/isaac/listening_worker.py) · [two-arm controller](experiments/isaac/duet.py) |
| Film | Offline interpolation and camera cuts on the recorded audio timeline produce 60 frames per second. | [Pose clock](experiments/isaac/film_motion.py) · [RTX renderer](experiments/isaac/performance_film.py) |

The physics clock can run slower than wall time. The film uses the arrival times of measurements, including pauses, to keep sound and motion together. It uses interpolated body poses and authored cameras. It does not run a second policy or present the live dashboard frame rate as 60 fps.

### Follow one gesture through the system

![Close view of the two grippers on separate filter knobs during the bass exchange](docs/media/paired-filters.jpg)

1. **Listen.** In the featured `--sensory --by-ear` mode Astra gets overlapping master audio, normally the last four seconds, plus a short B cue at the start. Its context includes estimated playback, previous requests, the active and proposed gesture, remaining calls and an estimated intro countdown when available. The robot uses cameras locally. This take sent **zero images** to Astra.
2. **Choose.** The only model tool is `gesture`. At the midpoint it returned `{"control":"bassSwap","value":26}`. This mode explicitly asks for a smooth A-to-B transition, separated leads and a two-handed bass exchange. The instructions recommend preparing B, matching and pausing near halfway. The model chooses when to act and the individual targets within that brief.
3. **Validate.** The [validator](src/dex/console_conductor.py) accepts one typed action per response. A paired cut must be 21–29°. The [scheduler](src/dex/console_session.py) checks that B is the matched follower, prior requests put the fader near center and cut B, and the exchange has not already happened. These checks use the request history and the listener’s estimate. A released request can still miss its physical target.
4. **Acquire.** Each hand approaches its own estimated knob location, observes the wrist view, closes and checks its grip. The pair waits for a beat check. A low-confidence survey or insufficient estimated separation can stop the operation.
5. **Turn.** Both arms use the shared dial reader and feedback controller. A aims for +26° and B aims for center. The crossfader stays where the previous gesture left it. The measured results were **+24.73°, −0.89° and 49.22% B**.
6. **Hear and score.** Measured dial motion updates the filters. The next master clip contains the result. After release, an independent [scorer](src/dex/console_mix.py) checks whether the mechanisms actually moved together, settled near target and were released.

The [gesture vocabulary](src/dex/console_conductor.py) also includes play, cue, loop, echo, individual filters, pitch, jog, match, cross, listen and end. A pending gesture can be replaced. Selected active gestures accept [bounded revisions](src/dex/console_revisions.py) during execution. The recorded take used no in-flight revisions or scratches.

## What is learned

This is a **hybrid control system**. Learned models solve perception and local motion problems. Explicit code supplies the task structure, musical constraints, kinematics, timing and signal processing. There is no single end-to-end reinforcement learning policy from song and pixels to torques.

| Component | Learned part and training signal | Programmed part or assumption |
| --- | --- | --- |
| Musical direction | Hosted Astra 6.3 infers the next gesture from audio and context. No local fine-tuning. | The brief, tool schema, legal ranges, call budget, availability checks and dispatch rules are supplied. |
| Board survey | A [CNN](experiments/isaac/deck_net.py) predicts 15 control heatmaps and yaw from one 576 × 384 RGB frame. Two regressions fit pixel coordinates to workspace positions using rendered labels. A [crop network](experiments/isaac/deck_slider.py) reads slider positions. | Known board family, symbols, height classes, rail directions and limits. The pose estimate is cached. Confidence below 0.65 on a required detection can stop a run. |
| Close manipulation | [Wrist networks](experiments/isaac/rgb_control.py) read the local hand-to-control offset and dial orientation from 160 × 160 RGB crops. They train on simulated examples with labels. | Code schedules new views near descent and during turns, sets approach heights and decides when to grip, recover, release and retract. |
| Reach and joint motion | The [reach policy and motor map](src/dex/joint_policy.py) learn incremental reach commands, readiness and a local map from six motion components to seven joint increments. Training uses imitation and forward-kinematic error. | Known robot geometry, encoder feedback, mirrored left-arm coordinates, integration, bounds and joint drives. No open-loop action chunk is played during a live reach. |
| Contact | A small policy trained through [differentiable rollouts](experiments/console/train.py) shapes motion from residual error and jaw feedback. | The skill selects the axis, goal, speed limits, grip checks and retries. Press, slide, turn, hold and withdraw are explicitly sequenced. |
| Listening | A [pulse detector](src/dex/console_listen.py) trained on synthetic audio and a learned tempo adjustment model help estimate and correct beat mismatch. | Spectral analysis, phase tracking, confidence tests, preview registration, wheel commands and confirmation criteria are programmed. |
| Scratch | A separately trained scratch policy is available in the [listening experiment](docs/listening.md). | Gesture selection, timing limits and the simulated platter response are explicit. This film provides no scratch evaluation. |
| Sound, collisions and film | No learned model is required to rebuild the recorded master or verify the poses. | Contact simulation, player transport, filters, looping, mixing, clearance bounds, camera choreography and video encoding are implemented in code. |

### Who has access to ground truth?

* **Astra** hears sampled audio clips. It receives a summary of its own interaction and acoustic estimates. The sensory adapter withholds filenames, true tempos, transport positions, scene coordinates, mechanism scores and camera images. The model reviews overlapping clips at intervals subject to network latency.
* **The arm controller** gets RGB and proprioception. Simulated robot link transforms supply joint and finger encoder readings. The sensory path does not query ground-truth instrument poses, calibrated depth, segmentation masks or a success oracle to aim the hands. It does use fitted image-to-workspace mappings and known geometry. Calling this “RGB only” would omit the encoders and priors.
* **The local listener** gets independent pre-fader mono audio for A and B, including a preview of B in phrase-aware mode. It can hear a silent-in-the-master deck. This is more information than a listener to the public mix has.
* **The simulator, mixer and evaluator** know exact mechanism state. The audio engine needs it to turn physical travel into sound. Training uses ground-truth labels and evaluation uses true movement. These are software boundaries inside the application. They do not provide process isolation.

### How beatmatching and phrasing work

The [headphone controller](src/dex/console_headphones.py) listens over a rolling window of roughly seven seconds. It estimates tempo and phase, then asks the robot to move the pitch fader if needed and nudge the wheel. It waits for fresh audio to check the result. Hardware Sync is disabled. The pitch range is ±10%. Physical corrections can be slow.

With `--phrase-aware`, the [intro estimator](src/dex/console_phrase.py) auditions up to 48 seconds of B locally before play. It compares short tempo measurements and repeated musical textures. During the set it correlates recent headphone audio with the preview, including a possible repeat of the opening bar. With a confident registration and a tempo gap of at most 0.10 BPM it can skip the pitch fader and go straight to the wheel. That happened in this take. A three-second match on two near-120 BPM tracks says little about a large tempo change.

The controller budgets up to six bars for a full fade, capped at 14 seconds, reserving 4.5 seconds before a predicted arrangement change when possible. It can shorten the fade if the estimate arrives late. **The estimate detects a texture change.** It can mistake a new instrument for a vocal or miss a repeating voice. The prepared intro, cue selection and requested musical goal all helped separate these vocals.

The [mixer](src/dex/console_radio.py) uses equal-power crossfading. Positive filter turns high-pass the signal, negative turns low-pass it and a ±3° detent leaves it flat. In paired mode both decks use overlapping 100 ms windows with 50 ms hops and equal delay. The unfiltered headphone feeds remain available throughout.

## What happened in the featured take

The [decision log](benchmarks/bass-swap/report.json) records eight completed requests. The paired gesture produces two physical checks, so the score contains nine rows.

| Order | Astra request | Measured outcome |
| --- | --- | --- |
| 1 | `filterB 26` | Incoming high-pass reached +24.24° |
| 2–3 | `loopB`, `playB` | Both buttons travelled 9 mm. B started inside the intro loop. |
| 4 | `matchB` | Wheel-only alignment took 3.00 s including withdrawal. The worker records `alignB`. The pitch fader stayed put. |
| 5 | `cross 50` | Crossfader reached 49.22% B |
| 6 | `bassSwap 26` | Filter motion at 41.25–42.95 s. Both controls moved on 12 shared ticks. |
| 7–8 | `loopB`, `cross 100` | Loop released. B reached 99.5% at 61.10 s and settled at 100%. |

* **Listening.** [39 attempts](benchmarks/bass-swap/verification.json), four unanswered. Overlapping successful clips covered the audio through 63.75 s with no gap. The remainder is play-out after direction ended. The median request interval was 1.6 s.
* **Timing.** The [audit](benchmarks/bass-swap/audit.json) counts 31.65 s of matched overlap with both decks playing between 5% and 95% B, including the midpoint hold. Median absolute phase error was 3.25 ms by the listener’s own estimate and 11.57 ms against an approximate fixed 120 BPM grid. The latter assumes beat origins at 55 and 390 ms. Neither is a perceptual listening score.
* **Bass.** In the [two-second windows before and after](benchmarks/bass-swap/bass.json), the louder original channel in the 40–100 Hz band changed from A by 23.39 dB to B by 23.62 dB. These pre-limiter levels and the approximate incoming vocal at 74.1 s describe the private sources. The fade finished about 13 seconds before that entrance.
* **Clearance.** On the [recorded trajectories](benchmarks/bass-swap/clearance-report.json), the conservative cross-arm lower bounds were 11.48 mm in physics, 11.63 mm in the render and 36.47 mm during the swap. All nine mechanism checks passed.

### What generalizes?

The [visual benchmark](benchmarks/sensory/summary.json) randomizes layout, control size, button order, starting positions, camera, illumination and image noise. The survey trained on 3,000 boards. The wide-layout slider reader received 960 additional examples. The earlier compact-board evaluation found all 15 controls on 376/400 held-out normal images, 316/400 degraded images and 0/400 blank images. A detection required confidence ≥0.65 and XY error ≤12 mm.

The updated controller completed six fixed manipulations on 36/36 fresh simulated layouts and 12/12 additional dark, noisy layouts. Those trials excluded the paired filter gesture, music selection and Astra. Development failures and repeated seeds appear in the [full evaluation](docs/sensory.md#physical-evaluation). A single wide-board performance cannot establish a success rate on unseen controllers, music or real hardware. The system assumes a stationary board after the survey, familiar controls, a fixed torso and constrained joints.

## Run a new set in Isaac

The regular `.venv` runs the client, audio and tests. A **separate Python environment** runs Isaac and the vision networks. Keep both checkouts at the same commit when using two machines. The model weights are already in [checkpoints](src/dex/checkpoints/).

### Prepare the GPU host

The tested host used Linux, an NVIDIA L40S with working RTX/Vulkan, Python 3.12, Isaac Sim 6.0.0.1, CUDA PyTorch 2.11.0+cu130 and Pillow 12.1.1. These are the versions we used. Other hardware and driver combinations can affect timing and contact outcomes. Review the [Isaac installation and license instructions](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) before installing. Accept the license yourself if you agree. Allow time for the first headless launch to populate the renderer caches.

On the GPU host, start in the checkout root after `uv sync --locked`. Keep the client environment active only through `uv run`. The following commands use Bash.

```sh
uv run --locked python scripts/fetch_assets.py
uv run --locked python experiments/isaac/fetch_studio.py
uv venv --python 3.12 .venv-isaac
uv pip install --python .venv-isaac/bin/python --index https://pypi.nvidia.com \
  --index-strategy unsafe-best-match 'isaacsim[all,extscache]==6.0.0.1'
.venv-isaac/bin/python -c "import torch, PIL; print(torch.__version__, PIL.__version__); assert torch.cuda.is_available()"
```

If the last check fails, verify the GPU driver, Vulkan and the CUDA-enabled PyTorch build inside `.venv-isaac`. The [Isaac setup](docs/isaac.md#reproduce-on-linux) includes the root-container setting. You need the Taku meshes and studio textures on the GPU host. Song files and credentials stay on the client.

<details>
<summary>Using a remote GPU from Linux, macOS or WSL</summary>

Clone the same revision on the GPU host. The default remote checkout is `/workspace/dex`. Create `/workspace/dex-runtime/isaac-env.sh` on that host with the following contents, adjusting the path if necessary. The file is sourced before starting the worker. Keep its standard output empty so it cannot interfere with the worker protocol.

```sh
. /workspace/dex/.venv-isaac/bin/activate
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
```

On a shared GPU host with a small CPU quota, optionally add `export DEX_ISAAC_THREADS=4` to that file. This limits Isaac’s task scheduler and caps physics at two threads. Leave it unset for the original launch settings. Measure the timing on your host and check the new trajectory after changing worker settings.

Use an SSH alias with a verified host key and noninteractive key access. Test `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes my-gpu true` on the client. The [launcher](src/dex/console_booth.py) also supports `--remote-root`, `--remote-env` and `--port-ssh`. Remote paths must be absolute with no spaces. Replace `--isaac-python .venv-isaac/bin/python` with `--vm my-gpu` in the following commands. There is no need to expose the dashboard port on the GPU host.

</details>

### Rehearse without an API key

```sh
uv run --locked python -m experiments.isaac.duet_demo --isaac-python .venv-isaac/bin/python --out runs/rehearsal
```

Or run from a client connected to the remote worker.

```sh
uv run --locked python -m experiments.isaac.duet_demo --vm my-gpu --out runs/rehearsal
```

Only the eight high-level requests and seed 226 come from the reference. The hands must find, grasp, turn and release the controls again. The listener must re-estimate the beat from the practice tracks. The program verifies that the request sequence completed. **Read the worker’s `score.json` to check the actual mechanisms.** On one fresh L40S rehearsal with the generated tracks, all nine checks passed and both knobs moved on 11 shared ticks. The timing can vary.

### Direct a set from the desktop

Use `uv run --locked python -m dex.console_live --skydive --vm my-gpu` on the client and open [the live desk](http://127.0.0.1:8794). The dashboard waits for each decision. Skydive can operate it through the screen, or you can click the same buttons yourself. Dex listens to the cue channels locally and controls the arms. See the [typed prompt, operator limits and test procedure](docs/skydive.md#direct-a-live-dj-set).

Omit `--vm my-gpu` for a read-only chapter player with the public soundtrack. The featured performance was directed by Astra 6.3.

### Let Astra direct a new set

This step requires an account with access to `gpt-6.3-astra`. It can make **up to 64 paid requests per started set**, including failed attempts. OpenAI receives audio excerpts, the initial cue and interaction state. Use only material you may send. Skip this step if you only want the local reproduction.

```sh
uv run --locked python -m dex.console_live --isaac-python .venv-isaac/bin/python --sensory --phrase-aware --bass-swap --astra --by-ear --reactive --practice-pair --seed 226 --limit 64
```

1. Enter the key in the **masked terminal prompt**. If `OPENAI_API_KEY` is already set the client uses that instead. The launcher strips `OPENAI_*` variables from the worker environment.
2. Open [the local monitor](http://127.0.0.1:8794) and select **Start the set**. The musical brief comes from `--bass-swap`. Every new start has its own request budget. There is no guarantee of the same sequence.
3. To use the original edits, replace `--practice-pair` with `--reference-pair "/music/I Adore You.mp3" "/music/Move.mp3"`. For unrelated music use `--tracks "/music/A.flac" "/music/B.flac"` instead. That dashboard option uses the standard decoder without the demo-specific edit. Add `--intro-cue 12` to set B’s cue in seconds if desired.
4. Let the audio tail finish and inspect the result. Stop the server with Ctrl+C when done. Connection failures back off and count toward the limit. Four consecutive connection failures stop the set after the current movement.

The plain `console_live` command without a worker opens an [older recorded duet](docs/duet.md). The current paired demo needs the flags above for a fresh performance.

### Collect a new take

The client writes `master.wav`, `timeline.jsonl` and `report.json` under `runs/rehearsal/` or the dashboard’s `runs/radio/SESSION/`. The `job` field in the report identifies the worker folder `runs/radio/JOB/`. It contains `episode.json`, `arm-transforms.npy`, `score.json` and `worker.log`. Copy the first three files into the client session folder when the worker finishes. Keep raw sessions private because they can contain camera frames, audio and model inputs.

For example, after the remote rehearsal run the following on the client in Bash. Adjust the remote checkout path for your machine.

```sh
uv run --locked python scripts/fetch_assets.py
JOB=$(uv run --locked python -c 'import json; print(json.load(open("runs/rehearsal/report.json"))["job"])')
for file in episode.json arm-transforms.npy score.json; do
  scp "my-gpu:/workspace/dex/runs/radio/$JOB/$file" runs/rehearsal/
done
uv run --locked python -m experiments.isaac.duet_benchmark runs/rehearsal
uv run --locked python -m experiments.isaac.arm_clearance runs/rehearsal
```

For a live Astra session also run `uv run --locked python -m experiments.isaac.verify_direction runs/radio/SESSION` using the complete private log. This verifies the model-facing audio hashes and dispatch history. The public copy omits the original audio and cannot repeat that part of the audit.

## Verify and render

### Audit the public recording on CPU

```sh
uv run --locked python -m experiments.isaac.duet_benchmark benchmarks/bass-swap
uv run --locked python scripts/fetch_assets.py
uv run --locked python -m experiments.isaac.arm_clearance benchmarks/bass-swap --film benchmarks/bass-swap
```

The first command requires a complete bimanual episode, checks each measured control against the audio timeline and scores the physical actions. The second downloads and verifies the pinned Taku meshes. The third checks both physics and rendered transforms. On Linux, add an independent triangle test with the optional FCL package.

```sh
uv run --locked --with python-fcl python -m experiments.isaac.arm_clearance benchmarks/bass-swap --film benchmarks/bass-swap --triangles
```

The original compact layout allowed wrist and jaw intersections. In the featured version we moved each module outward by 50 mm, added convex link colliders alongside the fingertip shapes, required 185 mm estimated spacing for paired grasps and checked proposed poses against a 5 mm cross-arm margin.

The [swept check](experiments/isaac/arm_clearance.py) bounds all 81 opposing link pairs over each interval under linear translation and shortest-arc rotation. It fails on an inconclusive interval. The [triangle test](experiments/isaac/mesh_audit.py) found zero intersections across 387 tested pairs at each of 6,870 physics samples and 6,084 rendered samples. It includes non-adjacent links and the fixed robot body. Adjacent joints, intentional hand-to-control contact and arbitrary scene collisions are outside this claim. The audit applies to one simulated trajectory and offers no hardware safety guarantee.

### Render new camera frames

From the GPU checkout, first create `runs/practice/master.wav` with the [CPU replay](#rebuild-the-mix-on-cpu) or copy it over. Install FFmpeg with H.264 and AAC support. Use a new frame directory with room for 6,084 JPEGs. For a quick preview, append `--scout 41.9 49.6` to the render command and use a separate output folder.

```sh
PYTHONPATH="$PWD/src" .venv-isaac/bin/python experiments/isaac/performance_film.py \
  --input benchmarks/bass-swap --timeline benchmarks/bass-swap \
  --cuts benchmarks/bass-swap/cuts.json --fps 60 --width 1280 --samples 0 --out runs/frames
uv run --locked python -m experiments.isaac.arm_clearance benchmarks/bass-swap --film runs/frames
ffmpeg -framerate 60 -i runs/frames/%04d.jpg -i runs/practice/master.wav \
  -map 0:v:0 -map 1:a:0 -c:v libx264 -crf 18 -pix_fmt yuv420p \
  -c:a aac -b:a 224k -movflags +faststart runs/film.mp4
```

For a new completed set, point `--input` and `--timeline` at the collected session directory, omit `--cuts` to generate a camera path for its duration and pair it with its own `master.wav`. Change the audit directory as well. Different RTX and encoder versions can produce different pixels.

## Develop and retrain

| Where to start | What you can change |
| --- | --- |
| [Sensory training and evaluation](docs/sensory.md#refit-the-visual-models) | Render randomized boards, train the survey and rail readers, fine-tune the wrist reader, run ablations and score held-out seeds. |
| [Joint policies](docs/joint-dial.md) · [contact training](experiments/console/train.py) · [listening training](experiments/isaac/train_listening.py) | Inspect losses, training targets and the limits of skill reuse. |
| [Instrument design](experiments/isaac/performance_board.py) · [board randomization](experiments/isaac/deck_domain.py) | Change control geometry or camera distribution. Re-evaluate perception, reachability and clearances before combining them. |
| [Experiment archive](docs/experiments.md) · [MuJoCo results](benchmarks/README.md) | Run the older two-deck and single-arm demos, assembly workshop, dial control, Hanoi and desktop manipulation experiments. These use different observation spaces. |
| [Desktop dashboard](docs/experiments.md#run-the-desktop-dashboard) · [Skydive adapter design](docs/skydive.md) | Explore the MuJoCo 4.0.1 workcell and alternate orchestration interfaces. The featured run uses the direct API adapter. |

Run the checks below from the root. On a headless Linux machine use `xvfb-run -a uv run --locked python -m pytest -q` for the rendering tests. The [CI workflow](.github/workflows/test.yml) also exercises replay and the two recorded arm traces. It requires neither Isaac nor paid model calls.

```sh
uv run --locked python scripts/fetch_assets.py
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked python -m pytest -q
```

**Troubleshooting.** If Windows reports a OneDrive hardlink error, run `uv sync --locked --link-mode copy` or clone outside the synced directory. If application control blocks native MuJoCo libraries, use the Linux test setup in Ubuntu. For a worker that exits before the first camera view, inspect `worker.log` on the GPU host, check the two revisions and confirm that the Isaac interpreter can import CUDA PyTorch. For incorrect replay timing, verify that the episode, timeline and render all came from the same job. Avoid mixing files from the older `benchmarks/duet` set into this one.

## License and credits

[MIT](LICENSE) covers the original project code, learned parameters and generated practice music. The robot comes from Dyna Taku via MuJoCo Menagerie. The studio uses Poly Haven assets. Isaac Sim, the hosted model, upstream assets and music from earlier experiments have separate terms. See [third-party notices and music credits](THIRD_PARTY_NOTICES.md). The commercial recordings used for the featured live session are excluded.
