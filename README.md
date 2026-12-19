# Dex

**I turned a robot into a DJ using OpenAI Skydive.**

Meet Dex. It sounds like “decks” and it’s short for dexterity.

I gave Skydive one prompt to mix *I Adore You* into *Move*. It ran the whole set in Isaac Sim 6.

**Sound on 🔊 Watch Dex’s hands at 1:01.** One rolls the bass off the first track while the other brings it in on the second. The crossfader stays put.

[![Watch Dex mixing at a two-deck controller in Isaac Sim](docs/media/skydive.jpg)](https://github.com/ryanrahman27/dex/raw/refs/heads/main/docs/media/skydive.mp4)

[Watch the set with sound · 2:07 · 42 MiB](https://github.com/ryanrahman27/dex/raw/refs/heads/main/docs/media/skydive.mp4) · [Exact prompt](#the-skydive-prompt) · [Replay on CPU](#rebuild-the-mix-on-cpu) · [Run it live](#direct-a-set-from-the-desktop) · [Architecture](#architecture) · [Training](#what-is-learned) · [Data](benchmarks/skydive/)

**Could I recreate the whole mix from a log of what Dex touched?**

I turned off the simulator and ran the two songs back through the mixer using just the recorded controls and timing. The audio matched the live set **sample for sample**. [Try it with your own copies.](#use-the-original-recordings)

For the public video I ran two [synthesized practice tracks](experiments/isaac/duet_audio.py) through those same movements. The camera shots are a 60 fps RTX render of the recorded performance. The commercial recordings stay out of the repo.

## The Skydive prompt

I opened the [live dashboard](#direct-a-set-from-the-desktop) and typed this into Skydive once. [Copy the prompt](benchmarks/skydive/prompt.txt).

> Work only in the visible Dex dashboard. Start the set and mix “I Adore You” into “Move.” Give me a gradual blend with a two-handed bass swap near halfway. Loop B’s opening bar before pressing Play B so the vocals stay apart. Use the live cameras and meters to choose your moves and timing. Click one enabled gesture at a time, wait for Ready, check the result and keep going. Loading takes about 30 seconds. Once B is at full volume and the hands are free, release B’s loop immediately so the opening vocal comes in soon. Confirm Loop is off, click Finish set once and let the outro play. Stop and report any error.

I asked for the loop, the gradual blend and the bass swap. Skydive watched the cameras and meters, clicked one skill and waited to see what happened before choosing the next. It made nine moves in all, including a stop at 25% B that I hadn’t asked for.

**Who actually beatmatched the tracks?** Dex did. When Skydive clicked **Match B**, Dex listened to both decks locally, nudged the jog wheel and listened again. The tracks were already close to 120 BPM, so it left the pitch fader alone.

## Run it

| Goal | What runs again | Requirements |
| --- | --- | --- |
| [Replay the set](#rebuild-the-mix-on-cpu) | Rebuild the soundtrack from the recorded movements or watch individual chapters | CPU, Git and uv |
| [Recover the original mix](#use-the-original-recordings) | Recreate the short intro and check the original PCM hash | Matching local recordings |
| [Give Skydive the prompt](#direct-a-set-from-the-desktop) | A new sequence of live dashboard choices, camera feedback, motion and audio | Skydive on a desktop plus a Linux RTX worker with Isaac Sim |
| [Rehearse the nine gestures](#rehearse-without-an-api-key) | Repeat the requests with fresh perception, physics and local beatmatching | Same worker, no desktop agent or API key |
| [Verify or render](#verify-and-render) | Check the arm traces on CPU or render new camera frames on GPU | Robot meshes, Isaac for rendering |

A replay preserves the recorded timing. A rehearsal preserves the gesture list. A live run gives Skydive the goal again and can produce different decisions, timings or failures.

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

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The project pins Python 3.12 and the client dependencies. These commands work without Skydive, Isaac, a GPU, an API key or music downloads.

```sh
git clone --depth 1 https://github.com/ryanrahman27/dex.git
cd dex
uv sync --locked
uv run --locked python -m experiments.isaac.duet_demo --take skydive --out runs/practice
```

Open **`runs/practice/mix.mp4`**. The CLI also writes `master.wav` at 48 kHz stereo and `replay.json`. Choose an unused output directory for each run.

Expect **127.05 seconds, 10 mechanism checks and 12 paired filter ticks**. The practice version reports `matches_original_audio: false` because it compares the generated audio with the original commercial mix. The replay uses the saved RTX frames and reconstructs audio from the physical readings in each 50 ms block.

For a **chapter player**, run the command below and open [127.0.0.1:8794](http://127.0.0.1:8794). Without a worker this page only plays the published recording. Stop it with Ctrl+C.

```sh
uv run --locked python -m dex.console_live --skydive
```

### Use the original recordings

Supply your own authorized copies of the **unedited** files. Replace the paths below in deck order. The take used **I Adore You** by HUGEL, Topic and Arash featuring Daecolm on A, and the version of **Move** featuring Camila Cabello by Adam Port, Stryv, Keinemusik, Orso and Malachiii on B.

```sh
uv run --locked python -m experiments.isaac.duet_demo --take skydive --tracks "/music/I Adore You.mp3" "/music/Move.mp3" --out runs/reference
```

The [preparation code](experiments/isaac/duet_audio.py) decodes stereo float32 at 48 kHz and adds 32 seconds of drums to B for preview and cueing. It alternates four-second regions starting at 0.354 and 8.354 seconds with 27 ms crossfades. The **recorded cue** is 24 s on A and 32.388 s on prepared B, equivalent to **0.388 s into the original Move**. This skips the 24 seconds of added drums that played in the earlier demo. The robot separately loops the opening bar during the blend. Replay reads the cues from the log. Only the live launcher needs `--short-intro`.

The matching inputs contain 10,276,781 and 10,192,771 stereo frames after preparation. `matches_original_audio: true` means the reconstructed 16-bit stereo PCM matched the [saved SHA-256](benchmarks/skydive/audit.json) byte for byte before AAC encoding. Different edits, silence, padding or decoder builds can affect this check. Keep your audio and outputs under `runs/` or outside the checkout.

## Architecture

Skydive can click **Swap bass**. That gives Dex two filter targets. Getting a hand around each knob and turning them together is up to the robot.

The mixer reads how far the knobs actually turn. If a gripper slips, you hear it.

```mermaid
flowchart TD
    A["Skydive · one typed prompt"] -->|click one enabled button| B["Dashboard and gesture scheduler"]
    B -->|validated target| C["Isaac worker · skill state machines"]
    D["Overhead RGB, wrist RGB and robot encoders"] --> E["Learned perception, reach, contact and motor models"]
    C --> E
    E -->|joint and jaw targets| F["PhysX · both arms and movable controls"]
    F --> D
    F -->|measured instrument travel| G["Local two-deck audio engine"]
    G -->|separate headphone channels| H["Beat, phase and intro estimates"]
    H -->|pitch, nudge and timing| C
    H -->|readiness and estimates| B
    D -->|camera views| B
    G -->|deck meters| B
    B -->|visible screen| A
    F -.-> I["Recorded poses, scoring and offline film"]
```

| Clock | What happens | Implementation |
| --- | --- | --- |
| Desktop decisions | Each choice is valid once. While the robot moves, the panel locks. When the next offer appears, Skydive can check the result and act again. | [Dashboard](src/dex/live.html) · [buttons and gating](src/dex/console_desk.py) · [session](src/dex/console_session.py) |
| Audio | Every 50 ms the local mixer renders 2,400 stereo frames at 48 kHz using new instrument readings. Music continues between worker packets. | [Mixer](src/dex/console_radio.py) · [headphones](src/dex/console_headphones.py) |
| Motion | The arms receive incremental joint and jaw targets at 30 Hz of simulation time. Six physics substeps per target give 180 Hz. | [Worker](experiments/isaac/listening_worker.py) · [two-arm controller](experiments/isaac/duet.py) |
| Film | I use the recorded audio clock to interpolate poses and render new camera angles at 60 fps. | [Pose clock](experiments/isaac/film_motion.py) · [RTX renderer](experiments/isaac/performance_film.py) |

Simulation time can run slower than wall time. The camera edit keeps the measured gesture timing, pauses and audio duration. The live dashboard updates less frequently than the film.

### Follow one gesture through the system

![The two grippers turn separate filters at 1:01 in the Skydive take](docs/media/skydive-swap.jpg)

1. **Offer a move.** Dex has heard a match, B’s bass has been cut and the fader has been requested at halfway. The [scheduler](src/dex/console_session.py) can now enable **Swap bass**. It checks the listener and request history, so a button alone cannot prove a successful grasp.
2. **Choose the timing.** At 52.45 s the dashboard accepted the click. The [button mapping](src/dex/console_desk.py) supplied `{"control":"bassSwap","value":26}`. Skydive chose the gesture. The code provided the 26° target and hand assignment.
3. **Acquire both knobs.** Each hand approaches a location estimated from the board image. Wrist observations refine the grasp. The controller checks grip and separation before the paired turn.
4. **Turn together.** At 61.25 s both arms began the exchange. A aimed for +26° and B for center. The measured angles settled at **+25.00° and −1.47°** while the fader stayed at **47.5% B**.
5. **Listen and check.** Measured dial angles update the filters. The dashboard offers the next move after withdrawal. The [offline scorer](src/dex/console_mix.py) checks both physical targets and counts the ticks on which both filters moved.

## What is learned

**How does Dex grab a knob?** I trained a CNN on 3,000 randomized boards to find 15 controls in an overhead RGB image. As a hand gets close, the wrist camera helps center the grip. The finger encoders tell Dex how far the jaws actually closed.

I wrote the sequence inside each skill, including when to approach, grip, retry and let go. Small networks handle the movements. [Here’s how I trained them.](#how-the-arms-learned-to-move)

| Component | Learned part and training signal | Programmed part or assumption |
| --- | --- | --- |
| Musical direction | Skydive interprets the typed goal and visible dashboard to select gestures. No local fine-tuning. | I prepared the songs, specified the loop and bass swap in the prompt, and defined the button targets and when they become available. |
| Board survey | A [CNN](experiments/isaac/deck_net.py) predicts 15 control heatmaps and yaw from one 576 × 384 RGB frame. Two regressions fit pixel coordinates to workspace positions using rendered labels. A [crop network](experiments/isaac/deck_slider.py) reads slider positions. | Known board family, symbols, height classes, rail directions and limits. The pose estimate is cached. Confidence below 0.65 on a required detection can stop a run. |
| Close manipulation | [Wrist networks](experiments/isaac/rgb_control.py) read the local hand-to-control offset and dial orientation from 160 × 160 RGB crops. They train on simulated examples with labels. | Code schedules new views near descent and during turns, sets approach heights and decides when to grip, recover, release and retract. |
| Reach and joint motion | The [reach policy and motor map](src/dex/joint_policy.py) learn incremental reach commands, readiness and a local map from six motion components to seven joint increments. Training uses imitation and forward-kinematic error. | Known robot geometry, encoder feedback, mirrored left-arm coordinates, integration, bounds and joint drives. No open-loop action chunk is played during a live reach. |
| Contact | A small policy trained through [differentiable rollouts](experiments/console/train.py) shapes motion from residual error and jaw feedback. | The skill selects the axis, goal, speed limits, grip checks and retries. Press, slide, turn, hold and withdraw are explicitly sequenced. |
| Listening | A [pulse detector](src/dex/console_listen.py) trained on synthetic audio and a learned tempo adjustment model help estimate and correct beat mismatch. | Spectral analysis, phase tracking, confidence tests, preview registration, wheel commands and confirmation criteria are programmed. |
| Scratch | A separately trained scratch policy is available in the [listening experiment](docs/listening.md). | Gesture selection, timing limits and the simulated platter response are explicit. This film provides no scratch evaluation. |
| Sound, collisions and film | No learned model is required to rebuild the recorded master or verify the poses. | Contact simulation, player transport, filters, looping, mixing, clearance bounds, camera choreography and video encoding are implemented in code. |

### How the arms learned to move

**My favorite part is the learned inverse Jacobian.** Say I want the gripper to move a millimeter to the left. Which of the seven joints should move, and by how much? The answer changes as the arm bends.

At 30 Hz of simulation time, the [motor network](experiments/joint/motor.py) reads seven joint angles and predicts a 7×6 matrix M. Multiply M by the desired 3D translation and rotation and you get seven small joint updates. The [controller](src/dex/joint_policy.py) evaluates the network again at a predicted midpoint and limits the step.

I trained this by sampling arm postures and asking whether those joint updates would produce the hand motion I wanted. The loss pushes **J(q)M ≈ I**, where J is the scaled forward Jacobian. It also penalizes moving joints close to their limits. That gives the network a training signal without labeling a single correct joint solution.

| Policy | Hidden layers | How I trained it |
| --- | --- | --- |
| [Reach](experiments/joint/reach.py) | 3 × 96 | I generated approach, recovery and withdrawal examples with a scripted teacher. The network imitates the next translation step and predicts when the hand is ready. |
| [Motor](experiments/joint/motor.py) | 4 × 192 | I trained the local inverse map above. The reach and contact skills share it. |
| [Contact](experiments/console/train.py) | 2 × 64 | I backpropagated through six steps of a simplified gripper simulation, varying the object width, lag and drive response. The network learns a motion increment, a jaw target and when to finish. |

All three are MLPs with SiLU activations. The [skill controller](experiments/isaac/rgb_control.py) uses the latest feedback to produce one step at a time. These policies use imitation and differentiable training. They don’t sample action chunks with diffusion or flow matching.

### Who has access to ground truth?

* **Skydive** sees the dashboard, including the overview and wrist views, mixer readings, loop state and acoustic estimates. Dex supplies no direct audio stream to Skydive. The desktop path sends no Astra requests or list of future moves.
* **The arm controller** gets RGB and proprioception. Simulated robot link transforms supply joint and finger encoder readings. The sensory path does not query ground-truth instrument poses, calibrated depth, segmentation masks or a success oracle to aim the hands. It does use fitted image-to-workspace mappings and known geometry. Calling this “RGB only” would omit the encoders and priors.
* **The local listener** gets independent pre-fader mono audio for A and B, including a preview of B in phrase-aware mode. It can hear a silent-in-the-master deck. This is more information than a listener to the public mix has.
* **The simulator, mixer and evaluator** know exact mechanism state. The audio engine needs it to turn physical travel into sound. Training uses ground-truth labels and evaluation uses true movement. These are software boundaries inside the application. They do not provide process isolation.

### How beatmatching and phrasing work

The [headphone controller](src/dex/console_headphones.py) listens over a rolling window of roughly seven seconds. It estimates tempo and phase, then asks the robot to move the pitch fader if needed and nudge the wheel. It waits for fresh audio to check the result. Hardware Sync is disabled. The pitch range is ±10%. Physical corrections can be slow.

With `--phrase-aware`, the [intro estimator](src/dex/console_phrase.py) auditions up to 48 seconds of B locally before play. It compares short tempo measurements and repeated musical textures. During the set it correlates recent headphone audio with the preview, including a possible repeat of the opening bar. With a confident registration and a tempo gap of at most 0.10 BPM it can skip the pitch fader and go straight to the wheel. That happened in this take. The match request took 6.25 seconds from acceptance to withdrawal. Both tracks were near 120 BPM, so this run demonstrates phase correction.

The controller budgets up to six bars for a full fade, capped at 14 seconds, reserving 4.5 seconds before a predicted arrangement change when possible. It can shorten the fade if the estimate arrives late. **The estimate detects a texture change.** It can mistake a new instrument for a vocal or miss a repeating voice. The prepared intro, cue selection and requested musical goal all helped separate these vocals.

The [mixer](src/dex/console_radio.py) uses equal-power crossfading. Positive filter turns high-pass the signal, negative turns low-pass it and a ±3° detent leaves it flat. In paired mode both decks use overlapping 100 ms windows with 50 ms hops and equal delay. The unfiltered headphone feeds remain available throughout.

## What happened in the featured take

The [log](benchmarks/skydive/report.json) shows the nine gestures and a final **Finish set** click. It records the dashboard events and their timing. It can’t distinguish a human click from a Skydive click. The [physical score](benchmarks/skydive/audit.json) has ten checks because the bass swap moves two filters. All ten passed.

| Accepted at | Dashboard choice | What changed |
| --- | --- | --- |
| 3.10 s | Toggle loop B | The loop engaged at 6.05 s, before playback. |
| 8.35 s | Cut bass B | B’s high-pass knob reached +24.32°. |
| 13.95 s | Play B | The button engaged at 17.90 s. B played in the loop. |
| 20.40 s | Match B | Dex nudged the jog wheel −31.34°. The pitch fader stayed put. The hand withdrew by 26.65 s. |
| 27.75 s | Blend to 25% | Fader reached 23.93% B. |
| 40.20 s | Blend to 50% | Fader reached 47.54% B. |
| 52.45 s | Swap bass | Both filters moved on 12 shared control ticks. |
| 67.55 s | Blend to 100% | The meter reached 100% B at 81.95 s. |
| 85.50 s | Toggle loop B | Loop off at 88.90 s. The first vocal in the original mix entered around 91.92 s. |
| 91.05 s | Finish set | The recorder kept the next 36 seconds, ending at 127.05 s. |

In the original mix, the first vocal on *Move* came in about three seconds after the loop released, roughly ten seconds after the fader reached B.

During 45.1 seconds of matched overlap with the fader between 5% and 95% B, the listener estimated a median absolute beat offset of 5.90 ms. This is an internal estimate on the original tracks.

The [clearance audit](benchmarks/skydive/clearance-report.json) found conservative cross-arm lower bounds of 12.32 mm during physics and 12.45 mm during replay. The physics bound during the swap was 36.35 mm. See [what the checks cover](#audit-the-public-recording-on-cpu).

### What generalizes?

The [visual benchmark](benchmarks/sensory/summary.json) randomizes layout, control size, button order, starting positions, camera, illumination and image noise. The survey trained on 3,000 boards. The wide-layout slider reader received 960 additional examples. The earlier compact-board evaluation found all 15 controls on 376/400 held-out normal images, 316/400 degraded images and 0/400 blank images. A detection required confidence ≥0.65 and XY error ≤12 mm.

The updated controller completed six fixed manipulations on 36/36 fresh simulated layouts and 12/12 additional dark, noisy layouts. Those trials excluded the paired filter gesture, music selection and desktop direction. Development failures and repeated seeds appear in the [full evaluation](docs/sensory.md#physical-evaluation). A single wide-board performance cannot establish a success rate on unseen controllers, music or real hardware. The system assumes a stationary board after the survey, familiar controls, a fixed torso and constrained joints.

## Run a new set in Isaac

The regular `.venv` runs the client, audio and tests. A **separate Python environment** runs Isaac and the vision networks. Keep both checkouts at the same commit when using two machines. The model weights are already in [checkpoints](src/dex/checkpoints/).

### Prepare the GPU host

I ran the demo on Linux with an NVIDIA L40S, working RTX/Vulkan, Python 3.12, Isaac Sim 6.0.0.1, CUDA PyTorch 2.11.0+cu130 and Pillow 12.1.1. Other hardware and driver combinations can affect timing and contact outcomes. Review the [Isaac installation and license instructions](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) before installing. Accept the license yourself if you agree. Allow time for the first headless launch to populate the renderer caches.

Start with a Linux host with Git and uv. In Bash, clone the same revision as the client. For a remote worker the launcher defaults to `/workspace/dex`. If you already cloned it there, skip the clone command.

```sh
git clone --depth 1 https://github.com/ryanrahman27/dex.git /workspace/dex
cd /workspace/dex
uv sync --locked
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

Create `/workspace/dex-runtime/isaac-env.sh` on that host with the following contents, creating the parent directory first. Adjust the path if necessary. The file is sourced before starting the worker. Keep its standard output empty so it cannot interfere with the worker protocol.

```sh
. /workspace/dex/.venv-isaac/bin/activate
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
```

On a shared GPU host with a small CPU quota, optionally add `export DEX_ISAAC_THREADS=4` to that file. This limits Isaac’s task scheduler and caps physics at two threads. Leave it unset for the original launch settings. Measure the timing on your host and check the new trajectory after changing worker settings.

Use an SSH alias with a verified host key and noninteractive key access. Test `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes my-gpu true` on the client. The [launcher](src/dex/console_booth.py) also supports `--remote-root`, `--remote-env` and `--port-ssh`. Remote paths must be absolute with no spaces. Replace `--isaac-python .venv-isaac/bin/python` with `--vm my-gpu` in the following commands. There is no need to expose the dashboard port on the GPU host.

</details>

### Direct a set from the desktop

The demo used the desktop app and a local browser on Windows, the Dex client in Ubuntu under WSL, and Isaac on a remote L40S. The client and browser need access to the same loopback server. Use [Skydive setup and supervision guidance](docs/skydive.md#direct-a-live-dj-set) and a desktop session with access to Skydive. This path makes no Astra API calls. Skydive access and GPU rental are separate.

On the client, complete the [clone and sync steps](#rebuild-the-mix-on-cpu). On the [GPU host](#prepare-the-gpu-host), install the assets and Isaac. Configure the SSH alias `my-gpu` as described above. Run the next command **from the client checkout**, replacing the two paths with files readable by that client. In Ubuntu under WSL, a Windows drive usually appears under `/mnt/c/`.

```sh
uv run --locked python -m dex.console_live --skydive --vm my-gpu --seed 226 --port 8796 --reference-pair "/music/I Adore You.mp3" "/music/Move.mp3" --short-intro
```

1. Open [127.0.0.1:8796](http://127.0.0.1:8796) in the browser. Check for **Direct the set**, **Start the set** and the gesture buttons. A chapter list means you opened the player. The GPU worker only starts when the set starts.
2. Keep that window visible, start Skydive separately and paste [the exact prompt](#the-skydive-prompt) **into Skydive**. Leave **Start the set** for Skydive to click. Stay present to supervise. The first Isaac launch can take longer than the prompt estimates.
3. Watch **Ready** between gestures. **Match B** needs fresh audio from both decks. **Swap bass** needs B’s bass cut, a match and a halfway blend. A stale choice can expire. If you need to stop, use **Stop** in Dex as well as stopping Skydive.
4. Look for **100% B**, **Loop off**, then **Set complete** after the 36-second outro. [Collect the new session](#collect-a-new-take) before removing the worker. These are target conditions. Verify the actual outcome in the log and score.

**No song files?** Try the generated tracks with the command below. In the prompt replace the track names with “deck A” and “deck B” and omit the vocal instructions. This live mode uses the practice cue at 8.388 s and contains no vocals. For the exact recorded movements with practice music use the [CPU replay](#rebuild-the-mix-on-cpu).

```sh
uv run --locked python -m dex.console_live --skydive --vm my-gpu --practice-pair --seed 226 --port 8796
```

For a local Linux worker, replace `--vm my-gpu` with `--isaac-python .venv-isaac/bin/python` in either command. The `--skydive` flag opens the control surface. It does not start a desktop agent for you.

### Rehearse without an API key

To repeat the nine accepted requests without a desktop agent, run one of the following from a synced checkout. The default music is synthesized. Supply `--tracks "/music/I Adore You.mp3" "/music/Move.mp3"` to use the matching originals instead.

```sh
# Local Linux GPU
uv run --locked python -m experiments.isaac.duet_demo --take skydive --isaac-python .venv-isaac/bin/python --out runs/rehearsal
```

```sh
# Remote worker
uv run --locked python -m experiments.isaac.duet_demo --take skydive --vm my-gpu --out runs/rehearsal
```

The rehearsal reuses the gestures, cues and seed 226. Perception, joint actions, physics, timing and beat estimates run again. Check `score.json` for the actual mechanism results. Completing the list only proves that the worker released the gestures.

### Earlier Astra demo

The [previous 1:41 film](https://github.com/ryanrahman27/dex/raw/refs/heads/main/docs/media/bass-swap.mp4) and [eight-request benchmark](benchmarks/bass-swap/) are still available. Use `uv run --locked python -m experiments.isaac.duet_demo --take astra --out runs/astra-replay` to replay that recording. It used the same manipulation stack and local headphone controller with a different director, a longer intro and an earlier loop release. Astra received sampled audio clips via API and returned gesture requests. Skydive uses the on-screen camera views, meters and buttons.

<details>
<summary>Optional · let Astra direct a new set</summary>

This step requires an account with access to `gpt-6.3-astra`. It can make **up to 64 paid requests per started set**, including failed attempts. OpenAI receives audio excerpts, the initial cue and interaction state. Use only material you may send. Skip this step if you only want the local reproduction.

```sh
uv run --locked python -m dex.console_live --isaac-python .venv-isaac/bin/python --sensory --phrase-aware --bass-swap --astra --by-ear --reactive --practice-pair --seed 226 --limit 64
```

1. Enter the key in the **masked terminal prompt**. If `OPENAI_API_KEY` is already set the client uses that instead. The launcher strips `OPENAI_*` variables from the worker environment.
2. Open [the local monitor](http://127.0.0.1:8794) and select **Start the set**. The musical brief comes from `--bass-swap`. Every new start has its own request budget. There is no guarantee of the same sequence.
3. To use the original edits, replace `--practice-pair` with `--reference-pair "/music/I Adore You.mp3" "/music/Move.mp3"`. For unrelated music use `--tracks "/music/A.flac" "/music/B.flac"` instead. That dashboard option uses the standard decoder without the demo-specific edit. Add `--intro-cue 12` to set B’s cue in seconds if desired.
4. Let the audio tail finish and inspect the result. Stop the server with Ctrl+C when done. Connection failures back off and count toward the limit. Four consecutive connection failures stop the set after the current movement.

</details>

### Collect a new take

For a live set, find the new directory under `runs/radio/` on the client and replace `SESSION` below with its directory name. For a rehearsal set `TAKE=runs/rehearsal` instead. Each directory contains `report.json`, `timeline.jsonl` and `master.wav`. The report’s `job` identifies the worker directory. Raw sessions can include images and audio. Keep them private.

Run this from the client in Bash after the set completes. For a local GPU, replace the `scp` line with `cp "runs/radio/$JOB/$file" "$TAKE/"`. For a custom remote checkout adjust `/workspace/dex`.

```sh
TAKE=runs/radio/SESSION
uv run --locked python scripts/fetch_assets.py
JOB=$(uv run --locked python -c 'import json,sys; print(json.load(open(sys.argv[1]))["job"])' "$TAKE/report.json")
for file in episode.json arm-transforms.npy score.json; do
  scp "my-gpu:/workspace/dex/runs/radio/$JOB/$file" "$TAKE/"
done
uv run --locked python -m experiments.isaac.duet_benchmark "$TAKE"
uv run --locked python -m experiments.isaac.arm_clearance "$TAKE"
```

Inspect `report.json` for the accepted gestures, final loop state and fader reading. Compare `score.json` with the requested moves. The bimanual benchmark assumes a completed, matched transition with paired control. If the run ended early, inspect the report and the worker’s `worker.log` first.

For a live Astra session also run `uv run --locked python -m experiments.isaac.verify_direction runs/radio/SESSION` using the complete private log. This verifies the model-facing audio hashes and dispatch history. The desktop dashboard has no corresponding API receipt. Record the prompt and any manual input separately for attribution.

## Verify and render

### Audit the public recording on CPU

```sh
uv run --locked python -m experiments.isaac.duet_benchmark benchmarks/skydive
uv run --locked python scripts/fetch_assets.py
uv run --locked python -m experiments.isaac.arm_clearance benchmarks/skydive --film benchmarks/skydive
```

The first command requires a complete bimanual episode, checks each measured control against the audio timeline and scores the physical actions. The second downloads and verifies the pinned Taku meshes. The third checks both physics and rendered transforms. On Linux, add an independent triangle test with the optional FCL package.

```sh
uv run --locked --with python-fcl python -m experiments.isaac.arm_clearance benchmarks/skydive --film benchmarks/skydive --triangles
```

An early mix sounded great. Then I watched the replay and saw the grippers pass through each other.

I moved each deck 5 cm outward and added convex colliders along the arms. Dex now requires 185 mm of estimated spacing for paired grasps and checks proposed poses against a 5 mm cross-arm margin.

The [swept check](experiments/isaac/arm_clearance.py) bounds all 81 opposing link pairs over each interval under linear translation and shortest-arc rotation. It fails on an inconclusive interval. The [triangle test](experiments/isaac/mesh_audit.py) found zero intersections across 387 tested pairs at each of 6,996 physics samples and 7,623 rendered samples. It includes non-adjacent links and the fixed robot body. Adjacent joints, intentional hand-to-control contact and arbitrary scene collisions are outside this claim. The audit applies to one simulated trajectory and offers no hardware safety guarantee.

### Render new camera frames

From the GPU checkout, first create `runs/practice/master.wav` with the [CPU replay](#rebuild-the-mix-on-cpu) or copy it over. Install FFmpeg with H.264 and AAC support. Use a new frame directory with room for 7,623 JPEGs. For a quick preview, append `--scout 61.5 88.9` to the render command and use a separate output folder.

```sh
PYTHONPATH="$PWD/src" .venv-isaac/bin/python experiments/isaac/performance_film.py \
  --input benchmarks/skydive --timeline benchmarks/skydive \
  --cuts benchmarks/skydive/cuts.json --fps 60 --width 1280 --samples 0 --out runs/frames
uv run --locked python -m experiments.isaac.arm_clearance benchmarks/skydive --film runs/frames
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
| [Desktop dashboard](docs/experiments.md#run-the-desktop-dashboard) · [Skydive adapter design](docs/skydive.md) | Explore the MuJoCo 4.0.1 workcell and the Skydive desktop controls. |

Run the checks below from the root. On a headless Linux machine use `xvfb-run -a uv run --locked python -m pytest -q` for the rendering tests. The [CI workflow](.github/workflows/test.yml) exercises replay and validates recorded trajectories. It requires neither Isaac nor paid model calls.

```sh
uv run --locked python scripts/fetch_assets.py
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked python -m pytest -q
```

**Troubleshooting.** If Windows reports a OneDrive hardlink error, run `uv sync --locked --link-mode copy` or clone outside the synced directory. If application control blocks native MuJoCo libraries, use the Linux test setup in Ubuntu. For a worker that exits before the first camera view, inspect `worker.log` on the GPU host, check the two revisions and confirm that the Isaac interpreter can import CUDA PyTorch. For incorrect replay timing, verify that the episode, timeline and render all came from the same job. Avoid mixing files from the older `benchmarks/duet` set into this one.

## License and credits

[MIT](LICENSE) covers the original project code, learned parameters and generated practice music. The robot comes from Dyna Taku via MuJoCo Menagerie. The studio uses Poly Haven assets. Isaac Sim, the hosted model, upstream assets and music from earlier experiments have separate terms. See [third-party notices and music credits](THIRD_PARTY_NOTICES.md). The commercial recordings used for the featured live session are excluded.
