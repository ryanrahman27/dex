# The listening room

This page covers the original four-control experiment. The [two-deck version](performance.md) adds track loading, physical jog wheels, Sync, loops and effects.

[Watch the set](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-astra.mp4) · [Watch the side-by-side](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-compare.mp4) · [Trial recordings](../benchmarks/booth) · [Code](../experiments/isaac)

> Patch in the deck, set the level to 72 percent, turn the filter dial to +18 degrees, then press the record key to start the mix.

![The Taku arm at the DJ booth in Isaac Sim 6](media/taku-astra.jpg)

Astra 6.3 received that instruction and a [160 × 160 RGB preview](../benchmarks/booth/plan.jpg). One live API response selected the order and targets. The [validated plan](../benchmarks/booth/planner.json) was sent to an L40S running Isaac Sim 6. The Taku arm used survey and wrist RGB plus joint and gripper sensors throughout execution. The planner did not issue individual motor commands or get called again for recovery.

The scene has four physical controls. The plug slides along a guide. Free insertion of a thin flexible lead, spinning the jog wheels by hand, scratching, cue pads, tempo control and song selection remain open problems. The rotating platters, side knobs, strip meters and outer pads are set dressing. The headless workflow renders each performance after simulation. For now the player works one take at a time.

## Listen in the browser

From the cloned project root, run these commands and open [the local player](http://127.0.0.1:8790). Playback needs neither an API account nor a GPU.

```sh
uv sync --locked
uv run python -m taku_live.console_booth
```

### Prompt your own take

Prepare the separate [Isaac environment](isaac.md#reproduce-on-linux), assets, GPU-enabled PyTorch, FFmpeg and a DejaVu or Ubuntu font installation on the simulator host. Follow the [RGB setup](rgb.md#run-the-arm) and use the same checkout on both machines. For a local Linux installation run the following in your ordinary project environment with the path to the Isaac interpreter.

```sh
uv run python -m taku_live.console_booth --isaac-python .venv-isaac/bin/python
```

For a remote GPU use an SSH alias with a verified host key and working noninteractive SSH access. Set the paths to the checkout and a POSIX shell script that activates Isaac on the host. The defaults are `/workspace/taku-live` and `/workspace/taku-runtime/isaac-env.sh`.

```sh
uv run python -m taku_live.console_booth --vm my-gpu \
  --remote-root /workspace/taku-live --remote-env /workspace/taku-runtime/isaac-env.sh
```

For an SSH password login on Linux or WSL with those default paths, run `bash scripts/dj.sh my-gpu 22` after `uv sync --locked`. This helper creates a temporary connection and uses [port 8791](http://127.0.0.1:8791). Verify the SSH fingerprint on first use. Stop the server with Ctrl+C.

Enter the OpenAI API key at the hidden terminal prompt, or supply `OPENAI_API_KEY` locally. **Run in Isaac Sim** sends the prompt and packaged booth survey to the OpenAI Responses API. Each submission can incur API and GPU costs. The key stays on the client. The GPU receives a checked plan and receipt including the prompt and model name. Both hosts keep run artifacts under `runs/dj`. Avoid personal information in prompts. Serve only on loopback.

Try changing the order or target values.

- “Turn the filter dial to +12 degrees and press the record key.”
- “Patch in the second deck, blend to 55%, then set the filter to −10 degrees.”
- “Press record and then set the filter dial to −25 degrees.”

Each control can be requested once. The planner accepts a fader from 0 to 100% and an absolute angle from −75° to +75°. The endpoints are input limits. Accuracy across all combinations is unverified. The dashboard uses the same loft scene and seed 226 as the planning image, runs a fresh physical simulation, shows the measured checks and only renders a successful take. Expect a delay while Isaac starts and produces the 960 × 540 preview. See `runs/dj/<job>/run.log` on the simulator host if the worker fails.

## What the arm did

| Physical mechanism | Request | Studio take | Timed skills | Timed code |
| --- | ---: | ---: | ---: | ---: |
| Guided plug travel | 48 mm | 48.00 | 48.00 | 47.65 |
| Deck blend | 72% | 70.06% | 69.69% | 70.07% |
| Filter dial | +18° | +16.76° | +16.71° | −103.82° |
| Record key | Press, release | 9 mm | 9 mm | 9 mm |

All trials started at 7.98% and −46.78°. The [scorer](../src/taku_live/console_score.py) checks each target after withdrawal, with 1.5 mm plug tolerance, 3 percentage points for level, 4° for the dial and 7–10 mm key travel followed by return. The hand must also withdraw above 65 mm with open jaws. The separately recorded [studio take](../benchmarks/booth/live/score.json) has 390 samples. The comparison repeats the plan with per-step wall times and includes 388 samples for skills and 665 for code, counting the initial observation. All use a single reset per episode.

The [vision heads and motor policies](rgb.md) are learned. Task order comes from the model. A hand-written controller selects approach, grip, slide, turn, press and withdrawal phases, checks contact, filters estimates and can retry. There is no depth input or runtime inverse kinematics on this RGB path. Pose measurements in the videos are for scoring and sound. Policy control runs at 30 Hz in simulated time with 16 physics steps per command. The studio film shows each recorded pose at 24 fps with additional camera moves and an end slate.

### One comparison, two interfaces

| Method | Model response | Initialized control loop | Sum | Passed |
| --- | ---: | ---: | ---: | ---: |
| Astra with RGB policies | 3.46 s | 28.94 s | 32.39 s | 4/4 |
| Astra writing a motion program | 32.66 s | 35.46 s | 68.12 s | 3/4 |

The two requests used the same model, instruction and photograph. The code prompt also supplied nominal scene geometry, initial hand state, tolerances and a servo API. The [original generated program](../benchmarks/booth/direct.json) uses measured hand coordinates, 40 move calls and 664 control ticks. It has no learned skills or wrist-image updates. The [interpreter](../experiments/isaac/code_policy.py) accepts bounded numerical expressions and moves only. A joint-limited damped Cartesian servo drives the joints. The first servo implementation saturated a wrist joint and stopped at a workspace check. That [diagnostic recording](../benchmarks/booth/direct/score.json) is retained. The comparison uses the [corrected servo](../benchmarks/booth/servo/score.json) with the exact same program.

The model latencies came from two individual calls. The arm loops ran separately on the same VM. The comparison aligns the recorded timestamps at 3× speed and holds each finished side. Its audio follows the left controls. The sums use unrounded times and exclude scene startup, loading models, network transfer to the worker, rendering and encoding. This single case measures time spent on two attempts. Since the program missed the dial, a speedup for equal success is unknown. Recompute the [numbers](../benchmarks/booth/comparison.json) locally with `uv run python experiments/isaac/compare.py`.

## Play music in Isaac

The [mixer](../experiments/isaac/music.py) synthesizes two synchronized instrumental tracks at 120 BPM. A seated plug routes deck B, with a small cue signal in the built-in mix. The fader sets an equal-power blend. The measured angle sweeps a low-pass filter. A 7 mm key press latches the louder master and percussion. No goal values trigger audio. The exported preview follows the video edit. The USD version follows simulation time.

With the Isaac environment active, build an animated replay. Open `runs/listen/booth.usdc` in Isaac, choose `/World/BoothCam` and press Play with audio enabled. Keep `mix.wav` beside the stage. The [Omniverse non-spatial sound prim](https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.audio/latest/USD_SCHEMAS.html) is attached to the timeline. The exported stage disables physical re-integration. The headless VM verified the animation samples and resolved audio asset. It has no speaker output.

```sh
export PYTHONPATH="$PWD/src"
python experiments/isaac/film.py --input benchmarks/booth/live --out runs/listen --replay
```

To use music you have rights to, supply two beat-aligned, 48 kHz mono or stereo PCM16 WAVE files with `--tracks a.wav b.wav` on replay export, `run.py` or `edit.py`. Short files loop. Custom tracks skip the synthesized drums and cue tap. Record still raises the master. To hear a mix without Isaac, use `uv run python experiments/isaac/music.py benchmarks/booth/live mix.wav`.

## Reproduce the runs

With the Isaac environment active, run the saved responses without new API calls. The recordings include the original commands, timestamps for the comparison, poses, scores and RGB observations for the skill runs. Renderer noise and simulation tolerances can alter repeat trials.

```sh
B=benchmarks/booth
export PYTHONPATH="$PWD/src"
python experiments/isaac/run.py --rgb --booth --recover-obstruction --seed 226 --style loft \
  --plan "$B/plan.json" --receipt "$B/planner.json" --out runs/new-skills
python experiments/isaac/run.py --rgb --booth --recover-obstruction --seed 226 --style loft \
  --plan "$B/plan.json" --receipt "$B/planner.json" --program "$B/direct.json" --out runs/new-code
```

To render the published trajectories directly, use the following commands.

```sh
python experiments/isaac/film.py --input "$B/live" --out runs/set --samples 6 --settle 2
python experiments/isaac/edit.py --input "$B/live" --frames runs/set --out runs/set.mp4
for path in policies servo; do
  python experiments/isaac/film.py --comparison --input "$B/$path" --out "runs/view-$path" \
    --width 960 --settle 2 --samples 3
done
python experiments/isaac/compare.py --views runs --out runs/trial.mp4
```
