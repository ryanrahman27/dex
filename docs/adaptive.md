# Adaptive picking from two RGB cameras

[Watch four rollouts at simulation speed](media/adaptive-pick.mp4) · [Inspect every trial](../benchmarks/README.md#adaptive-picking) · [Open the policy](../src/taku_live/adaptive.py)

The first direct controller learned a reliable sort from a common starting posture. Its picks almost always ended on frame 103. This experiment asks whether a pick can start from different poses, follow an object during descent, and finish when the arm has actually returned with a grasp.

## Try it

After [setup](../README.md#run-it), run the scripted sort or start a dashboard.

```sh
uv run taku demo --adaptive --seed 42
uv run taku serve --adaptive --port 8006
```

On [the dashboard](http://127.0.0.1:8006) select **Pick → Blue → Execute skill**. Watch **Policy RGB** for the external view. **Wrist** is a high-resolution preview from the wrist viewpoint. The actual pick policy consumes two synchronized low-resolution images. **Visual control** reports which view is being used for corrections. After a successful pick choose **Place → Left bin · Teal**.

The same back end works with either orchestration interface. Choose an available port. API calls are billable and require model access. Desktop mode exposes controls to an external desktop operator.

```sh
uv run taku serve --adaptive --controller openai --model gpt-6.3-astra --port 8002
uv run taku serve --adaptive --controller skydive --port 8002
```

The browser retains its familiar blue, green and red labels. Those map to RGB reference swatches for picking. In Python, `AdaptivePick(AdaptiveNet(), crop)` also accepts an RGB patch of the desired object. It summarizes the most saturated pixels into one swatch. The evaluation harness shuffles which body has each color, then supplies the pre-jitter reference color as the goal. The goal carries no body ID or coordinates. A single swatch cannot reliably distinguish multiple objects of the same color.

## How each command is chosen

1. **Observe.** At 25 Hz of simulation time, [the camera adapter](../src/taku_live/eyes.py) renders 128 × 128 external and wrist views at the same physics instant. The actor also reads seven joint angles, velocities and gripper width. It has no handle to the simulator.
2. **Find the requested appearance.** A small trained logistic model scores each pixel using color similarity and saturation. Weighted image coordinates feed separate learned spatial projections. The external camera estimates a table location. The wrist camera estimates an offset relative to the fingers. Geometry and an appearance prompt replace the fixed set of output classes in the original picker.
3. **Track.** An explicit confidence filter combines measurements near the tracked target. It discounts the wide view close to the table and freezes the target when the jaw starts closing. A polynomial model estimates the tool position from measured joints. The camera mounts, tabletop height and vertical grasp orientation remain assumptions.
4. **Act.** A recurrent selector with two 48-unit layers reads alignment error, height, home distance, joint speed, jaw width, smoothed jaw command and the previous choice. It selects one of six learned local feedback functions. The resulting bounded position increment goes through a fitted joint decoder. The actor sends one seven-joint reference and a jaw command or ends the skill. No elapsed-time feature, queued trajectory or online IK solve enters the pick decision.
5. **Verify.** A stop output and a finger-width check produce a local result. If the jaw is unmistakably empty after a stop, the dashboard permits one fresh observation and attempt. This explicit retry rule clears tracking memory and preserves the physical state. An ambiguous width ends the skill. The first attempt is limited to 155 frames, or 220 total with recovery. Camera and workspace guards can terminate earlier. The independent grader checks actual contacts, identity and lift.

The teacher defines the six behaviors and supplies their training labels. The transitions are learned from observations and previous decisions. Camera fusion, limits and the retry rule are engineered components. This is a compact, structured controller trained in stages. It uses neither a foundation image model nor a single end-to-end reinforcement-learning pass. The [existing direct placement head](direct.md) still uses a clock and fixed tray positions.

## Reproduce the training run

The simulator and inference run on the CPU with a local OpenGL renderer. Each worker owns its own MuJoCo model, physics state and rendering context. Keep the number of workers low on memory-constrained systems. PyTorch is needed only for the supervised training command.

```sh
uv run python scripts/collect_pick.py --workers 3 --count 650
uv run --with torch==2.7.1 python scripts/train_pick.py
uv run python scripts/refine_pick.py --workers 3 --generations 4 --population 8
uv run taku demo --adaptive --checkpoints runs/refined --seed 42
```

- [Collection](../scripts/collect_pick.py) produced 1,950 pairs from three workcell profiles. Training-only segmentation images supervise matching. Every tenth pair is reserved for validation. Inference receives RGB only from the two cameras.
- [Supervised training](../scripts/train_pick.py) fits the pixel matcher, camera projections, proprioceptive model, joint decoder, decision network and feedback functions. The teacher uses inverse kinematics for 3,000 joint examples. It generates 150,000 decision examples including interrupted reaches, alignment errors and different grasp states. The final 5,000 decision examples are reserved for validation. These synthetic examples are distinct from full physical skill attempts.
- [Reward-based refinement](../scripts/refine_pick.py) uses episodic cross-entropy search over seven adjustments to the visual projections, descent height, jaw command and control gain. Each generation scores eight candidates on the same three scenes. Reward combines a verified lift, lift distance, alignment error and duration. The resulting 96 attempts cover 12 training layouts. The search leaves the decision network frozen.
- [Training measurements](../benchmarks/pick-training.json) and [refinement history](../benchmarks/pick-refinement.json) are included. The published run collected images and ran physics workers on Windows, then used Ubuntu under WSL with PyTorch 2.7.1 and CUDA 12.8 on a laptop RTX 4060 for supervised training. Peak allocated CUDA tensor memory was about 777 MiB. The reported time excludes setup and asset downloads. Rendering and numerical results can vary across drivers.

## Reproduce the evaluation

```sh
uv run python scripts/benchmark_pick.py --baseline --workers 2 --out runs/baseline.json
uv run python scripts/benchmark_pick.py --policy runs/adaptive/pick.npz --cases normal late --workers 3 --out runs/imitation.json
uv run python scripts/benchmark_pick.py --out runs/heldout.json
uv run python scripts/benchmark_pick.py --seed 61000 --count 32 --cases normal combined --out runs/stress.json
uv run python scripts/benchmark_pick.py --seed 61000 --count 64 --cases combined --retry --out runs/retry.json
uv run taku evaluate --adaptive --seed 23000 --count 3 --out runs/sorting.json
```

[Workcell generation](../src/taku_live/workcells.py) varies collision dimensions, box or cylinder shape, yaw, object spacing, mass, friction, saturated colors, lighting, table material, camera translation and initial arm posture. The test profiles use different dimensions of the same two shape families. The fixed table, base, tray layout and vertical grasp geometry limit what this experiment demonstrates. The standard dashboard and sort grader use the original cube scene. The randomized harness grades only picking.

A failed empty grasp can lead to a second attempt on the dashboard. The benchmark defaults to one attempt to keep the comparison clear. Request retries explicitly with `--retry`. The result records the first closure error and retry frame separately. The controller never sees the independent grade.

## Film and next experiments

Run `uv run python scripts/pick_reel.py --preview` to inspect shot framing or `uv run python scripts/pick_reel.py` to export an MP4. The [shot list](../benchmarks/pick-reel.json) uses four selected development attempts. Each shot replays recorded joint and object positions at 25 fps. The film changes lighting, camera paths and set materials for presentation. The inset shows the actual low-resolution wrist frames. No replay result contributes to the held-out score.

The visual reference was the [Cléo demonstration](https://x.com/_wenlixiao/status/2127845916606660813/video/1). Taku's film uses original MuJoCo renders. The cuts move from a wide workcell view to contact details, with source and playback speed visible throughout.

Before longer missions, the most useful next tests are visually selected destinations, repeated colors, more severe occlusions, drops during transport and placement on unfamiliar surfaces. Log per-skill outcomes separately from the orchestrator's completion claim.
