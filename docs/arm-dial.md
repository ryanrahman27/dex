# Fixed-height baseline for the Taku right arm

> This page records the original scripted approach and IK benchmark. The current `arm-dial` command runs the [visual joint policy](joint-dial.md). To reproduce the previous dashboard exactly, use [the baseline release](https://github.com/ryanrahman27/taku-live/tree/d3e4c3aa04b6715afccb3fa4b9de74499a212a5e). The baseline evaluation scripts remain available in this checkout.

[Watch three trials](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-dial.mp4) · [Code](../src/taku_live/arm_dial.py) · [Evaluation](../benchmarks/arm/summary.json) · [Wrist policy training](../experiments/rotary/README.md)

![The full robot, fingertip close-up, two input images and angle history](media/taku-dial.jpg)

## Try a target

From the repository root, fetch the pinned Dyna assets once. Use Python 3.12 and a working OpenGL context. The packaged NumPy models run locally without PyTorch or an API key.

```sh
uv sync --locked
uv run --locked python scripts/fetch_assets.py
uv run --locked taku arm-dial --serve --port 8018
```

Open [Arm Lab](http://127.0.0.1:8018). Set **Goal °** to 45, then press **Randomize** several times. The button keeps your goal and resamples the pose, selector and initial angle. Clear the goal field to sample the target too. The allowed range for **Start °** and **Goal °** is −90° to +90°. **Long turn** loads the nickel dial at −73° with a +79° target. Try the same run again with **Knock dial** selected. You can pause, scrub a contact frame, then replay after the simulation finishes.

**Survey** and **Palm** show the controller's most recent camera observations. The two larger views are for the viewer only. The white trace shows the estimate used to issue a turn command. The green trace shows the simulated shaft angle after that step. **Grasp time** counts milliseconds under simultaneous load. The local viewer streams as frames become available, so slower renderers can pause playback. The film shows simulated motion at 0.8× with a short establishing hold for each example.

Run one trial without the dashboard or save a video with the optional `--video` flag.

```sh
uv run --locked taku arm-dial --design brass --seed 96712 --goal 45
uv run --locked taku arm-dial --design nickel --seed 4021 --start -73 --goal 79 --video runs/long.mp4
uv run --locked taku arm-dial --design ceramic --seed 4044 --kick
```

The CLI emits JSON and exits with status 1 on a failed trial. The viewer and CLI execute a single local skill with a numeric target. This experiment does not invoke a language model.

## From pixels to contact

The [scene](../src/taku_live/arm_scene.py) uses the seven dynamic joints of Taku's right arm and its coupled gripper with gravity compensation. The base, torso, head and left arm stay fixed. MuJoCo 4 steps the calibrated position servos at 1 kHz. The drum, collar and raised handle have collision shapes on one passive hinge. No motor, weld or attachment rotates the dial. It starts from a reset pose, then moves through contact, inertia and drag. The optional disturbance explicitly changes angular velocity once.

| Stage | Learned component | Geometry and control code |
| --- | --- | --- |
| Locate | A heatmap CNN predicts the center in a 192 × 192 RGB survey image averaged to 96 × 96 grayscale. | Intersect the calibrated ray with the known face plane. Plan a smooth reach to a hover pose. |
| Approach | A second heatmap CNN estimates the residual center offset from a 96 × 96 palm image. | Average three predictions at each of two heights. Use wrist pose from joint encoders to convert to world XY. Stop if the views disagree by over 16 mm. |
| Grasp and turn | A circular CNN reads the handle direction. The [Isaac Lab PPO actor](../src/taku_live/rotary.py) requests wrist rotation and inward jaw travel at 30 Hz. | Project the visually estimated center into the palm, sample a ring and compensate wrist yaw. Apply joint, speed and gripper tracking limits. |
| Check and release | The actor controls opening and the next image measures the remaining angle. | Divide large motions into subgoals up to 86°. Allow up to four grasps. Withdraw once the fingers are clear. |

Each turn command uses a new image, the local angular error, wrist yaw relative to the pregrasp, yaw speed, jaw opening, wrist tracking error and previous actions. The wrist and fingers receive one update per tick. The approach follows interpolated waypoints and [damped inverse kinematics](../src/taku_live/arm_kinematics.py). During the turn the actor runs for 42 ticks, with up to 24 extra feedback ticks for a slow release. For corrections under 20°, wrist target changes are capped at 0.045 rad per tick and outward pad motion at 1.5 mm per tick. Each cycle ends with six ticks to settle and a fresh measurement. Visual errors below 3.6° end the loop.

This is a hybrid controller. The arm reach, state transitions, rate limits and retries are programmed. The new training fits the two center detectors. The reader and PPO weights transfer from the isolated wrist experiment. The approach assumes one stationary, upright selector at a known height and a clear path. There are no colored target markers or object-ID masks. RGB gets converted to intensity before inference. Exact target position, shaft angle, contact forces and scoring outcomes stay out of the action inputs. They supply reset conditions, training labels, diagnostics and scoring. The two most important remaining assumptions are camera calibration and the family of shapes the reader recognizes.

## Evaluation

Each row uses the same seeded poses across four designs. Graphite, ceramic and brass contributed images for the detectors. Nickel has a tapered paddle and was excluded from detector training. It is still a similar rotary control. The results cover one simulated workcell. They do not measure transfer to clutter, other heights, unknown camera positions or hardware.

| Condition | Seeds | Passed | Median error | 95th percentile | Worst |
| --- | --- | ---: | ---: | ---: | ---: |
| [Random 22–85° request](../benchmarks/arm/base.jsonl) | 71344–71403 | 240/240 | 1.13° | 2.69° | 3.25° |
| [Long 114–171° request](../benchmarks/arm/long.jsonl) | 82070–82097 | 112/112 | 1.13° | 2.25° | 3.74° |
| [Knock during turn](../benchmarks/arm/disturbed.jsonl) | 90400–90425 | 104/104 | 1.10° | 4.19° | 4.69° |
| [Fixed +45° goal](../benchmarks/arm/fixed.jsonl) | 96710–96741 | 128/128 | 1.13° | 2.72° | 3.26° |
| [Fixed −30° goal](../benchmarks/arm/negative.jsonl) | 105312–105343 | 128/128 | 1.17° | 2.50° | 2.92° |
| [Independent start and goal, uniform ±90°](../benchmarks/arm/independent.jsonl) | 110310–110349 | 160/160 | 1.11° | 2.80° | 3.33° |

The first four rows include regression cases used in controller development. Before adding the fine adjustment limits, four short turns reached +45° within tolerance but fell short on loaded contact, and brass seed 90404 finished 5.21° away after a knock. The last two rows use fresh seeds evaluated after fixing the controller. None of the trial records were used to train the networks. The [summary](../benchmarks/arm/summary.json) includes checkpoint hashes, per-design counts and quantiles.

All 872 trials across 218 pose seeds finished within 5°. Median absolute error was 1.13°, with 95% at or below 2.78°. All 836 starts outside tolerance also met the physical grasp and release criteria. Of the 36 starts already within tolerance, 35 ended after the visual check and one made a small correction. The arm used multiple grasps on 221 trials. Median center error fell from 0.427 mm after survey to 0.093 mm after palm refinement. Median physical XY error at the last pregrasp was 0.223 mm.

The fixture center varies over x = 187–340 mm and y = −317 to −82 mm. The initial fingertip position varies over x = 160–313 mm, y = −326 to −78 mm and z = 754–808 mm. Initial yaw ranges from −0.46 to +0.42 rad. The hand starts more than 107 mm away in XY. For unreachable starts, reset lowers z in 8 mm steps while keeping XY fixed. Both heights are logged. The panel finish, table color, key light direction and intensity, drum friction (0.65–1.30), viscous drag (0.001–0.0023) and independent Gaussian RGB noise (σ = 8 on a 0–255 scale) vary across trials.

A successful turn must finish within 5° of the requested angle with shaft speed below 0.1 rad/s, release the knob with a half-gap above 28 mm, withdraw and avoid unrelated contacts. For an initial error above 5°, both pads must load the dial for at least 40 ms in total, with over 0.055 rad of absolute net shaft travel during simultaneous load. The simulator checks contact constraints at 1 kHz using a 0.01 threshold on the first constraint force per contact. The disturbance adds 7.5 rad/s against the requested direction at tick 22 of the first turn, after selecting the command.

Two separate controls blanked the survey or palm image before adding noise. The low-contrast check stopped all [24 survey trials](../benchmarks/arm/blanksurvey.jsonl) before approach and all [24 palm trials](../benchmarks/arm/blankpalm.jsonl) before grasp. These checks verify failure handling for missing images. They do not test robustness to a plausible but incorrect image.

## Reproduce the measurements

From the repository root, use the packaged weights with the normal project environment. For headless Linux with NVIDIA rendering, set `MUJOCO_GL=egl` and ensure EGL can access the GPU. A Linux system with only Mesa can use `xvfb-run -a`. Reduce `--jobs` for limited GPU memory. Each worker owns its renderers and writes a per-design JSONL file. Omitting `--jobs` only merges existing files, so use the same environment and weights as the run.

```sh
uv run --locked python experiments/rotary/arm_report.py --jobs 4 --root runs/eval --out runs/report
uv run --locked python experiments/rotary/arm_film.py
```

For one subset, pass a selector name to the evaluation script. Add `--goal 45`, `--long`, `--independent`, `--kick`, `--blind survey` or `--blind palm` to match the corresponding case in [the suite definition](../experiments/rotary/arm_report.py).

```sh
uv run --locked python experiments/rotary/arm_eval.py nickel --seed 71344 --count 60 --noise 8 --out runs/eval/base
```

## Train the two center detectors

The training run used an NVIDIA L40S, MuJoCo 4.0.1, EGL and PyTorch 2.11.0 with CUDA. Keep the Isaac Lab environment for [the original wrist policy](../experiments/rotary/README.md) separate. Use a CUDA-enabled PyTorch build for the last two commands. The two fitted models are written under `runs/arm/`. The CLI loads `survey.npz` and `palm.npz` from [the rotary checkpoint directory](../src/taku_live/checkpoints/rotary). To evaluate a retrained pair, copy both files there in a separate checkout and rerun the suite. The recorded digests in the published report belong to the original weights.

```sh
uv run --locked python experiments/rotary/arm_collect.py graphite --seed 563 --count 2400
uv run --locked python experiments/rotary/arm_collect.py ceramic --seed 564 --count 2400
uv run --locked python experiments/rotary/arm_collect.py brass --seed 565 --count 2400
uv run --locked --with torch==2.11.0 python experiments/rotary/arm_train.py survey --epochs 65
uv run --locked --with torch==2.11.0 python experiments/rotary/arm_train.py palm --epochs 65
```

[Collection](../experiments/rotary/arm_collect.py) samples a displaced arm for the survey view and a perturbed near-grasp pose for the palm view. It resamples unreachable training poses to collect 7,200 paired images. Each detector uses 6,480 training and 720 validation images. Supervision comes from the rendered center projection. [Training](../experiments/rotary/arm_train.py) applies up to three pixels of translation, ±4% scale and Gaussian noise up to 0.034 in normalized intensity. AdamW optimizes heatmap cross-entropy and a coordinate loss. Validation images measure localization. Simulated rollouts measure task success. Rendering and floating-point differences can change individual trajectories across machines.
