# Signal chain · RGB skill policies

[Watch the 1080p take](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-rgb.mp4) · [Score](../benchmarks/rgb/score.json) · [Recorded poses and commands](../benchmarks/rgb/episode.json.gz) · [Camera images](../benchmarks/rgb/observations.zip)

![Taku operating the console from RGB in the loft](media/taku-rgb.jpg)

The Taku arm uses two RGB views to operate four passive mechanisms in Isaac Sim 6. This is one continuous simulation with one reset. The released clip uses a **local plan**. The Astra interface is available for live requests. The film labels the planner separately from the active low-level skill.

| Loft, seed 226 | Start | Request | After release |
| --- | ---: | ---: | ---: |
| Guided plug | 0 mm | 48 mm | 48.000 mm |
| Fader | 7.978% | 72% | 72.985% |
| Dial | −46.779° | +18° | +17.112° |
| Record key | 0 mm | Press and return | 9.000 mm peak, 0 mm at rest |

The inset holds the most recent survey or wrist image consumed by the policy. The four-digit image counter advances on a new read. Seven bars show signed joint targets relative to the previous encoder reading, clipped to ±0.1 rad for display. The numerical readout at bottom right comes from a separate PhysX evaluator. The controller cannot read it. All 394 control samples are shown in order at 24 fps with introductory and closing camera moves, followed by a diagram of the control system. Physics ran at 480 Hz and motor commands at 30 Hz of simulated time. The film uses offline RTX path tracing of the recorded poses. Neither control nor rendering is a real-time speed claim.

## Run the arm

Start in the repository root with the [Isaac environment and assets](isaac.md#reproduce-on-linux). The tested environment used an L40S, Python 3.12, Isaac Sim 6.0.0.1, PyTorch 2.11.0+cu130 and Pillow 12.1.1. Use a CUDA-enabled PyTorch build in that environment. The trained RGB heads are in [checkpoints/rgb](../src/taku_live/checkpoints/rgb).

```sh
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python experiments/isaac/run.py --rgb --profile film --seed 226 --style loft \
  --level 72 --angle 18 --out runs/loft
cat runs/loft/score.json
```

For a different initial configuration, change the seed. For a new order, use `--tasks dial level key`. The default is the adaptive RGB profile. Set `--profile film` to reproduce the controller in the video. The earlier [depth experiment](isaac.md) remains available with `--depth`. Each run needs its own output directory. GPU timing, renderer noise and simulation tolerances can affect the result. Use the recorded take for exact pose playback.

## Give Astra a request

Run a preview in Isaac using the intended scene and seed. The planning image is optional. A local high-level request requires no API account.

```sh
python experiments/isaac/run.py --rgb --preview --seed 226 --style loft --out runs/preview
```

Use the regular project environment for the following command. If the GPU instance is separate, first copy the preview JPEG to your local computer. The command makes one paid API request with the text and optional survey. It reads `OPENAI_API_KEY` or prompts without echoing the key. Choose a model available to your account. The saved planner record includes the instruction, the returned model name, the image checksum and the validated plan. Review the text before sharing it.

```sh
uv run python -m taku_live.console_plan \
  "Seat the plug, set level to 72%, turn the dial to +18 degrees and press record last." \
  --model gpt-6.3-astra --image runs/preview/survey.jpg \
  --out runs/plan.json --receipt runs/planner.json
```

Transfer the two JSON files to the Isaac host. The API key can stay on the planning computer. A missing or invalid model response stops planning. The runner rejects mismatched records and unknown commands before loading Isaac.

```sh
python experiments/isaac/run.py --rgb --seed 226 --style loft \
  --plan runs/plan.json --receipt runs/planner.json --out runs/voice
```

The [planner](../src/taku_live/console_plan.py) chooses a sequence of controls and two target values once. It cannot request joint commands. The overlay uses the model name in the supplied record. A record is ordinary JSON and carries no cryptographic attestation. With no record the editor displays a local plan and marks Astra offline.

## What is learned

| Component | Inputs | Outputs |
| --- | --- | --- |
| Survey CNN | One 160 × 160 RGB frame | Four coarse grasp positions |
| Hand CNN | Wrist RGB, selected task | Local 3D correction, half-width, rail position and surface orientation estimates |
| Rail CNN | Wrist RGB | Fader travel, rail midpoint relative to the wrist and heading |
| Pointer CNN | Wrist RGB | Direction vector in the wrist frame |
| Reach and joint networks | Goal residual, joint encoders, forward kinematics | Approach or withdrawal and seven joint increments |
| Contact network | Motion error, grip aperture and closure demand | Incremental motion, jaw command and completion signal |

The [rig](../experiments/isaac/rgb_rig.py) attaches only an RGB annotator. The [CNNs](../experiments/isaac/rgb_net.py) receive no camera matrices, depth, masks, object poses or scene identifiers. The [controller](../experiments/isaac/rgb_control.py) takes a new survey per operation, samples the wrist every other command near the target, checks the fader after release and reads the pointer on every turn command. The reach and contact loops also use encoders. During a linear stroke, displacement comes from arm feedback. A visual fader check can trigger one more grasp.

These are supervised visuomotor modules coupled to [previously learned joint control](joint-dial.md) and a [contact network](../experiments/console/train.py) trained with differentiable rollouts. There is no runtime IK or depth back-projection in RGB mode. The phase order, stroke limits, axis conventions, tilt compensation, filtering, retry rules and thresholds remain explicit code. The panel has a familiar layout and fixed travel ranges. The plug is rail-guided. The simulation uses a fixed torso, a seven-axis right arm, simplified fingertips and gravity compensation. Free-space wiring, unfamiliar mechanism classes, end-to-end pixel RL and physical hardware are outside these results.

## Render the measured run

Install FFmpeg with H.264 and AAC support and DejaVu fonts on Linux. To render a new passing take, replace `benchmarks/rgb` with its run folder in both commands. The editor and renderer reject a failed run for the final film.

```sh
python experiments/isaac/film.py --input benchmarks/rgb --out runs/frames \
  --width 1920 --samples 6 --settle 2
python experiments/isaac/edit.py --input benchmarks/rgb --frames runs/frames --out runs/taku-rgb.mp4
```

## Training and variation

Run `python experiments/isaac/train_rgb.py --out runs/new-rgb --dry-run` to inspect the recipe. Remove `--dry-run` to collect data and train the heads in a new directory. Test with `--weights runs/new-rgb/weights`. Run the commands in the Isaac environment. Each capture process starts its own renderer.

* **Scene.** The training designs are studio, night and field. The test designs are loft, prototype and gallery. They add changes such as ribs on the caps, round handles, different dial detailing, physical dimensions, surrounding equipment and wall treatments. The test combinations are withheld from image training. Some individual components occur in both groups. All panels share their overall arrangement.
* **Geometry and dynamics.** The panel moves up to 18 mm horizontally per axis, spans 14 mm in height and rotates up to about 4.4° in yaw. Tilt in each horizontal direction varies up to approximately 2.6°. Handle offsets, slider mass (42–100 g), friction (0.64–1.38) and damping (1.1–3.8) vary by seed. The training renderer also scales individual caps and varies the arm posture, gripper gap, pointer angle and fader travel. The renderer uses privileged coordinates as training labels. It does not deliver them to the actor.
* **Appearance and cameras.** Lights vary in color and intensity. Diffuse colors, roughness and metallic response change. The survey camera moves within a 22 × 26 × 30 cm volume and its aim, zoom and roll vary. The wrist mount varies by ±1.1 mm laterally with a 3 mm height range, roll and field of view jitter. Training includes random exposure, white balance, noise, reflections across the image for the hand and rail heads, and rotation and rescaling for the pointer. The deployed rig adds pixel noise before inference.
* **Training data.** The VM collected 12,000 mixed survey and wrist examples plus 4,800 focused wrist examples. A small classifier filtered inconsistent view labels after stale frames appeared during the pilot. It retained 15,291 images including 2,268 surveys. The filter cannot detect all stale data. The rail network also used 1,400 fresh close views from the studio. Its training schedule added 200-image groups as they arrived. The second rail reader used 5,400 refreshed frames, 1,800 per training design, including those 1,400 images. Across all heads, 22,200 images were collected before filtering and splitting.
* **Reproduction.** The initial captures used one to three subframes per read. The current recipe refreshes before reading every image and replays the rail schedule. It is intended for retraining, without a bitwise match to the pilot data. A periodic image split in the trainer is a fitting diagnostic. Use complete new simulation episodes to measure transfer.

## How well did it transfer?

The **adaptive controller with recovery passed 6 of 6 final trials** on [seeds 3010–3015](../benchmarks/rgb/holdout.jsonl). Those seeds were run after all recovery changes were frozen. This sample is too small to estimate reliability across unfamiliar hardware.

Before adding recovery, the adaptive controller passed **3 of 6 fresh trials** with no changes between runs. It seated all six plugs. Two round faders jammed during approach, so the arm stopped before attempting their dials and keys. A third fader finished at 21.77% for a 26% target. Four dials and four keys were attempted and all eight of those actions passed. The six seeds are new, but the three design families had already been used during development. This experiment does not establish transfer to arbitrary instruments or rooms.

![Actual RGB survey and wrist images from the six fresh trials](media/taku-rgb-views.jpg)

Each row shows the initial survey and the last wrist image from each approach. A missing view means the run ended before reaching that task. The pass or miss label on the left applies to the whole sequence.

| Controller | Evaluation | Complete sequences |
| --- | --- | ---: |
| [Film](../benchmarks/rgb/scores.jsonl) | Development seeds 920–927 | 3/8 |
| [Guarded](../benchmarks/rgb/guarded.jsonl) | Same seeds, after adjusting approach and withdrawal | 6/8 |
| [Adaptive](../benchmarks/rgb/adaptive.jsonl) | Same seeds, after grip and rail changes | 8/8 |
| [Adaptive](../benchmarks/rgb/fresh.jsonl) | Fresh seeds 1541–1546 | 3/6 |
| [Adaptive with recovery](../benchmarks/rgb/recovery.jsonl) | Replay of 1541–1546 after tuning | 5/6 |
| [Adaptive with recovery](../benchmarks/rgb/holdout.jsonl) | Final holdout seeds 3010–3015 | 6/6 |

The filmed seed is outside both sets. The development scores reflect repeated tuning. The three profiles share the same survey, hand, rail, pointer and motor networks. Guarded adds early closure after three consistent near-target observations for plugs and faders and raises the withdrawal target by 9 mm. Adaptive additionally averages the two learned rail estimates and checks for a stable finger gap under a squeeze command. Finger encoders provide indirect evidence of resistance. They cannot establish a secure grasp in every pose.

Scoring uses the [original post-release criteria](../src/taku_live/console_score.py). The plug must finish within 1.5 mm of its stop, level within 3 percentage points and dial within 4°. The key must travel 7–10 mm and return within 0.5 mm. The arm must retract above 65 mm with a finger half-gap over 30 mm for every requested control. A stopped run counts as a failure. An unattempted task can have a numerical reading because the scorer records every mechanism throughout the run.

```sh
python experiments/isaac/verify.py --rgb --profile adaptive --out runs/development
python experiments/isaac/verify.py --fresh --out runs/fresh
python experiments/isaac/contact_sheet.py --input runs/fresh --out runs/observations.jpg
```

The verifier writes `scores.jsonl` before returning a nonzero status if any case failed. Use `--rescore` with an existing output directory to repeat just the scoring step.

### Recovery experiment

Use `--recover-obstruction` with RGB to enable two follow-up changes. If the finger gap stays too small during an open approach, the controller can lift once, reopen, and reacquire the handle. The survey network's height estimate sets the lift and bounds the next descent. A corrective slide combines the midpoint estimates from both approaches. This reduces the impact of a noisy close view.

The change was developed after looking at the failures on seeds 1542, 1544 and 1546. Replaying those seeds tests a repair. The [recovery replay](../benchmarks/rgb/recovery.jsonl) completed 5/6 sequences. Seed 1544 reached the end of the chain but stopped the fader at 24.89% for a 29% request. The last six seeds (3010–3015) were reserved for a separate evaluation with recovery enabled. The [case definitions](../experiments/isaac/verify.py) include the control style, target level and target angle.

```sh
python experiments/isaac/run.py --rgb --recover-obstruction --style gallery --seed 1542 \
  --level 72 --angle -24 --out runs/reacquire
python experiments/isaac/verify.py --fresh --recover-obstruction --out runs/recovery
python experiments/isaac/verify.py --holdout --recover-obstruction --out runs/holdout
```
