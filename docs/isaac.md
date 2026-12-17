# Signal chain · Taku in Isaac Sim 6

For the current RGB controller, see [RGB skill policies](rgb.md). This page documents the earlier depth baseline. Use `--depth` to run it.

A single right arm seats a guided plug, moves a fader, turns a dial and depresses a spring key. Each operation begins with a fresh camera survey. The four controls share one scene and keep their state between skills.

[Watch the film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-isaac.mp4) · [Download all 380 samples](../benchmarks/isaac/episode.json.gz) · [Inspect the score](../benchmarks/isaac/score.json)

![The studio and close-ups of the measured grasp, insertion, slider and key](media/taku-isaac.jpg)

The filmed take uses seed 36 and a fixed high-level request. It ran on an NVIDIA L40S with PhysX stepping at 480 Hz and commands at 30 Hz. Rendering and policy execution ran offline. It starts at −54.07° and 25.76% level.

| Operation | Requested | Measured |
| --- | --- | --- |
| Insert | 48 mm guided travel | 0.005 mm short of the stop |
| Slide | 78% | 77.992% |
| Rotate | +22° | +22.143° after release |
| Press | At least 7 mm and return | 8.954 mm, then back to zero |

### Eight additional trials

The [fixed verification set](../experiments/isaac/verify.py) uses seeds 221–228, two per design. All eight passed the full sequence. The largest observed errors were 0.017 mm of unseated travel, 0.089 percentage points of level and 1.259° of rotation. Peak key depression ranged from 8.891 to 8.964 mm. The [individual results](../benchmarks/isaac/scores.jsonl) include both goals and measurements. These are simulation values for constrained mechanisms.

This is a small integration check. The same order and known panel layout appear in every run. Seven trials turn the dial in the positive direction and one in the negative direction. All three additional designs use variants of the same four mechanisms. To rerun the set, use `python experiments/isaac/verify.py --out runs/validation` with a new output directory. Add `--rescore` to evaluate recordings already there.

## Reproduce on Linux

Use an RTX-capable GPU with working Vulkan and Python 3.12. Keep Isaac in a separate environment. Read the [NVIDIA installation and license instructions](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/installation/install_python.html) before the first launch. The commands below assume an ordinary Linux account. If the instance runs as root, also set `OMNI_KIT_ALLOW_ROOT=1` for the session. The script launches Kit headless.

```sh
uv venv --python 3.12 .venv-isaac
. .venv-isaac/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" --index https://pypi.nvidia.com \
  --index-strategy unsafe-best-match 'isaacsim[all,extscache]==6.0.0.1'
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1
python scripts/fetch_assets.py
python experiments/isaac/fetch_studio.py
python experiments/isaac/run.py --depth --seed 36 --angle 22 --level 78
cat runs/isaac/score.json
```

The first launch builds renderer caches. The default output folder is `runs/isaac`. Assign a separate `--out` directory for each new trial to preserve earlier recordings. `--preview` saves the calibrated survey views and skips motion. For a single dial use `--tasks dial`. Other fixtures are available with `--style night`, `field` and `prototype`. Each seed randomizes starting arm joints, handle positions, panel tilt and height, calibration, gripper camera mounting, slider mass, damping and surface friction. Robot starts are sampled on the far side of the panel, above 787 mm, to keep the first control visible. There is no guarantee that every target or combination is reachable.

### Optional language plan

The default example specifies the task order and numerical targets directly. For language input, use the ordinary project environment on your own computer with your API credentials. The following command sends the prompt to the specified model. An optional `--image view0.jpg` also sends that survey JPEG. The planner can request a subset of the controls, an order and two scalar targets. The validator rejects repeated operations, unsupported names, non-finite values and out-of-range requests.

```sh
uv run python -m taku_live.console_plan "Connect the plug, set level to 78 percent, turn the dial to +22 degrees and press record." --out runs/take.json
```

Copy only the resulting JSON to the machine running Isaac and use `python experiments/isaac/run.py --depth --plan runs/take.json` in the Isaac environment. This adapter makes one high-level planning request. The local controller makes the subsequent feedback decisions. A live API call is optional.

## What the controller can see

* The [asset reader](../experiments/isaac/taku.py) reads the pinned Taku XML and OBJ files directly. It extracts joint axes, bounds, offsets, masses and inertia diagonals. The right arm is a seven-axis PhysX articulation with two prismatic fingers. The rest of the robot holds a fixed posture. The demo approximates gravity compensation with disabled gravity on the moving bodies and uses simplified contact shapes at the fingers. Self-collision and full-body collision avoidance are outside this experiment.
* The [survey and wrist cameras](../experiments/isaac/sensor.py) use Isaac Replicator. The [visual estimator](../src/taku_live/console_vision.py) back-projects noisy image-plane depth using calibration. It knows the rack layout and approximate control heights. It measures the visible raised surfaces and reads the dial's physical pointer from its relief. Color is available for review and optional planning. There are no colored tracking markers. This geometric estimator depends on this panel design.
* A [learned reach network and joint head](../src/taku_live/joint_policy.py) use the measured grasp frame and joint encoders for seven joint increments at 30 Hz. The reach model was trained by imitation, the joint mapping with a forward-motion loss. Their existing weights transfer into Isaac. The runtime uses forward kinematics and learned velocity predictions without an IK solver. The prior [training notes](joint-dial.md) describe the origin of these weights.
* The new [contact network](../src/taku_live/console_contact.py) takes residual travel, measured half-gap, desired opening and squeeze demand. A [differentiable rollout objective](../experiments/console/train.py) fits the network with randomized travel, grip widths, lag, gain and load. It shares parameters across gripping, translating, pressing and turning. Train with PyTorch on CUDA using `python experiments/console/train.py`. The default output is `runs/console/contact.npz`. There is no online policy training during filming.
* The [skill sequencer](../experiments/isaac/control.py) defines phase order, control-specific axes, tool offsets and stopping rules. The plug slides on a physical rail into a socket. Free-space cable routing, end-to-end pixel RL, and generalization to arbitrary unseen instruments remain open problems.

## Inspect the take

`episode.json` contains each measured body pose, aperture, arm encoders, active phase and instrument state. The score uses final positions after release. It allows 1.5 mm remaining travel on the plug, 3 percentage points of fader error and 4° of angular error. The key must reach 7–10 mm depression and return within 0.5 mm. Each operation must end with a gripper half-gap above 30 mm and the tip above 65 mm in panel coordinates. The [scorer](../src/taku_live/console_score.py) is separate from the policy. Inspect the raw images in the same directory to diagnose occlusions.

For the film, install FFmpeg, Ubuntu fonts and DejaVu Sans Mono. The renderer reads the recorded Isaac poses in chronological order. It holds the opening and closing poses for establishing shots. The edit plays each 30 Hz sample at 24 fps (0.8×), adds measured telemetry and synthesizes a soundtrack. The audio is sound design.

```sh
python experiments/isaac/film.py --scout --width 1280 --out runs/scout --samples 8
python experiments/isaac/film.py --width 1920 --samples 8 --settle 2
python experiments/isaac/edit.py
```

Use `--input benchmarks/isaac` on both the film and edit commands to reproduce the cut from the published capture. Use a fresh output folder for a different episode. The default edit writes `runs/taku-isaac.mp4`. If the container lacks OptiX denoiser weights, make the matching driver package's `nvoptix.bin` available at `/usr/share/nvidia/nvoptix.bin`. Omitting `--samples` selects RTX real-time rendering.

## Assets

Taku geometry comes from [Dyna Taku in the Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/dyna_taku), under its upstream license. The studio uses Poly Haven's [Studio Small 09](https://polyhaven.com/a/studio_small_09) and [Wood Table 001](https://polyhaven.com/a/wood_table_001), both [CC0](https://polyhaven.com/license). The fetch scripts verify checksums. The scene, controls, camera work, training and inference code live in this repository. NVIDIA software and third-party assets retain their own terms.
