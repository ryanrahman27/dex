# Visual joint control on the full Taku arm

[Watch three simulated turns](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-joint.mp4) · [Run records](../benchmarks/joint) · [Policy](../src/taku_live/joint_policy.py) · [Training code](../experiments/joint)

![Taku grasping a tilted dial, side camera and palm images, target and measured angle](media/taku-joint.jpg)

## Try it

From the repository root, use Python 3.12 with a working OpenGL context. The packaged checkpoints run with NumPy. No API key, CUDA or PyTorch is needed to run the dashboard.

```sh
uv sync --locked
uv run --locked python scripts/fetch_assets.py
uv run --locked taku arm-dial --serve --port 8018
```

Open [Arm Lab](http://127.0.0.1:8018). Seed **1134** starts with a raised, tilted fixture. The robot partly blocks the primary view. Look for **SIDE RGB-D**, then watch the palm corrections count increase. Enter **45** in **Goal °** and click **Randomize** to keep the target while varying the scene. Clear the goal to sample a new one. **Long turn** loads a −73° to +79° nickel dial. **Knock dial** adds a disturbance during the first grasp.

The two large images, measured angle and fixture metadata are for review. The small left image shows the RGB channel of the selected survey camera. The small right image shows the latest palm observation. The white trace is the angle estimate used to issue the command. Green shows the actual shaft angle after the physics step. Local rendering can take longer than simulated time. The film plays at 0.8× with an initial hold on each case.

```sh
uv run --locked taku arm-dial --seed 1134
uv run --locked taku arm-dial --design nickel --seed 4021 --start -73 --goal 79 --video runs/turn.mp4
uv run --locked taku arm-dial --design ceramic --seed 4044 --start -42 --goal 27 --kick
```

## What controls the robot

The arm has seven dynamic right-arm joints and a coupled gripper. The base, left arm and torso remain fixed. The knob has a passive hinge. Finger contact turns it. MuJoCo steps the position drives at 1 kHz and the joint policy updates at 30 Hz.

1. **Find the face.** A heatmap CNN processes the 192 × 192 RGB survey image as 96 × 96 grayscale. Around its prediction, [depth processing](../src/taku_live/joint_vision.py) fits a plane and circular rim to a calibrated 384 × 384 range image. If the fit fails, a second calibrated camera gets one attempt. The estimated surface center and normal define the grasp frame.
2. **Reach.** A learned network takes the offset to the visual grasp in the estimated face frame and a reach or withdrawal flag. It predicts a translation and a completion score. A second network maps the current commanded arm posture to a local motion map. Combining its output with the learned translation and wrist orientation error produces seven joint increments. The controller samples this learned field twice per tick using midpoint integration to reduce sideways drift during rotation. It clips joint references to the actuator limits.
3. **Correct the approach.** Every third reach tick the controller samples palm RGB. When the target projects near the middle of the image, a second heatmap network estimates the center. The controller fuses that observation with its current estimate. Three final palm images refine the center. The learned completion signal must hold for three ticks. No prerecorded pose sequence or runtime inverse kinematics solver drives the arm.
4. **Grasp and turn.** The wrist reader samples a polar grid around the projected center, estimates the lever direction and compensates for camera rotation. The [Isaac Lab PPO policy](../experiments/rotary/README.md) controls jaw closure, release and wrist rotation using the visual error, hand measurements and previous commands. The learned joint head continues to drive all seven joints during the turn. After a fresh angle check the controller may regrasp, up to four cycles. The withdrawal uses the learned reach network in exit mode.

**Training and runtime are different.** The reach network imitates synthetic collision-clearing motions and learns a completion classifier. Its joint head learns a local inverse motion map from a forward kinematics loss. A damped solve generates training postures offline. Runtime samples a stored reset bank with joint jitter, then uses forward kinematics, encoder readings, calibrated camera transforms and learned weights. The evaluation disables the old solver. [Regression tests](../tests/test_joint_dial.py) also disable the waypoint routine, old motor step and MuJoCo Jacobian call.

This is a modular controller. Full-arm training used imitation and supervised learning. Reinforcement learning supplies the existing contact policy. Handwritten code still fits the depth surface, defines a grasp offset 31.35 mm below the face, converts orientation errors, selects the turn subgoals, limits rates, checks camera consistency and manages retries. The simulated fixture transform and actual shaft angle supply resets, training labels, optional disturbances and grading. Neither is an input to the policy.

## Randomization and scope

| Variable | Distribution or range |
| --- | --- |
| Panel position | x 187–340 mm, y −317 to −82 mm, with the base raised 19–50 mm above the table |
| Shaft direction | Two independent slopes drawn from ±0.115, approximately ±6.56° on each axis |
| Arm start | 1,551 stored postures plus ±0.013 rad per joint, with starting tip height above 768 mm and lateral separation over 111 mm |
| Primary camera | x 0.84–1.21 m, y −0.39 to −0.01 m, z 1.55–1.93 m |
| Side camera | x 0.34–0.61 m, y −1.06 to −0.79 m, z 1.75–2.05 m |
| Camera aim | Focus jitter ±14 mm per axis, variable roll and field of view |
| Palm camera | Lateral offset ±3 mm per axis, axial offset 64–69 mm from the tip reference, roll ±0.12 rad |
| Appearance and physics | Four designs, randomized lighting, panel and table color, drum friction 0.65–1.30 and damping 0.001–0.0023 |
| Observation noise | Gaussian RGB noise σ = 8 on 0–255, depth noise σ = 0.1 mm in the benchmark |

The camera mounts are randomized **and calibrated**. The controller still needs their intrinsics and extrinsics. The depth fitter expects a single raised circular selector within a known workspace and a radius between 16 and 27 mm. The three training finishes were graphite, ceramic and brass. Nickel has a different tapered handle but shares the same basic geometry. The benchmark does not establish reliability on arbitrary objects, fully obscured targets, uncalibrated cameras or hardware.

## Frozen evaluation

The [suite](../experiments/joint/suite.py) ran in MuJoCo 4.0.1 with EGL on an L40S. Each of 128 new scene seeds was paired across four knob designs. All 512 records are included. Candidate resets already in collision are resampled before motion and counted in each record. Four records needed this check. No failed rollout was replaced.

| Condition | Seeds | Pass | Median error | 95th percentile |
| --- | --- | ---: | ---: | ---: |
| [Random start and goal](../benchmarks/joint/random.jsonl) | 173300–173343 | 176/176 | 0.79° | 3.09° |
| [Long turns, 129–162°](../benchmarks/joint/long.jsonl) | 175300–175321 | 88/88 | 0.76° | 2.94° |
| [Knock during grasp](../benchmarks/joint/knock.jsonl) | 177300–177319 | 80/80 | 0.99° | 3.15° |
| [Move fixture 5 mm during approach](../benchmarks/joint/slide.jsonl) | 179300–179323 | 96/96 | 0.80° | 3.07° |
| [Fixed +45° goal](../benchmarks/joint/fixed.jsonl) | 181300–181317 | 72/72 | 1.02° | 3.10° |

The knock adds 7.5 rad/s against the requested direction at tick 22 of the first turn. The slide is an external XY shift at tick eight after the survey. The policy receives no event or displacement signal. The median residual center error after palm corrections was 0.383 mm on the slide trials.

The [combined report](../benchmarks/joint/summary.json) gives a median error of 0.85°, 95th percentile 3.10° and maximum 4.23°. All 508 starts more than 5° from the target met the loaded-grasp criterion. Four began in tolerance and ended without a turn. There were 121 trials with multiple turn cycles and 31 using the side camera. Grading requires the following.

- Final error at most 5°, shaft speed below 0.1 rad/s, release with a half-gap above 28 mm, no unrelated contacts, at least 40 mm withdrawal along the true axis and no contact at the end.
- For starts outside tolerance, at least 40 ms cumulative two-pad load during turns and over 0.055 rad absolute net travel while loaded. The first constraint force on each pad contact must exceed 0.01 in the simulator.
- In separate missing-camera controls, all [12 blank survey cases](../benchmarks/joint/blank-survey.jsonl) stopped before reaching and all [12 blank palm cases](../benchmarks/joint/blank-palm.jsonl) stopped before grasp. These controls test missing-image handling only.

## How much does visual feedback help?

In a separate [paired control](../benchmarks/joint/frozen.jsonl), we repeated the 96 shifted-fixture trials with the center held at the initial RGB-D estimate. The simulator still captured palm frames at the same cadence, the angle reader still ran, and the turn policy had the same inputs available. Only updates to the estimated center were disabled. These controls are excluded from the 512 task trials.

| After the 5 mm shift | Loaded grasp | Passed | Median pregrasp error | Median final angle error |
| --- | ---: | ---: | ---: | ---: |
| Palm center updates on | 96/96 | 96/96 | 0.975 mm | 0.80° |
| Center frozen | 67/96 | 18/96 | 5.046 mm | 16.84° |

The difference measures the contribution of live center corrections under this specific disturbance. To repeat the comparison, run the following loop in Bash. Compare rows by design and seed.

```sh
for design in graphite ceramic brass nickel
do
  uv run --locked python experiments/joint/evaluate.py "$design" --seed 179300 --count 24 --slide --out runs/active
  uv run --locked python experiments/joint/evaluate.py "$design" --seed 179300 --count 24 --slide --freeze-center --out runs/frozen
done
```

## Reproduce or retrain

The first command evaluates packaged weights. The second renders the film. Both disable the baseline solver. For headless NVIDIA setups use EGL. Reduce the worker count on smaller machines.

```sh
uv run --locked python experiments/joint/suite.py --jobs 4
uv run --locked python experiments/joint/film.py
```

Training used Python 3.12, MuJoCo 4.0.1 and PyTorch 2.11.0 with CUDA. From the repository root use the following Bash commands with the assets installed. The five outputs are saved under `runs/joint`. The existing PPO actor and palm locator are loaded from [the rotary checkpoints](../src/taku_live/checkpoints/rotary).

```sh
export MUJOCO_GL=egl
train() { uv run --locked --with torch==2.11.0 python "$@"; }
train experiments/joint/motor.py
train experiments/joint/reach.py
train experiments/joint/collect.py graphite --seed 57000
train experiments/joint/collect.py brass --seed 60000
train experiments/joint/collect.py ceramic --seed 63000
train experiments/rotary/arm_train.py survey --data runs/joint --epochs 55
train -m experiments.joint.wrist graphite --seed 21000
train -m experiments.joint.wrist brass --seed 26000
train -m experiments.joint.wrist ceramic --seed 31000
train -m experiments.joint.wrist fit
uv run --locked python experiments/joint/suite.py --weights runs/joint --out runs/retrained --jobs 4
```

The joint head trained for 24,000 updates and the reach network for 14,000. The survey detector used 6,600 views with 720 held out. The angle reader was adapted on 12,600 palm views with 10% held out. A later reset check excludes initial self-collisions, so regenerating the original image sets can change a few frames. Retraining and rendering can also differ with hardware and library versions. The released checkpoints and raw evaluation records are the reference.
