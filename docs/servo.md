# Continuous visual servoing

The robot gets a fresh oblique RGB frame for every policy tick. Each skill updates its reference while the target is visible. The task planner still chooses a single skill at a time. For a baseline with a single overhead measurement per skill, see [the first vision controller](vision.md).

## Try the closed loop

Run the following from the checkout after [setup](../README.md#run-it). OpenGL is required. The bundled network runs locally with NumPy on the CPU.

```sh
uv run taku demo --servo --seed 42
uv run taku serve --servo --port 8004
```

Open [the local dashboard](http://127.0.0.1:8004), choose **Policy RGB**, then **Pick → Blue → Execute skill**. During tracking, the feed shows a JPEG preview of the 128 × 128 image used by the actor. **Frames read** counts CNN evaluations. **Encoder time** measures the network forward pass only. Try **Place → Left bin · Teal** and watch how the arm clears the camera before checking free space.

To enable Astra, run the next command and open [mission control](http://127.0.0.1:8002). It uses [the same bounded image-based planner](openai.md). Only the local controller sees the high-rate feed. Model requests occur between skills. For a local desktop handoff, select **Skydive** in the controller menu.

```sh
uv run taku serve --servo --controller openai --model gpt-6.3-astra --port 8002
```

## What an action means

| Loop | Nominal timing | Output |
| --- | --- | --- |
| Planner | Once per decision | Pick a color, place into a tray, report done or stop |
| Camera and CNN | 25 Hz | Horizontal displacements to three blocks and two trays, plus visual evidence |
| Skill policy | 25 Hz | One bounded XYZ reference and a jaw reference |
| Actuator controller | 100 Hz | Slew-limited joint and finger targets |
| MuJoCo 4.0.1 | 1,000 Hz | Contact dynamics |

There is no queued trajectory. The next tick recomputes the command from the current image, joint angles, velocities, finger gap and phase. A slow render can stretch wall-clock time. The interactive server keeps physics and the policy camera together on one thread. A separate process handles high-resolution previews with at most one request pending.

[The actor](../src/taku_live/servo.py) reads RGB from a camera angled across the worktop. The low-poly robot uses its collision geometry for appearance, so the gripper still obscures objects. Shadows are disabled in this sensor. The network never sees simulator segmentation IDs, object positions or contact labels. An RGB frame is consumed once. Five consecutive missing inputs end the skill with a camera timeout. Insufficient target evidence aborts tracking.

Approach corrections are continuous while the reference is reliable. During descent the pick controller can re-align if an object moves more than 12 mm. Within 47 mm of the tabletop, the fingers can cover the block. During contact and lift, the network still runs but the controller holds the last trusted target and uses proprioception. Placement locks the chosen slot and stops adjusting the tray center within 65 mm of the destination to avoid bias from the carried cube. This controller cannot chase a target through a complete occlusion.

## Retrain the encoder

The [training script](../scripts/train_servo.py) uses PyTorch only for training. The published weights were trained in Ubuntu on a laptop RTX 4060 with PyTorch 2.7.1 and CUDA 12.8. CPU training is supported. For a local experiment with Python 3.12, run

```sh
uv run --with torch==2.7.1 python scripts/train_servo.py --seed 73 --frames 640 --steps 1600 --out runs/trained-servo/servo.json
uv run taku train --vision --out runs/trained-servo --seed 73 --generations 7 --population 16 --trials 5 --workers 4
uv run taku demo --servo --checkpoints runs/trained-servo
```

To isolate encoder changes, copy the existing [pick and place weights](../src/taku_live/checkpoints/vision) into the new directory in place of the second command. The three files are `servo.json`, `pick.json` and `place.json`. The exporter checks that NumPy and PyTorch agree on held-out frames.

The visual network uses a 3 × 3 convolution, 16 feature channels, a 1 × 1 convolution, differentiable spatial pooling and learned projection heads. Randomized scene commands generate 640 images with varying arm poses, block and tray positions. Of these, 576 train the network and 64 measure validation error. Weak color masks bootstrap the attention maps during training. The horizontal displacement loss trains both convolution layers and the action head together. At inference all features come from the trained weights and sensors. The old threshold detector runs only in the baseline and to generate weak training labels.

The image-to-XY path is trained end to end with supervised targets. Separate reinforcement learning by cross-entropy search trained the pick and place networks for speed, grip and lateral corrections. Viewing poses, phase changes, slot selection and inverse kinematics remain engineered. No DINO weights or cloud services are needed for low-level control.

On the validation split the median block displacement error was 2.00 mm and the 95th percentile was 17.10 mm. For trays the corresponding values were 1.77 and 5.39 mm. Occlusions and unusual placements still matter. The workcell has a fixed camera and color palette. This experiment makes no claim about real hardware, novel objects or transfer to another camera.

## Measure a reaction

```sh
uv run python scripts/benchmark_servo.py --axis x --out runs/reaction-x.json
uv run python scripts/benchmark_servo.py --axis y --out runs/reaction-y.json
uv run taku evaluate --servo --seed 20000 --count 10 --out runs/servo-reference.json
uv run taku evaluate --servo --seed 22000 --count 3 --out runs/servo-fresh.json
```

For each controller and seed the benchmark runs an undisturbed reach, resets, then gives the blue block a 0.65 m/s velocity along one axis. The disturbance happens 10 ms after the third alignment command. The next observation is due 30 ms later. Retarget time measures the first 5 mm difference in estimated target from the undisturbed run. Command change measures the first 1 mm difference in the Cartesian reference. Late changes can reflect physical contact. Both are simulation-time measurements. The separate wall-clock measurements cover capture through one 10 ms physics tick, excluding the first frame, dashboard rendering, API calls and the other three physics ticks between observations.

A successful grasp requires a successful skill result, bilateral contact with the requested cube and its center more than 65 mm above the table. This is stricter than checking whether the fingers touch the object. [Inspect all paired outcomes](../benchmarks/README.md). The controllers also differ in camera angle and approach motion, so this comparison does not isolate the effect of frame rate.

[Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) replans over a receding horizon. [Real-time chunking](https://arxiv.org/abs/2506.07339) lets larger policies compute while previous actions execute. Comparing closed-loop response requires matching the camera, task, disturbance timing and hardware. No VLA or diffusion model was benchmarked here.
