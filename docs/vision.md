# Vision-based planning and manipulation

This page covers the single-frame baseline. For fresh camera input at every policy tick, use [continuous visual servoing](servo.md). Both modes give the planner the same image-based interface.

Use `--vision` for both layers. This changes the behavior of the earlier image option. It used to append a picture to measured state. It now selects an RGB planner interface and two visual policies together. Omit the flag to reproduce the [state-assisted baseline](training.md).

![Manual dashboard in RGB mode with block-location labels hidden](media/vision-dashboard.png)

## Run a task

After [setup](../README.md#run-it), try the local scripted benchmark and the interactive controller.

```sh
uv run taku demo --vision --seed 42
uv run taku serve --controller openai --vision --model gpt-6.3-astra --port 8002
```

In Ubuntu, run these from the Linux checkout. The dashboard and visual rollouts need OpenGL. WSLg can provide a display. On a headless Linux machine with Xvfb and Mesa installed, prefix the command with `xvfb-run -a`. The demo uses no cloud model. The API server reads a project key or prompts privately in the terminal. Model calls are billed when you submit a goal.

Open [mission control](http://127.0.0.1:8002). Try “Put blue and green in teal and red in amber.” The intended run takes six robot actions plus a final model decision. A mission can use up to 12 decisions by default, including retries. Select **Stop & hold** to interrupt. Switching to **Manual** or **Skydive** preserves the same visual backend. You can also start directly with `uv run taku serve --vision` on port 8000.

## What each layer sees

| Layer | Inputs | Outputs |
| --- | --- | --- |
| API planner | Current table JPEG, task, declared destinations, fixed tool descriptions and up to six skill results | One pick, place, done or blocked call |
| Desktop agent | Visible dashboard, camera views, goal supplied in its own session and action history | Clicks on the same skill controls |
| RGB detector | One overhead frame per skill, selected color or tray, fixed calibration | Estimated block center or unoccupied slot |
| Neural controller | Image-derived target, seven joint positions and velocities, finger separation, kinematics and local phase | Speed, jaw and two lateral corrections |
| Joint controller | Bounded Cartesian and finger references | Seven arm and one gripper actuator commands |
| Training and evaluation | Simulator ground truth, contacts and recorded trajectories | Rewards, physical grades and diagnostics |

The API request has no object-location labels, grasp identity, simulator coordinates, joint arrays, segmentation IDs or depth maps. Its function schemas remain identical before and after a grasp. The target menu on the dashboard also stays fixed. A missing frame stops visual planning. It never enables the state-assisted controller as a fallback.

The [observation builder](../src/taku_live/orchestration.py) passes only task fields and recent results to the [API adapter](../src/taku_live/planner.py). The table image is independent of the browser view. A new decision waits for a frame at least as recent as the decision timestamp. Replacing the goal, stopping or switching controllers invalidates pending requests.

## How the skills work

1. The robot lifts clear, then moves to a viewing pose to uncover the table. The [camera and encoder adapter](../src/taku_live/sensors.py) renders RGB and computes gripper position by forward kinematics from joint encoders.
2. The [visual controller](../src/taku_live/vision.py) thresholds channel differences and estimates region bounds. It projects the selected color through a calibrated overhead camera onto a known horizontal plane. For a tray it tests two offsets from the detected center for visible block pixels. A missing, badly occluded or out-of-bounds region ends the attempt. Training uses 448 × 448 images. The live server reuses its 960 × 540 renderer with the same vertical field of view.
3. The controller holds this estimate while the arm occludes the target. At 25 Hz, each skill runs a separate 22 → 8 → 4 tanh network with 220 trained parameters. Its inputs are seven joint angles, seven angular velocities, finger separation, two image-derived target coordinates, three Cartesian errors, tip height and a phase indicator. The network modifies speed and finger commands and corrects each horizontal axis by up to 1.8 mm.
4. Hand-designed phases handle approach, descent, grip or release, lift and settling. Bounded inverse kinematics converts the references to joint targets. A finger gap of 32–52 mm is consistent with grasping a 42 mm cube. A gap over 54 mm indicates opening. This check cannot establish which block moved or where it landed.

The color detector, viewing pose, phase transitions and inverse kinematics are engineered. Training optimizes the neural corrections by episodic return. This is a hybrid controller. The image encoder is fixed and each skill takes a single visual measurement. Changes after that measurement can cause a miss. Unseen lighting, camera displacement, different geometry and real hardware remain untested.

## Train and compare

```sh
uv run taku train --vision --seed 73 --generations 7 --population 16 --trials 5 --workers 4 --out runs/rgb
uv run taku demo --vision --checkpoints runs/rgb --seed 42
uv run taku evaluate --vision --checkpoints runs/rgb --seed 20000 --count 10 --out runs/trained.json
uv run taku evaluate --vision --classical --seed 20000 --count 10 --out runs/prior.json
```

The [trainer](../src/taku_live/visual_training.py) uses the cross-entropy method. Each generation evaluates 16 candidate networks on the same five randomized resets. The top four update a diagonal Gaussian. Seven generations give 560 scored episodes per skill. Place trials first run the saved pick network. The reward assigns +5 for physical success after an additional 0.4 seconds and −5 for failure, then subtracts 0.012 per policy tick and 35 times the lateral error in meters capped at 0.05 m. Failed pick setups score −5. Ground truth supplies these scores outside the actor. There is no separate critic.

The [bundled networks](../src/taku_live/checkpoints/vision) use the settings above. Omit `--checkpoints` to evaluate them. With `--vision --classical`, every neural weight is zero and the rest of the visual pipeline stays identical. See the [paired results](../benchmarks/README.md). Both variants passed all the scripted tests. The learned variant reduced mean motion time by 7.8%. The ten seeds vary row assignments and small XY offsets within a single scene.

## Check a mission afterward

The server prints its recording directory at startup. When the model calls `done`, the dashboard displays **Reported done**. A separate snapshot in `claims.jsonl` captures positions, velocities and the declared goals at that instant. Substitute the printed directory in this command.

```sh
uv run taku grade runs/SESSION
```

The grader reconstructs each claim in a separate MuJoCo instance and compares physical outcomes with the declared goals. A held block must be lifted at least 65 mm above the table. Grading returns a nonzero exit status if any claim fails or there are no claims. A matching grade verifies the declared assignment. Check it against the original language instruction yourself. Canceled and blocked missions make no completion claim. The live planner never reads the grades.

State traces are local research artifacts and contain privileged data for replay and evaluation. Keep them out of model inputs. The [boundary tests](../tests/test_vision.py) disable privileged getters during a real pick and place. The [SDK tests](../tests/test_orchestration.py) inspect outgoing payloads with a mock transport and exercise accurate and inaccurate completion claims. The [browser test](../scripts/browser_smoke.py) accepts `--vision` for a no-charge simulated handoff.
