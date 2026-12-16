# Reactive pick and place

[Watch two complete transfers](media/reactive-transfer.mp4) · [Read the results](../benchmarks/README.md#reactive-transfers) · [Inspect the placement policy](../src/taku_live/transfer.py)

A tray slides while an object is already in the air. An object moves sideways under the descending hand. Both situations call for a correction inside the running skill. The orchestrator still requests one pick or one placement at a time.

## Try the moving workcell

After [setup](../README.md#run-it), run a six-skill sort or open the dashboard.

```sh
uv run --locked taku demo --reactive --moving-trays --seed 42
uv run --locked taku serve --reactive --moving-trays --port 8007
```

Open [the dashboard](http://127.0.0.1:8007). Select **Table**, pick **Blue** and place it in **Left bin · Teal**. The tray travels 54 mm in 400 ms of simulation time during the first transfer. Put **Green** in teal too. Watch the second placement use the other half of the tray. Pick **Red** and try teal again. A full tray should cause a hold with `NO_VISIBLE_SLOT`. Choose **Right bin · Amber** to complete the sort. Each tray moves once. Omitting `--moving-trays` keeps the original fixtures.

To use an API planner, select an unused port and a model available to your project. API missions incur charges. To use desktop orchestration, use the desktop command on a supported system.

```sh
uv run --locked taku serve --reactive --moving-trays --controller openai --model gpt-6.3-astra --port 8002
uv run --locked taku serve --reactive --moving-trays --controller skydive --port 8002
```

The API receives a fresh table image at decision boundaries, the instruction and history. The 25 Hz control loop runs locally. The browser exposes the same manual skills to a desktop operator. The scripted benchmarks below contain no model calls.

## What the robot measures

| Decision | Inputs | Output |
| --- | --- | --- |
| Pick | Two synchronized 128 × 128 RGB images, requested color or patch, seven joint angles and velocities, jaw width | Seven joint targets and one jaw target, or a terminal status |
| Place | External 128 × 128 RGB, requested tray color, the same encoders | One joint and jaw command, or a terminal status |
| Physical grade | Contact pairs, motion, collision geometry, tray and object poses | A result recorded after the action |

The [picker](adaptive.md) and [placement actor](../src/taku_live/transfer.py) have no simulator handle. A fresh control decision is made every 40 ms of simulation time. The 100 Hz reference servo limits joint changes and MuJoCo integrates at 1 kHz. Each new decision can replace the previous target. There is no buffered action sequence. Wall-clock speed depends on rendering and machine load.

### Handling disturbances

A learned classifier reads the estimated tool height, jaw opening, change in tracked position, closing command and retreat state. A large jump or deflection during descent can select a learned upward motion. The arm regains clearance and approaches again with more weight on the wrist view. One retreat per pick prevents repeated escapes over a toppled object. A distinct empty close allows one re-observation. The arm and objects keep their physical state.

An ordinary pick has a 155-frame deadline. After withdrawing it has 185 frames. A lift or return already in progress with a closed command and a plausible 23–54 mm grasp may finish within the existing 220-frame retry cap. An open-handed search gets no such extension. An actuator limit, unknown target, lost track, missing camera, dropped grasp or timeout can still end a skill unsuccessfully.

### Locating an open slot

The [tray detector](../src/taku_live/transfer.py) finds pixels similar to a known rim color and measures the visible bounds and a 6 × 12 coverage grid. A fitted quadratic projection estimates the tray center. Two learned occupancy scores classify the negative and positive halves along the tray's long axis. The actor chooses a free half at admission and aims 34 mm from the center. If both look occupied it declines the release.

The tracked center updates while carrying above 713 mm. Below that height the gripper can hide the rim, so final descent uses the last estimate. A learned six-way selector uses estimated alignment, height, home distance, jaw aperture, opening history, joint speed and the previous selection. Linear feedback heads and a fitted joint decoder turn the decision into one action. The final check requires open fingers and visible occupancy in the chosen half.

The reach check first caps depth at 345 mm. It decodes eleven candidate release points at a height of 692 mm and maps the predicted joints back to tool positions with a separate fitted model. Candidates move inward in 2 mm steps up to 20 mm. The controller takes the nearest candidate with predicted height below 694.5 mm and planar error below 7 mm. With no feasible candidate, it holds. The recorded adjustment excludes the initial depth cap. These are model predictions and cannot guarantee physical clearance.

The first correction pointed straight toward home. That can shift a release toward the occupied half of a tray. An open finger then touched the neighboring object in three trials. The final version scales the lateral component of that direction by 0.25 before normalizing, favoring depth adjustments. Use `--radial` to reproduce the earlier approach or `--no-projection` for the original depth cap alone.

These are structured policies. Color features, tracking gates, slot geometry, reach limits and stop checks are explicit. The visual readouts, motion selectors, feedback heads, retreat classifier and joint mappings are fitted. The pick weights include reward-based refinement. The released placement weights use teacher supervision. A second placement checkpoint trained with physical rewards is evaluated separately below.

## Reproduce training

From the checkout root, use a working OpenGL context. The first stage renders randomized frames in separate processes. We used Windows for rendering and Ubuntu with CUDA for fitting. The same artifact directories can be used on either system. The installation used for inference does not need PyTorch.

```sh
uv run --locked python scripts/collect_trays.py --workers 3 --count 720 --seed 25000
uv run --locked --with torch==2.7.1 python scripts/train_transfer.py --seed 61
uv run --locked python scripts/refine_transfer.py --workers 3 --generations 5 --population 8
uv run --locked taku demo --reactive --moving-trays --checkpoints runs/transfer
```

For the exact CUDA wheel used in the recorded fit, replace the second command with the following.

```sh
uv run --locked --with torch==2.7.1+cu128 --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match python scripts/train_transfer.py --seed 61
```

The 2,160 training and validation renders vary the tray positions, which side each color is on, occupancy, carried object, pose, lighting, surfaces and camera position. Every tenth frame in each shard is reserved for validation. Simulation centers and slot labels are training targets. Of 216 validation frames, 215 yielded detections. On detected frames the median and 95th percentile center errors were 3.16 and 5.90 mm. Both slot labels matched on all 215. These figures describe a frame split within the training profiles.

A kinematic teacher supplied labels for 4,987 reachable poses from 5,000 samples. Inverse kinematics is used for teacher data and reset, outside actor inference. Two synthetic sets of 160,000 examples supervise the selection and withdrawal networks. See [the training log](../benchmarks/reactive/training.json) for classifier and joint prediction checks.

[Cross-entropy policy search](../scripts/refine_transfer.py) evaluates eight candidates on the same three physical scenes per generation. Candidates change the two center offsets, vertical release bias and motion gains. The reward gives five points for physical success, subtracts 0.025 per millimeter of landing error up to 50 mm, and subtracts 0.003 per placement frame. The [search log](../benchmarks/reactive/refinement.json) covers 120 rollouts on training profiles. The following paired validation commands use different seeds on those profiles and isolate the weights before the reach correction.

```sh
uv run --locked python scripts/benchmark_transfer.py --profiles blocks round mixed --count 6 --seed 39000 --cases moving redirect occupied --workers 3 --no-projection --policy runs/transfer/transfer.npz --out runs/validation-prior.json
uv run --locked python scripts/benchmark_transfer.py --profiles blocks round mixed --count 6 --seed 39000 --cases moving redirect occupied --workers 3 --no-projection --policy runs/transfer-refined/transfer.npz --out runs/validation-refined.json
```

Both passed 54/54. Mean landing error fell from 5.24 to 5.05 mm, but mean placement length increased from 91.0 to 96.4 frames and the longest placement rose from 106 to 151 frames against a 165-frame limit. The supervised checkpoint retained a larger timing margin and a higher mean validation reward. It ships with the dashboard.

## Reproduce evaluation

```sh
uv run --locked python scripts/benchmark_pick.py --cases combined --retry --count 64 --seed 61000 --out runs/paired-before.json
uv run --locked python scripts/benchmark_pick.py --cases combined --retry --recovery --count 64 --seed 61000 --out runs/paired-after.json
uv run --locked python scripts/benchmark_pick.py --profiles slender wide faceted --cases combined --retry --recovery --count 64 --seed 93000 --workers 3 --out runs/grasp-confirmation.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 24 --seed 71000 --workers 6 --no-projection --out runs/transfer-heldout.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 12 --seed 71000 --workers 3 --cases moving redirect --freeze-center --no-projection --out runs/transfer-frozen.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 12 --seed 44000 --workers 3 --cases corner --no-projection --out runs/corner-before.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 12 --seed 44000 --workers 3 --cases corner --radial --out runs/corner-after.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 24 --seed 71000 --workers 6 --cases chain --radial --out runs/chain-regression.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 16 --seed 97000 --workers 3 --cases empty occupied moving redirect blocked combined chain corner --radial --out runs/transfer-confirmation.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 6 --seed 97000 --workers 3 --cases empty occupied moving redirect blocked --baseline --out runs/transfer-direct.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 12 --seed 44000 --workers 3 --cases corner --out runs/corner-repeat.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 16 --seed 97000 --workers 3 --cases corner --out runs/corner-clearance.json
uv run --locked python scripts/benchmark_transfer.py --profiles slender wide faceted --count 16 --seed 99000 --workers 6 --cases empty occupied moving redirect blocked combined chain corner --out runs/transfer-release.json
uv run --locked taku evaluate --reactive --moving-trays --seed 101000 --count 5 --out runs/reactive-runtime.json
uv run --locked python scripts/transfer_reel.py
```

To audit the logged outcomes and match the same requested transfers without rerendering the experiment, run these commands. The script checks the recorded fields, which do not contain a full physics trace. On early blocked-tray reports the post-refusal grasp was checked live and only the result was recorded.

```sh
uv run --locked python scripts/summarize_transfers.py benchmarks/reactive/confirmation.json --compare benchmarks/reactive/fixed-place.json
uv run --locked python scripts/summarize_transfers.py benchmarks/reactive/initial.json --compare benchmarks/reactive/frozen.json
uv run --locked python scripts/summarize_transfers.py benchmarks/reactive/corner-after.json --compare benchmarks/reactive/corner-before.json
uv run --locked python scripts/summarize_transfers.py benchmarks/reactive/release.json
```

Each worker owns a compiled model and renderer. Reduce the worker count on smaller machines. A seed is repeated across profiles and case types for paired comparisons. A run of 504 trials covers 24 seeds × three profiles × seven conditions. These trials share layouts. They are not 504 independent samples of arbitrary environments. Small numerical or rendering differences across platforms can change physical contacts.

The [trial harness](../src/taku_live/transfer_trials.py) swaps the physical sides of the trays, changes the mass, inertia, friction, lighting, camera, arm pose and color assignment, and selects different starting locations. The reference swatch is taken before color jitter. Body names in the logs are grading identifiers. A matching body can have a different displayed color. The faceted profile uses pentagonal, hexagonal and octagonal collision meshes. Training uses only boxes and cylinders.

To score a pick, both fingers must hold the requested body and its center must rise at least 60 mm. After release, the [physical grader](../src/taku_live/trays.py) checks full footprint containment, floor height within 2 mm, no finger contacts, linear speed below 25 mm/s and angular speed below 0.5 rad/s. It transforms every mesh vertex and uses oriented extents for primitives. Preloaded and previously placed items must remain inside. A full-tray trial requires refusal with the correct object still held. Each step has a 320 ms settling window. A chain fails on its first unsuccessful transfer. Policy success alone cannot pass the trial.

The film uses two selected development runs at 25 frames per second with a separate camera and lighting pass. The fixtures, joint positions, object poses and timing come from the physical runs. The full test counts come from the raw benchmark files.

## Limits

The experimental workcell has two known, axis-aligned tray colors and at most two separated occupants per tray. Object goals require distinctive colors. The controller assumes a calibrated tabletop, vertical grasps, a bounded reach, small rigid objects and a visible tray during approach. Occupancy is estimated at admission. The suite does not establish reliable operation if someone fills a slot mid-transfer, a tray moves during the final occluded descent, the fixtures rotate, or two identical objects overlap. The trials start with objects on the table. Retrieving objects from bins, deformable manipulation and physical hardware remain outside this evaluation.
