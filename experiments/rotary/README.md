# Markerless rotary skill

[Watch two turns](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/selector.mp4) · [GPU measurements](../../benchmarks/rotary/isaac.json) · [Centered transfer](../../benchmarks/rotary/transfer.json) · [Shifted transfer](../../benchmarks/rotary/shifted.json)

The task is to close two jaws, turn a passive selector to a requested angle, release it and leave it settled. The policy can regrip when disturbed. The dial has viscous drag and receives no motor commands. The only actuated joints are the wrist and two slides.

## Try it locally

From the project root, run the following commands in the regular Taku environment. The released NumPy parameters work without PyTorch, a GPU, a robot asset download or an API key.

```sh
uv sync --locked
uv run --locked taku rotary --serve --kick --shift --locate --port 8017
```

Open [the viewer](http://127.0.0.1:8017) and scrub through the trajectory. At 0.70 simulated seconds, an optional impulse changes the shaft speed by 7.5 rad/s against the requested turn. The policy receives no notification. Compare the same target with and without **Locate center** while **Shift camera 5 mm** stays enabled. **Blank the camera** removes the scene before noise is added. Each run computes all frames before playback. The chart's measured angle is grading telemetry.

For a single trial and the two published local sweeps, run

```sh
uv run --locked taku rotary --design ceramic --start -32 --goal 41 --shift --locate --kick
uv run --locked python experiments/rotary/transfer.py --out runs/local.json
uv run --locked python experiments/rotary/transfer.py --count 12 --seed 15973 --shifted --out runs/shifted.json
```

## What is learned

| Component | Inputs and outputs | How it is obtained |
|---|---|---|
| Optional center locator | 96 × 96 RGB → two pixel offsets | CNN trained on 7,680 renders with camera translations and known projection labels |
| Angle reader | Grayscale samples around the estimated center → signed angle | Circular CNN trained with a soft angular target on 90% of 13,824 images of designs 0–2 |
| Policy | Current goal error, its bounded transform, wrist angle and speed, jaw opening, reference tracking error and the last two action values → wrist increment and grip request | Clipped PPO, 2,048 parallel worlds, 401 updates of 42 steps, 34,492,416 transitions |
| Servo | Bounded wrist target and opposing finger setpoints | Position drives with a 90 mm/s pad setpoint limit |
| Evaluation | Shaft angle, velocity and pad clearance | Independent checks after the rollout |

This is modular learning. During PPO the reader is replaced by noisy simulated shaft measurements, including a per-episode bias. The reward uses simulator state. The visual networks are supervised separately. At visual evaluation, the actor has no dial state, object dimensions, contact report or camera offset input. The camera is sampled again after each action. The network issues one two-dimensional command per tick. It has no programmed grasp, turn or release sequence. With 240 Hz physics and eight substeps per decision, the control rate is 30 Hz in simulation. Wall-clock speed depends on the renderer.

The grip is already aligned to the shaft. The two opposed pads contact a spherical approximation to a crowned barrel at its equator. Flutes, tick marks, housing and handle are rendered geometry. The handle conveys direction through its silhouette and shading. The reader uses no color thresholds and still needs a visible asymmetric selector. The locator corrects camera drift. It cannot move the wrist sideways. Full-arm approach, arbitrary object discovery, unrestricted rotation, real hardware control and language planning are outside this isolated experiment. The existing instrument and workshop dashboards keep their original controllers.

## Results and limitations

For the Isaac runs a substantial turn requires more than 0.18 radians of travel (10.31°). Each case starts from a new random angle and goal with changes up to 1.55 radians. A successful turn ends within 5° with absolute speed under 0.1 rad/s and more than 2 mm clearance per side. The final action is held for 200 ms after 42 decisions, with no forced opening. The JSON's `turn_released_pass` uses this complete criterion. Its median and 95th percentile angle errors cover all episodes, including small changes. The centered and shifted local sweeps use integer turns from 12° to 88°.

| Camera and condition | Successful substantial turns | Case names |
|---|---:|---|
| Warp, centered, familiar design | 449 / 449 | testC0 |
| Warp, two unseen visual variants with pixel noise | 881 / 893 | testC1, testC2 |
| Same starts and goals with the shaft impulse | 872 / 893 | kick, big |
| Small variant with scene removed, noise retained | 11 / 451 | testC3 |
| Small variant with a 5 mm camera shift, fixed crop | 39 / 451 | offset1 |
| Same shift with learned center | 451 / 451 | fix1 |
| Two additional offsets with fresh seeds | 891 / 895 | fix4, fix5 |
| Monochrome tapered paddle with new housing and offset | 449 / 449 | cast |
| Same paddle after a shaft impulse | 447 / 449 | castKick |
| Same paddle with scene removed | 5 / 449 | castBlind |
| Mitsuba, two lighting and material setups | 41 / 41 | stu1 through stu6 |
| Local MuJoCo 4, three centered designs | 144 / 144 | transfer.json |
| Local MuJoCo 4, shifted camera and learned center | 72 / 72 | shifted.json |

The physics curriculum varies radius from 17 to 26 mm, friction from 0.45 to 1.45 and extra angular damping from 0 to 0.0024 N m s/rad. The noisy Warp tests add independent Gaussian RGB noise with a standard deviation of 8 levels out of 255, or 10 for the cast paddle. The image batches for the reader and locator randomize wrist and dial angles independently. The reader also sees scale, subpixel translation and noise augmentation. The training diagnostic curve uses privileged estimates and repeated validation targets. Only the visual evaluations measure closed-loop camera performance.

The variants share a contact model. The first two visual variants were used for development feedback on controller failures. The tapered design was authored after freezing the original actor, reader and locator. Tests sharing seeds are paired comparisons. In particular the first two path-traced batches reuse eight goals. Do not sum these rows into an estimate of universal success. The larger selector sometimes reaches its goal while still pinched. Centering errors, heavy occlusion and unfamiliar handle geometry can defeat the reader.

The GPU and desktop use the same frozen actor and reader. For camera shifts, the standard Isaac locator is [here](locator.npz). The desktop uses a [second locator](../../src/taku_live/checkpoints/rotary/locator.npz) trained with wider scales and contrast reversal, with a fixed 0.94 sampling radius multiplier to avoid the rim on the small ceramic design. These choices came from debugging preliminary desktop trials. Cases ending in B test that second locator in Isaac at the original sampling radius. The wider augmentation helped local transfer and lowered the large shifted Isaac score from 440/444 to 422/444. Both sets of results are included.

## Reproduce on NVIDIA Linux

Run these commands from the repository root. Use an isolated environment for [Isaac Lab 3](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html). The reference machine had an L40S and Python 3.12. The training stack uses Newton 1.6.1 with MuJoCo Warp 3.12.0. The main project stays locked to native MuJoCo 4.0.1. The local test is therefore a cross-engine transfer check.

```bash
uv venv --python 3.12 .venv-lab
source .venv-lab/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install 'isaaclab[rsl-rl,ovrtx,video]==3.0.0' --index https://pypi.nvidia.com --index-strategy unsafe-best-match
uv pip install mitsuba==3.9.1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python experiments/rotary/bench.py --count 512 --out runs/contact
python experiments/rotary/suite.py offset1 fix1 cast castKick castBlind
```

The contact test compares a free wrist turn with a gripping turn, checks pad compression and probes randomized radii. The default suite reads run conditions from the published JSON and writes new measurements under `runs/check`. Omit the case names to run every case. A full run includes slower path tracing. For a new training run, execute

```bash
bash experiments/rotary/train.sh runs/new
python experiments/rotary/suite.py testC1 testC2 fix4 fix5 castKick \
  --weights runs/new/weights.npz --locator runs/new/locator.npz \
  --wide runs/new/locator-wide.npz --out runs/new/eval
```

GPU reductions and renderer differences can affect results. The trainer edits per-world contact arrays through the pinned Newton backend. Keep the contact smoke test in place when upgrading. The desktop uses only numeric NPZ data. Intermediate files produced by the training scripts are Torch tensors. Use trusted training outputs.

## Path-traced camera and film

```bash
python experiments/rotary/suite.py stu1 stu2
python experiments/rotary/film.py runs/check/stu1 runs/check/stu2 --out runs/selector.mp4
```

The final film command needs FFmpeg with x264 and DejaVu fonts. The independently authored Mitsuba scene uses aluminum, molded resin, rubber, area lights, ribbing and a rounded handle. The physics rig supplies rigid transforms to the renderer. The overhead camera's path-traced RGB feeds the reader during the actual rollout. The large oblique view is a higher-sample spectator replay of the saved poses. The inset is rendered again with the policy camera's seed and sampling settings. The film selects the longest requested turn in each direction from the two batches and plays it at 0.4×. The reported final angle includes the hold after the last displayed decision. The optional native RTX camera failed in the reference container's shader compiler. All reported results use Warp, Mitsuba or desktop MuJoCo rendering.
