# Three-station manipulation

[Watch a seven-move run](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/hanoi.mp4) · [Per-mission results](../benchmarks/hanoi/release.json) · [Policy weights](../src/taku_live/checkpoints/hanoi/skills.npz)

The robot must clear two pieces before it can touch the largest one. It can move only the top piece from a station. A larger piece can never go on a smaller one. All three bars have free joints in MuJoCo 4.0.1. Friction and contact carry the load through every grasp. The only reset is at the start of a mission.

## Try it in Ubuntu

Complete the [asset setup](../README.md#run-it) once. From the repository root, run

```sh
uv run --locked taku hanoi --serve --port 8009
```

Open [the dashboard](http://127.0.0.1:8009). Pick **Tour** or **Reorder** and click **Start new scene**. **Stop** ends the current episode. Starting another episode reconstructs the chosen layout. Change the seed to redraw the scene. The observer view labels stations from left to right as C, B and A. In the overhead policy image they run from top to bottom as A, B and C. The inset holds the last sampled frame during motions guided by the encoders. The spectator camera can skip frames if rendering falls behind.

A single letter means a complete tower. Three letters specify the respective locations of red, green and blue. For example, `CBA` puts red on C, green on B and blue on A. Enter up to four space-separated goals. Presets set the starting tower to A.

| Start | Checkpoints | What to watch | Skill calls |
| --- | --- | --- | ---: |
| A | C | Clear both upper pieces, move blue and rebuild | 14 |
| A | C A | Regrasp the pieces where the robot actually left them | 28 |
| A | CBA ACB C | Split, permute and restack | 28 |
| A | C B A | Tour all three stations without a reset | 42 |
| A | C B A C | Repeat the first leg after the full tour | 56 |

A terminal run prints the audit as JSON. Video export samples recorded poses every 80 ms at 25 fps, changes only the observer lighting and materials, and holds the last pose for one second. See the [film trajectory log](../benchmarks/hanoi/film.json) and a separate [56-skill endurance run](../benchmarks/hanoi/endurance.json) on the heavy profile.

```sh
uv run --locked taku hanoi --profile heavy --seed 103 --start A --route "CBA ACB C"
uv run --locked taku hanoi --profile heavy --seed 103 --start A --route "C B A C"
uv run --locked taku hanoi --profile novel --seed 42 --start A --route C --video runs/hanoi.mp4
```

## Optional language planning

```sh
uv run --locked taku hanoi --serve --port 8011 --controller openai --model gpt-6.3-astra
```

Use a model available to your API account. Set `OPENAI_API_KEY` or enter it at the terminal prompt. Open [the prompt-enabled dashboard](http://127.0.0.1:8011). A nonempty prompt overrides the route and sends one paid request containing the instruction and initial overhead RGB image. A blank prompt uses the local route without an API call. The dashboard stays on loopback and the browser never receives the key.

Try these with a tower starting on A.

- “Move the whole tower to C, then return it to the starting station.”
- “Spread the bars out with red on C, green on B and blue on A. Next put red on A, green on C and blue on B. Finally rebuild everything on C.”
- “Visit C, then B, then A, rebuilding the tower completely at every stop.”

The model returns an ordered list of board codes or declines. The local controller validates the codes, finds legal moves and controls the robot. A valid code can still misinterpret a prompt. Check the displayed goals. The provider interface is tested with a simulated response. All benchmark goals were supplied locally.

## How a transfer works

1. **Observe.** A 160 × 160 overhead image gives color masks for the three bars and violet strips. Exposed ends keep buried pieces visible. A strip needs at least eight colored pixels in a column to reject wrist-edge artifacts. A learned regression estimates horizontal coordinates from pixels and estimated layer. If the board is ambiguous or disagrees with the expected state, the run stops.
2. **Plan.** Breadth-first search covers the 27 possible configurations. Only the first action is dispatched. The planner observes again after every placement, including the final one. It computes the source and destination heights by counting pieces on the observed stations.
3. **Lift.** A height-conditioned policy approaches the exposed bar, descends, closes and lifts clear of the pile. The camera updates the target every third control tick during approach. A bounded update rejects partial detections. Encoder and gripper feedback continue through contact.
4. **Stack.** A separate policy transports the grasped piece, descends relative to the destination layer, opens, withdraws and parks the wrist between stations. Each controller emits one seven-joint target and a jaw target every 40 ms. A rate-limited servo runs at 100 Hz over 1 ms physics steps.
5. **Audit.** MuJoCo must show contact with both fingers and a lifted center at least 754 mm above the world origin. Every resting piece must touch its expected support, clear the fingers, lie within 14 mm of the station center and within 2 mm of its expected height, remain upright and settle below the velocity thresholds. A failed audit ends the episode. The simulator supplies training labels and this pass/fail gate. Its object coordinates and contacts never enter the motion policies or the language request.

This is a hybrid controller. Color features, task search, phase changes, stop thresholds and command bounds are explicit. Pixel calibration, joint encoding and decoding, and separate feedback heads for lifting and stacking are fitted. No inverse kinematics runs inside the learned skills. Each action uses the latest encoders, with RGB updates during approach.

## Reproduce the experiment

Use an OpenGL-capable Ubuntu session with the locked environment and assets. Reduce worker counts on memory-constrained machines. Training uses CPU regression and parallel MuJoCo rollouts.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
uv run --locked python scripts/collect_hanoi.py --count 640 --seed 120000
uv run --locked python scripts/train_hanoi.py --seed 180
uv run --locked python scripts/refine_hanoi.py --seed 140000 --workers 6
uv run --locked python scripts/benchmark_hanoi.py --policy runs/hanoi-refined/skills.npz --profiles standard slim broad --cases roundtrip scramble --count 8 --seed 132000 --workers 6
uv run --locked python scripts/benchmark_hanoi.py --count 18 --seed 170000 --workers 6 --out runs/hanoi-release.json
```

The final command evaluates the shipped weights. Add `--policy runs/hanoi-refined/skills.npz` to evaluate a newly trained checkpoint. Rendering and numerical differences across hosts can affect contact outcomes. The scripts write to `runs/` and leave the shipped weights intact.

- **Vision and imitation** used [1,920 rendered scenes](../benchmarks/hanoi/training.json) from standard, slim and broad profiles, reserving every tenth sample for validation. The joint decoder used 7,121 successful offline solver examples. The action heads used 30,000 randomized goal and reference pairs per phase per skill, with synthetic demonstrations and action noise.
- **Policy search** used [eight generations](../benchmarks/hanoi/refinement.json) with 12 candidates and 12 paired scenes per generation. Each candidate saw the same scenarios as its peers, giving 1,152 one-transfer rollouts across 96 randomized scenarios. Cross-entropy search adjusts nine parameters covering planar corrections, descent, motion gain and grip effort. Rewards favor verified grasps and stable placements with low landing error and fewer ticks.
- **Selection** used [48 paired development missions](../benchmarks/hanoi/validation.json) and 479 landings per version. All three versions completed the missions. Filtering stray marker pixels reduced the 95th-percentile landing error from 4.61 to 4.14 mm. Search reduced it further to about 4.01 mm. Median error changed from 2.12 to 2.15 mm in the last step. The release favors the lower tail error.

## Scope and evaluation

Training varies station locations, bar centers, initial yaw, mass and inertia, friction, tint, worktop color, lighting, camera translation and arm posture. The training profiles use bar lengths from 46 to 112 mm and widths from 30 to 44 mm. Each bar is 30 mm tall. Mass and inertia scale by 0.77–1.23 and sliding friction ranges from 0.76 to 1.35. Position jitter is up to 2.5 mm per bar, camera translation up to 2 mm per axis and yaw up to about 2.4 degrees. The two test profiles use unseen dimension combinations. The heavy profile adds a 1.22 multiplier to the randomized masses and inertias.

| Held-out case | Completed | Verified skill calls |
| --- | ---: | ---: |
| One-way rebuild | 36/36 | 504 |
| Round trip | 36/36 | 1,008 |
| Scrambled start, 5–7 moves | 36/36 | 454 |
| Three-leg tour | 36/36 | 1,512 |
| Split, reorder and rebuild | 36/36 | 1,008 |
| **Total** | **180/180** | **4,486** |

The [release log](../benchmarks/hanoi/release.json) records seeds 170000–170179, each transfer, skill outcome and the checkpoint hash. All 2,243 landed pieces were physically verified. Median horizontal landing error was 2.11 mm, 95th percentile 4.21 mm and maximum 5.93 mm. Calls in a mission are correlated. Treat the episode as the unit of success.

These results apply to the simulated, calibrated workcell. The fixed colors, known heights, visible markers, narrow range of orientations and static stations are assumptions. Large occlusions, hidden pieces, arbitrary objects, camera relocation, external pushes and real robot operation remain unvalidated. The controller stops on an inconsistent board or failed handoff. It has no general recovery policy for a collapsed tower.
