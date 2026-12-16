# Training the two skills

For `--reactive`, start with [transfer training and checkpoint selection](reactive.md#reproduce-training). It covers movable fixtures, slot occupancy, grasp recovery, physical reward search and a separate evaluation on unseen geometry.

For the base picker, follow [dual-camera training and parallel evaluation](adaptive.md). It includes procedural workcells, privileged simulation supervision, synthetic teacher actions and contact-based policy search.

For the `--direct` actor, see [demonstration fitting and on-policy reinforcement learning](direct.md#training). That recipe trains the camera encoder and direct motor outputs together. The `taku train` command below trains the earlier controllers.

To train the convolutional encoder jointly with a horizontal motion head for `--servo`, see [the servo training guide](servo.md#retrain-the-encoder).

For the **RGB + proprioception** networks, see [visual training and evaluation](vision.md). The commands and 14-parameter checkpoints below describe the original simulator-assisted baseline.

This is a small example of **direct policy search** in simulation. A finite-state controller provides the sequence of motion phases. A learned feedback function changes how the robot moves through them. Each skill gets its own parameters, optimized from episodic reward with the cross-entropy method (CEM). No expert actions, image labels, hardware data or pretrained robot weights are needed.

## Reproduce the bundled policies

After [setup](../README.md#run-it), run from the checkout root.

```sh
uv run taku train --out runs/my-policies --seed 73 --workers 5
uv run taku demo --checkpoints runs/my-policies --seed 42
uv run taku evaluate --checkpoints runs/my-policies --seed 20000 --count 10 --out runs/my-results.json
uv run taku serve --checkpoints runs/my-policies
```

Use `--workers 1` on a memory-limited system. Workers each load one model and reuse it across trials. There is no GPU requirement. Start small with `--generations 1 --population 4 --trials 1` to exercise the pipeline. A short smoke run is unsuitable for comparisons.

Training runs pick first. Place training starts every trial with an actual grasp using the saved pick policy. A failed setup receives a penalty. To retrain only place, run `uv run taku train --skill place --out runs/my-policies` with a compatible pick checkpoint in that directory. Each invocation replaces the corresponding output JSON.

## Observation and action contract

The schema is `taku-feedback-v1`. The inference rate is 25 Hz. The fixed workcell and world-frame vertical wrist are part of the contract. The selected target's measured position anchors a pick. A place receives an empty slot selected within the requested bin. The four inputs to the learned linear feedback are

1. Horizontal tip-to-goal distance divided by 0.20 m.
2. Signed goal height minus tip height divided by 0.09 m.
3. Tip height above the table divided by 0.09 m.
4. Fraction of fingers touching the selected object.

A 2 × 4 matrix followed by tanh produces speed and grip adjustments. The speed multiplier is 1 + 0.5 times the speed output. The solver advances a world-space Cartesian reference toward the phase goal, with a clipped proportional velocity. The grip output adjusts closure by up to 6 mm or release by up to 4 mm. The controller enforces independent motion bounds. The policy cannot select a new object or modify the simulated state.

Each checkpoint stores 14 numbers in the following order.

| Index | Meaning | Search interval |
| --- | --- | --- |
| 0 | Cartesian gain | 3–12 per second |
| 1 | Nominal reference speed | 0.09–0.33 m/s |
| 2 | Tip depth reference above the support datum | 3–33 mm, with 8 mm extra on placement |
| 3 | Phase transition radius | 2–13 mm, subordinate to lateral alignment |
| 4 | Dwell at closure or release | 0.14–0.48 s |
| 5 | Jaw setpoint parameter | −5 to 17 mm |
| 6–13 | Two rows of feedback weights | −2 to 2 |

The [checkpoint loader](../src/taku_live/policy.py) checks schema, skill, rate, vector shape and numeric bounds. The [classical baseline](../src/taku_live/policy.py) fixes the first six parameters and zeros the feedback weights. Both versions use measured contacts, state-dependent phase transitions and the same controller.

## Training loop and reward

Every generation samples 14 normalized candidates, including the current mean, and uses four common seeded scenes. The initialization is zero mean with a diagonal standard deviation of 0.72 in normalized coordinates. The top three candidates update the mean and scale. A floor of 0.065 preserves exploration. Six generations give 336 candidate trials per skill. The final mean becomes the checkpoint. The saved history includes all training seeds and aggregate returns per generation.

The evaluator waits another 0.4 simulated seconds after each skill. Its scalar return is

```text
5 × verified_success + progress − 35 × min(horizontal_error_m, 0.05) − 0.012 × policy_ticks
```

Pick progress rewards achieved height and bilateral contact. Place progress rewards proximity to the selected slot and release. Success requires both a successful skill result and a separate delayed physical check. The downstream task never provides a reward for its desired color assignment. This makes each skill reusable under a different instruction.

## Interpretation

The policies optimize behavior in a small, constrained family. They depend on engineered geometry, known targets, a vertical approach, phase order and privileged contact measurements. The experiments do not establish general grasping, camera-only perception, natural-language reasoning or transfer to hardware. Training samples from seeds 0–9999. Alignment development used 10000–10009. The published comparison uses 20000–20009. Floating-point contact dynamics can differ across machines.

To add a richer policy, keep the same request boundary and add a versioned decoder with its own training and inference tests. A useful follow-up is to vary block mass, width and friction, measure slip and learn a force-sensitive correction. Record separate held-out object families before making generalization claims.
