# Sorting and recovery results

These are local MuJoCo 4.0.1 rollouts. A scripted caller invokes the same runtime used by the browser. The evaluator reads the final physical state. These results measure skills and exclude model decisions, latency and billing.

## Adaptive picking

[Training and reproduction guide](../docs/adaptive.md) · [Four selected rollouts](../docs/media/adaptive-pick.mp4) · [Physical grader](../src/taku_live/pick_trials.py)

Every pass requires a successful skill report and the requested body held between both fingers at least 60 mm above its starting center after 300 ms of settling. Sixteen paired cases use eight seeds, 51000–51007, across two held-out geometry profiles. The same layouts recur across conditions. Physics, colors and starting arm pose vary. The harness permutes colors across body names, so the target field identifies the physical body for grading. The original actor receives the corresponding color label. The adaptive actor receives a reference swatch.

| Controller | Unperturbed lifts | Push during descent | Mean error at closing after push |
| --- | ---: | ---: | ---: |
| [Original direct controller](pick-baseline.json) | 12/16 | 10/16 | 13.71 mm |
| [Adaptive before policy search](pick-imitation.json) | 16/16 | 16/16 | 4.91 mm |
| [Adaptive after policy search](pick-heldout.json) | 16/16 | 16/16 | 4.52 mm |
| [Adaptive with wrist image blacked out](pick-heldout.json) | — | 16/16 | 7.50 mm |

The late test applies a 0.65 m/s lateral velocity toward the table center when the tool first descends below 0.716 m. Error is planar distance from the tool center to the target at the first close command. The earlier controller also has a narrower grip-width acceptance range, so the comparison measures each complete system. With the wrist image removed, alignment worsened while the pass count stayed the same. Reward-based refinement improved mean alignment on these cases, with no observed change to lift success.

The adaptive actor also passed 16/16 each for a push at frame seven, a memory reset during descent and a new color palette. The [96 trials](pick-heldout.json) share 16 layout/profile pairs. They used one attempt per case.

### Combined stress and recovery

| Trial group | Ordinary picks | Combined stress |
| --- | ---: | ---: |
| [One attempt, seeds 61000–61031](pick-stress.json) | 64/64 | 63/64 |
| [One retry allowed, seeds 61000–61063](pick-retry.json) | — | 125/128 |

Combined stress uses the unfamiliar palette, an extra 8 mm shift on each external camera axis, and a stronger 0.78 m/s push at a lower tool height of 0.699 m. On the original 64 cases, one empty close on the slender profile at seed 61010 prompted a bounded retry rule. It recovered that case. On 64 additional cases it recovered another miss at 61055, with **61/64** successes on this fresh half. The extended evaluation includes the original cases. Do not sum the two rows.

The three failures were all on the wide profile. Seeds 61032 and 61040 hit the visual workspace guard. At 61052, the fingers held the requested object and lifted it 89 mm, but the local width check rejected the grasp. It remains a failed trial. The retry rule is intentionally limited to clearly empty grasps.

The [standard dashboard sort](pick-sorting.json) reached 6/6 complete sorts with a mean simulated duration of 20.29 s and 3/3 early disturbance tasks on seeds 23000–23002. This combines adaptive picking with the original direct placement policy. The placement geometry stays fixed.

## Direct joint control

The [direct actor](../docs/direct.md) completed [20/20 reference sorts and 10/10 early disturbance trials](direct-reference.json) on 20000–20009. Each sort took 24.54 simulated seconds. The first grasp succeeded after each early push. Reproduce with `uv run taku evaluate --direct --seed 20000 --count 10 --out runs/direct-reference.json`.

We also compared three controllers on a separate set of layouts, seeds 23000–23002. Each layout was tested twice with opposite tray assignments. The final column measures an additional pick and placement after a +X disturbance 80 ms into the reach.

| Controller | Six-skill sorts | Mean simulated time | Early disturbance |
| --- | ---: | ---: | ---: |
| [Continuous visual servo with inverse kinematics](direct-servo-comparison.json) | 6/6 | 22.83 s | 3/3 |
| [Direct actor after copying demonstrations](direct-prior-comparison.json) | 6/6 | 24.54 s | 3/3 |
| [Direct actor after eight actor-critic updates](direct-final-comparison.json) | 6/6 | 24.54 s | 3/3 |

The [training log](direct-training.json) shows gradients reaching the visual encoder and motor heads. The matched tests show no measurable gain in success or duration from fine-tuning. The earlier servo controller was faster. The sample covers a narrow set of starting conditions, and the direct policy follows the demonstration timing closely.

**Does the new controller use fresh images?** On [ten paired trials](direct-disturbance.json), a +Y velocity of 0.65 m/s at 0.4 s moved blue about 21 mm. With live images the direct actor lifted the block **10/10** times. Repeating the last pre-push frame gave **7/10** while encoder feedback continued. This isolates the contribution of visual updates on early reaches. The test does not measure responses to late disturbances after the fingers obscure the block. Run `uv run python scripts/benchmark_direct.py` to repeat it.

Watch the same seed 42 sort from the [overview camera](../docs/media/direct-seed42.mp4) and [policy viewpoint](../docs/media/direct-camera-seed42.mp4). Both videos replay the same recorded simulation states at 25 Hz. The low-resolution video re-renders those states and does not store the original input tensors.

## Continuous visual feedback

The learned servo completed [20/20 sorts and 10/10 early disturbance trials](servo-reference.json) on 20000–20009. Mean sort time was 23.13 simulated seconds. An initial run had one failed release after the approaching gripper biased the tray estimate. We stopped updating the tray center within 65 mm of the destination and reran that set. A [fresh check on 22000–22002](servo-fresh.json) passed all six sorts and three early disturbances.

The separate reaction experiment moves the block **after** the reach begins. Every seed has a matched undisturbed run for each controller. All undisturbed runs succeeded. A pass requires a reported successful grasp and a verified physical lift.

| Perturbation | Single-frame passes | Continuous passes | Continuous target update | Continuous command change |
| --- | ---: | ---: | ---: | ---: |
| [Forward, +X](reaction-x.json) | 10/10 | 10/10 | 30 ms | 30–70 ms |
| [Sideways, +Y](reaction-y.json) | 3/10 | 10/10 | 30 ms | 30–70 ms |

The single-frame controller lifted the block in seven lateral cases. Four of those failed its gripper-width check. Its original target never changed. The continuous controller changed the commanded reference by at least 1 mm after 30 ms in 14 of 20 cases, and after 70 ms in the other six. These times refer to simulation ticks. Camera angle, approach motion and frame rate all differ between the two controllers.

On Ubuntu under WSL, median camera-to-physics computation was 25.0 ms in the forward run and 25.7 ms in the lateral run. The corresponding 95th percentiles were 44.8 and 35.3 ms. In total, 56 of 1,227 measured updates exceeded 40 ms. Other local tests were running during part of the forward run. These timings are illustrative and exclude the first frame. See [measurement details and reproduction commands](../docs/servo.md#measure-a-reaction).

## Single-frame RGB and joint encoders

| Backend | Six-action sorts | Mean simulated duration | Early disturbances |
| --- | ---: | ---: | ---: |
| [Trained neural corrections](rgb-mlp.json) | 20/20 | 24.65 s | 10/10 |
| [Zero neural corrections](rgb-prior.json) | 20/20 | 26.75 s | 10/10 |

Both use the same camera, viewing pose, color segmentation, hand-designed motion phases and inverse kinematics. Training lowered the mean by 2.10 seconds (7.8%). The success count did not change. The impulse happens before the camera exposure, so this measures reacquisition from a displaced start. It does not measure tracking after exposure. See [reproduction commands](../docs/vision.md).

## Simulator-assisted baseline

| Backend | Six-action sorts | Median simulated duration | Disturbance recovery |
| --- | ---: | ---: | ---: |
| [Trained pick and place](learned.json) | 20/20 | 14.52 s | 10/10 |
| [Classical controller](classical.json) | 20/20 | 18.84 s | 10/10 |

The trained settings reduced median simulated motion time by about 23% in this benchmark. Both controllers reached the same success count. The timing excludes any user or agent deliberation, rendering and server startup.

## Protocol

Use ten seeds, 20000 through 20009 inclusive. Each seed shuffles the three starting rows and adds up to 6 mm of planar jitter. Run both task assignments from the same reset. The default is blue and green to teal, red to amber. The second reverses the destinations. A successful sort requires six successful skill results, and all three settled blocks must occupy their assigned bins.

For recovery, start a separate blue pick for each seed. At 80 ms of skill time apply an external +X velocity of 0.65 m/s. Require a `TARGET_MOVED` failure, wait 0.6 s, issue a fresh pick and place in amber, then verify the result. This measures event-driven recovery by the scripted caller. No object is attached or moved directly into a bin.

The JSON reports include every attempt. Within each sorting trial the call tuples contain skill, target, status and failure reason. Durations use the physics clock. Trials share one robot posture, object shape, mass, coefficient of friction and table layout. The two assignments reuse the same ten initial layouts. The sample is too narrow for a claim about arbitrary scenes or reliability in a live desktop session.

## Reproduction

```sh
uv run taku evaluate --seed 20000 --count 10 --out runs/learned.json
uv run taku evaluate --classical --seed 20000 --count 10 --out runs/classical.json
```

Earlier development runs on seeds 10000–10009 exposed edge strikes. The first trained controller completed 16/20 sorts. Tightening only the alignment check reduced the count to 14/20. Measured lateral drift during descent reached about 13 mm. A 115 mm/s descent cap and retraining restored 20/20 on those development cases before testing the separate seeds reported above. No test outcome is used in the CEM reward.

## Replay

The [included overview](../docs/media/sort-seed42.mp4) is an uncut state replay of the scripted seed 42 demo with the learned policies, 377 frames at 25 Hz. Recreate it with `uv run taku demo --seed 42 --video`. The dashboard screenshot shows a separate browser session.
