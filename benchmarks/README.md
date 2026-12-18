# Manipulation results

For Isaac Sim, see the [paired-filter session and motion audits](bass-swap/), [RGB control trials](sensory/summary.json) and [earlier two-deck experiments](../docs/duet.md).

## MuJoCo workcell

These are local MuJoCo 4.0.1 rollouts. The standard sorting runs use the browser runtime. Randomized trials invoke the same policy classes and actuator adapter in a separate fixture harness. An independent grader reads physical state. These results measure skills and exclude language-model decisions, API latency and billing.

## Instrument bench

The final checkpoint completed **159 of 160 missions** across two transfer fixtures. Each requested setpoint is checked after release and again at the end if still applicable. The test includes corrective movements. The plug is a rigid connector with a flexible trailing cable. The fixtures have colored references and known geometry.

| Local sequence | Completed | Completed without retries | Dial error p95 | Fader error p95 |
| --- | ---: | ---: | ---: | ---: |
| [Three controls](instrument/nominal.json) | 64/64 | 40/64 | 1.08 | 1.27 |
| [Three controls with disturbances](instrument/stress.json) | 64/64 | 0/64 | 0.98 | 1.32 |
| [Six steps with disturbances](instrument/cycle.json) | 31/32 | 0/32 | 1.22 | 1.20 |

Errors are absolute differences on a 0–100 scale after corrections, over reached steps. Disturbances deliberately move the controls during release and shift the socket 7 mm during approach. The controller must observe again to correct the result. Across the three sets, **164 of 191 insertions** passed their first physical check and **190 of 191** passed by the end. Median successful depth was 27.92 mm. There were 31 successful extractions. The controller adjusted the approach from the moving socket's image in 126 of 127 disturbed insertions on the first attempt.

Carbon seed 590021 stopped at the first operation. The blade jammed about 13 mm into the socket. On the last attempt the skew grew to nearly 15 degrees and insertion depth fell to 2.23 mm. This is an unresolved failure. Later operations were never attempted. The 160 missions use new seeds from the same simulator, so the results do not establish open-world or real-robot reliability.

[Protocol and limitations](../docs/instrument.md) · [Vision and motor fitting](instrument/training.json) · [Reward optimization](instrument/refinement.json) · [Earlier failures](instrument/development.json) · [Four diagnostic reruns](instrument/recovery.json) · [Film telemetry](instrument/film.json)

## Switch assembly workshop

The [release run](workshop/release.json) passed 120/120 missions and 1,200 physical skill checks across five tasks and two held-out part profiles. The longest mission removed three misplaced switches, parked them, reseated them in a different order and pressed the test button. Across 240 socket insertions the median landing error was 1.50 mm and 95% landed within 3.46 mm. These were locally scheduled missions. See the [protocol](../docs/workshop.md), [vision training](workshop/training.json), [reward search](workshop/refinement.json) and [development failures](workshop/validation.json).

## Three-station assembly

The [Hanoi evaluation](hanoi/release.json) contains 180 fresh missions with 2,243 transfers, each requiring a physically verified lift and placement. The local controller completed all 180 missions, including 36 uninterrupted tours of 42 skills. The 95th-percentile distance from the station center after landing was 4.21 mm. Each episode uses one of two held-out sets of bar dimensions, with randomized mass, friction, layout and appearance. See the [protocol and limits](../docs/hanoi.md), [training](hanoi/training.json), [reward search](hanoi/refinement.json) and [paired validation](hanoi/validation.json).

## Reactive transfers

[Training and reproduction](../docs/reactive.md) · [Grading code](../src/taku_live/transfer_trials.py) · [Film](../docs/media/reactive-transfer.mp4) · [Film trials](reactive/film.json)

Each successful transfer requires the requested object held between both fingers, a lift of at least 60 mm and a confirmed release. After settling, the full object must lie inside the tray, on its floor and out of contact with the fingers. Previously placed objects must remain inside. A blocked trial instead requires a refusal with the object still held. A chain requires three complete transfers without a reset.

### Release evaluation

The [released controller](reactive/release.json) passed **384/384** tasks after the final clearance change. Seeds 99000–99015 were held back from tuning. Each case uses all sixteen seeds on slender, wide and faceted geometry. These conditions share layouts and are correlated. This is a controlled simulation result for a calibrated workcell.

| Condition | Complete passes |
| --- | ---: |
| Empty tray, randomized position and side | 48/48 |
| One occupied half | 48/48 |
| 54 mm slide in depth | 48/48 |
| 52 mm lateral slide | 48/48 |
| Full tray, decline and retain the grasp | 48/48 |
| New colors, camera shift, late push and a sliding tray | 48/48 |
| Three objects, six consecutive skill calls | 48/48 |
| Occupied inner half, outer slot at a reach extreme | 48/48 |

There were 480 physical lifts, 432 confirmed placements and 48 correct refusals. All 432 placement reports agreed with physical containment and retention. The policy withdrew 48 times and adjusted 51 release points. The median landing error relative to the requested slot center was 7.69 mm, the 95th percentile was 23.60 mm and the largest was 29.51 mm. Median placement time was 92 frames, or 3.68 seconds of simulation time. The three-object caller was scripted. The experiment does not measure language-model planning.

### Grasp recovery

| Evaluation | Passes | What changed |
| --- | ---: | --- |
| [Matched baseline](reactive/withdraw-before.json) | 126/128 | Adaptive picker with one empty-grasp retry |
| [Matched recovery](reactive/withdraw-after.json) | 128/128 | One withdrawal, then more weight on the wrist view |
| [First unseen push set](reactive/grasp-initial.json) | 287/288 | Adds the faceted profile |
| [Interrupted lift replay](reactive/lift-regression.json) | 1/1 | Let a lift already in progress finish within the retry cap |
| [Fresh confirmation](reactive/grasp-confirmation.json) | 192/192 | Seeds 93000–93063, three profiles |

The push combines an unseen palette, an extra ±8 mm camera translation on each axis and a 0.78 m/s lateral velocity when the tool first passes below 699 mm. The matched baseline restores mass, inertia and friction before each settle. The older adaptive report below used a different reset path. The new matched comparison isolates recovery on the corrected resets.

The matched recovery cost 14 additional control frames at the median, from 78 to 92 frames, or 0.56 seconds of simulation time. Seed 82034 on the wide profile reached the old 185-frame limit holding the right object only 35.22 mm above its start. The replay finished at frame 208 with a 76.72 mm lift. The actor uses jaw width, closing history and lift or return mode to grant the extra time. A search without a plausible grasp still expires. The fresh confirmation uses new seeds. Its median, 95th percentile and longest pick were 93, 113 and 142 frames.

### What continuous tray tracking changed

The [first transfer suite](reactive/initial.json) passed **502/504** before the final reach correction. Three geometry profiles share seeds 71000–71023 across seven cases. With live updates, the controller passed 72/72 in each of empty, occupied, sliding in depth, sliding sideways, full and combined cases. It passed 70/72 chains.

The [frozen-center comparison](reactive/frozen.json) changes just the tray position estimate. It keeps the initial center while continuing to observe occupancy and visibility. The paired subset uses seeds 71000–71011 and the same three profiles, before the reach correction.

| Tray movement | Frozen center, physically inside | Frozen center, complete pass | Live center, complete pass |
| --- | ---: | ---: | ---: |
| 54 mm in depth | 35/36 | 35/36 | 36/36 |
| 52 mm sideways | 22/36 | 4/36 | 36/36 |

The distinction matters. When the tray moved sideways, 18 frozen-center transfers landed inside but failed visual confirmation of the selected half. A deep tray also gives considerable margin along the depth axis. This comparison supports continuous updates most clearly for lateral motion.

### What failed at the edge

Both unsuccessful chains ended on the third placement at seed 71022. The estimated tray center was within 2.73 mm, but the decoded motion stalled above the release height. The actor held the object and timed out. A new stress case fills the inside half and forces a placement into the outside half at a reach extreme. The controller now checks its predicted tool position after decoding each candidate release point.

| Matched regression | Before | After |
| --- | ---: | ---: |
| [Outer slot](reactive/corner-before.json), seeds 44000–44011 | 22/36 | [36/36](reactive/corner-after.json) |
| [Six-skill chains](reactive/initial.json), seeds 71000–71023 | 70/72 | [72/72](reactive/chain-regression.json) |

The [production runtime](reactive/runtime.json) also passed 10/10 scripted moving-tray sorts in both sort orders and 5/5 early pushes along the other axis. They use the standard dashboard objects. The [supervised](reactive/supervised.json) and [reward-refined](reactive/refined.json) placement checkpoints both passed 54/54 selection trials. The supervised version had a shorter worst-case placement, so it ships with the controller.

### Clearance and false success reports

The first reach correction pointed straight toward home. On a [new 384-trial set](reactive/confirmation.json) it passed 381/384. All 48 chains succeeded. At the outer slot, the new object landed inside but an open finger remained against the previous occupant. The policy timed out, and the grader rejected the trial. These were seeds 97001 on slender and wide, and 97009 on wide.

The final correction favors depth over lateral motion to leave more room next to the neighboring slot. It passed [48/48 on those same outer-slot trials](reactive/corner-clearance.json) and [36/36 on the earlier corner set](reactive/corner-repeat.json). Median landing distance to the intended slot center on the 48 trials increased from 18.04 to 19.62 mm. Here the extra clearance matters more than landing exactly on the center.

The [fixed-layout placement comparison](reactive/fixed-place.json) uses the same new picker, trials, goal colors and physical grader as the first reach correction. It covers seeds 97000–97005 across three profiles and five conditions. The original placement policy was trained on fixed trays, so these results measure a distribution shift. The comparison includes differing admission, motion and verification logic.

| Paired condition | Original placement | Reactive placement |
| --- | ---: | ---: |
| Empty, randomized layout | 9/18 | 18/18 |
| One occupied half | 3/18 | 18/18 |
| Depth slide | 9/18 | 18/18 |
| Sideways slide | 9/18 | 18/18 |
| Both halves full | 9/18 | 18/18 |
| **Complete passes** | **39/90** | **90/90** |
| Success reports that failed containment or retention | 41 | 0 |

The same checkpoint hashes occur in several reports because the withdrawal limit, lift deadline and reach check live in controller code. The initial suite, frozen-center comparison, checkpoint selection and first corner run predate the reach check. Reports with `project: true` used the radial correction. The first push set predates the lift deadline change. Keep these reports separate from the final evaluation.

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
