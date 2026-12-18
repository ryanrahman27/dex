# DJ control from RGB, encoders and headphones

For the latest wide-board recording, start with the [paired-filter demo](../README.md#run-it). The studies below trace the earlier versions and describe how to retrain and test the skills.

The opt-in `--sensory` mode runs two Taku arms on a modular DJ controller in Isaac Sim 6. The [earlier film](duet.md) predates this experiment. Its control stack and results are separate.

## What each part knows

| Component | Inputs and responsibilities |
| --- | --- |
| Astra 6.3 | Receives overlapping master clips, a short B cue before playback, an audio-derived playing estimate, requested gestures, stage and remaining calls. It can choose or revise a gesture. The base mode has no musical brief. Track metadata, images, deck positions, scores and beat grids stay local. |
| Headphone controller | Receives a stream of pre-fader mono PCM from each player and its own requests. It estimates tempo over seven seconds and phase over recent beats. It requests a physical pitch adjustment, listens again, then requests jog corrections. It waits for fresh sound to confirm a nudge. |
| Arms | Start with one 576 × 384 RGB image of the board, use wrist RGB during approach and dial reading, and receive simulated joint and finger encoders. Motion and contact networks issue incremental commands. The hand estimates slider travel from its own movement. |
| Simulator and audio engine | Know the scene poses, control displacements, source audio and playheads. Instrument displacements produce the audio. Joint and jaw readings are reconstructed from robot link transforms. The dashboard and offline evaluator have instrument telemetry. |
| Training and evaluation | Use rendered labels and true mechanism motion. The live release acknowledgement only confirms that the gripper opened and withdrew. Success is scored separately after the run. |

The initial survey replaces the old address lookup. A convolutional detector predicts 15 heatmaps and board yaw. Two polynomial regressions fitted to training labels map image positions to the arm workspace by height class. A crop network estimates three slider positions along their rails. A missing survey or a low-confidence requested control stops execution. The survey is taken once, so moving the board after that can invalidate the estimate.

This is a hybrid controller. Supervised perception, learned motor and contact policies, and a learned audio pulse estimator work with programmed hand assignment, approach heights, kinematics, actuator limits, sequencing, grip recovery and beat-tracking logic. The system assumes a familiar board family, symbols, travel ranges, camera envelope and robot geometry. It has no demonstrated ability to operate arbitrary hardware. The controller has no direct input for ground-truth control locations, joint state of the instrument, camera calibration, source tempo or scoring results. It shares a process with simulation or audio code. The input boundary is a software interface.

## Live test with music

One paid run used Kevin MacLeod’s *Enter the Party* (120 BPM) and *EDM Detection Mode* (128 BPM), both cued at 36 seconds. Astra requested **play B → match B → cross to 100% B → end**. No effects or in-flight revisions were selected. One of 37 attempts failed to connect. Overlapping successful requests covered the first 76.25 seconds of the 90-second recording without gaps. The remainder played out after the final listening request.

The pitch fader settled at −6.214%, the wheel moved −31.94° and the crossfader reached 99.49% B. Both players were still running. During 4.45 seconds of matched overlap the median absolute beat-clock offset was 5.477 ms and the 95th percentile was 6.231 ms. The reference computes phase from assumed constant tempos, cue times, measured pitch travel and wheel rotation. It measures clock agreement, which can differ from perceived musical alignment.

That run used the first full survey model, before the slider and wrist refinements and dial recovery change. A separate run of the final controller on the same seed used six fixed requests including two crossfader positions, a 24° filter turn and cue A. All six mechanisms passed. The median reference offset was 1.521 ms over 14.4 seconds of overlap. Neither take met the strict simultaneous-motion test. One hand held the jog wheel as the other moved the fader. The timing report uses `--allow-hold` to make that distinction explicit. Replaying the instrument traces reproduced both stereo masters byte for byte.

Two earlier fixed-request development runs (seeds 71040 and 71041) stopped before a successful transition. The music results describe individual takes. Success across songs remains unmeasured. The worker uses a constant 120 BPM placeholder in the legacy score format. The pitch and wheel controller derives timing from sound. This is separate from the 120 and 128 BPM reference used offline.

## Visual evaluation

[Full metrics, failure seeds and checkpoint hashes](../benchmarks/sensory/summary.json)

We trained on 3,000 rendered boards. Randomization includes board translation, height and yaw, camera pose and field of view, independently permuted play/cue/loop buttons, control spacing, dimensions, slider positions, lighting and noise. Held-out images use 400 layouts starting at seed 90000 and control scales of 0.91× or 1.09×, outside the 0.93–1.07× training interval. One hit requires confidence at least 0.65 and XY error at most 12 mm. A complete image requires all 15 controls. Every condition reuses the same 400 labels.

| Initial survey | Hits / 6,000 | Complete images / 400 |
| --- | ---: | ---: |
| Normal RGB | 5,968 | 376 |
| Dark, blurred and noisy | 5,872 | 316 |
| Different board's image | 468 | 0 |
| Blank | 0 | 0 |

Normal RGB had a median error of 2.97 mm and 95th percentile of 7.56 mm. Mispaired images show that a plausible image can yield confident wrong answers. Median slider error on degraded images fell from 5.251 mm to 0.747 mm after exposure, color, noise and blur augmentation with a robust loss. These images were reviewed during development. They predate a 6 mm clearance adjustment between the sync switch and platter.

## Physical evaluation

Each trial requests play B, pitch B to −6.25%, filter A to 24°, crossfade to 40% and 100% B, then cue A. The six checks require correct movement and withdrawal. Missing steps count as misses. Button order must also match. See [mechanism tolerances](../src/taku_live/console_mix.py) and [the trial driver](../experiments/isaac/deck_trial.py). These sequences test manipulation independently of Astra, audio and jog timing.

| Controller and overhead input | Seeds | Complete trials | Successful steps |
| --- | --- | ---: | ---: |
| Initial RGB | 82000–82035 | 29/36 | 202/216 |
| Updated RGB, fresh layouts | 83000–83035 | 36/36 | 216/216 |
| Initial, dark and noisy | 82000–82011 | 0/12 | 45/72 |
| Updated, same dark and noisy layouts | 82000–82011 | 11/12 | 70/72 |
| Updated, fresh dark and noisy layouts | 84000–84011 | 12/12 | 72/72 |

In the physical stress test only the overhead survey is darkened to 48% intensity and receives Gaussian noise with a standard deviation of 16 on an 8-bit scale. On the repeated set, seed 82005 missed pitch and final crossfader travel. A blank physical survey stopped before the first gesture. The normal sets use different seeds. The repeated stress set informed development. Small simulated trials cannot establish a real-world success rate.

## Reproduce

Use matching code and weights on both machines. Follow the [GPU and SSH setup](listening.md#play-a-new-set). The visual checkpoints are in `src/taku_live/checkpoints/performance`. To test the two licensed tracks without model calls, run locally from the project root.

```sh
uv run python scripts/fetch_records.py
uv run python -m experiments.isaac.deck_session --vm my-gpu --seed 71041 --out runs/sensory/fixed
```

For **paid** by-ear direction, launch the dashboard, enter a key locally and start one set. The model may select a different sequence. With a remote worker, the API key stays on the client.

```sh
uv run python -m taku_live.console_live --vm my-gpu --sensory --astra --by-ear --reactive --seed 71041 --limit 48
```

Verify a live Astra recording with `uv run python -m experiments.isaac.verify_direction runs/radio/SESSION`. It checks the logged model-facing fields, audio hashes and dispatch timestamps. The surrounding log also contains local diagnostic meters. For the licensed pair, copy the worker's `runs/radio/JOB/episode.json` into the matching local session directory using the job ID in its report. The checker accepts `timeline.jsonl` or `timeline.jsonl.gz`. Run `uv run python -m experiments.isaac.duet_benchmark SESSION_DIR --records assets/records --allow-hold`. Omit the flag to require simultaneous wheel and fader displacement. This reference assumes B follows A, forward playback and no loops.

### Faster matching and phrase timing

Add `--phrase-aware` to the sensory command for a local cue preview. Use it for steady music with an instrumental intro. This option changes what the listening controller can hear. The original streaming mode above remains available.

```sh
uv run python -m taku_live.console_live --vm my-gpu --sensory --phrase-aware --astra --by-ear --reactive --seed 226 --limit 64 --tracks "/music/A.mp3" "/music/B.mp3"
```

The local listener auditions up to 48 seconds of B from the selected cue before playback. It compares tempo over the first eight and twelve seconds and checks the spectral texture of repeated one-, two- and four-bar passages. A sustained change gives an estimated deadline for the transition. Astra gets an estimated countdown when available, the opening loop request if active and guidance to keep lead vocals separate. The long preview stays local. The deadline is an arrangement estimate. A new instrument can trigger it and a repeating vocal can go undetected.

During play, the listener correlates the latest half-second of headphone sound with the preview. When the audio agrees and the measured tempo gap is at most 0.10 BPM, a match goes straight to the physical wheel. The robot leaves the pitch fader untouched. The log calls this gesture `alignB` or `alignA`. Its physical check measures wheel travel in degrees and requires a grasp and withdrawal. A hold is valid if no nudge is needed. Beat error needs separate evaluation. Larger tempo changes and uncertain registration keep the pitch-and-wheel path.

For a matched transition into B with a confident countdown and more than six seconds remaining, the gripper waits for a four-beat boundary relative to the incoming cue before starting the fade. This assumes the cue marks a phrase start. Astra chooses the fade targets and can revise them in motion. The timing estimate can be missed if the model waits or other gestures run long. No mixer automation silences vocals or changes transport speed.

If Astra requests a loop on the stopped B cue, the listener tests a repeating first bar against live headphone audio, including half-second clips spanning the repeat point. On release it estimates which part of the opening bar was playing and attempts to recognize the continuing music. Repeated bars can make this estimate ambiguous. An arbitrary loop created mid-track lacks a known anchor and disables the shortcut.

### Gradual handoff

With `--phrase-aware`, Astra chooses the crossfader target and can revise it while the hand is moving. For a matched handoff into B the listener estimates the time available **at the grip**, after the robot has approached the controls and verified the beat. The controller reserves 4.5 seconds before the estimated arrangement change and budgets up to six whole bars for full travel, capped at 14 seconds. A missing estimate or less than three seconds of usable whole bars keeps the original faster slide.

The arm limits speed using elapsed time and accumulated hand travel from joint encoders. Partial travel takes proportionally less time. Live target revisions change the direction or distance without resetting the speed limit. The contact and joint policies still produce the movement. Only measured instrument displacement changes the mix. The budget is an estimate, so a late request, a reversal, a missed grip or a bad cue prediction can still cause a clash.

An opening loop can stop repeating before the gripper withdraws from the button. The listener remembers the last confirmed opening bar before requesting release. It counts down from the end of that bar even if waveform registration drops. On reacquisition it uses the earlier deadline. This fallback can shorten the blend. It cannot authorize a wheel-only match or verify phase by itself.

### Trading bass with both hands

Add `--bass-swap` for a directed A to B mix. This mode adds a musical goal to the listening instructions. The model chooses individual requests, timing and filter strengths. It hears the master and gets the same cue and action information as the other phrase-aware runs. The robot still uses wrist images and encoders locally.

```sh
uv run python -m taku_live.console_live --vm my-gpu --sensory --phrase-aware --bass-swap --astra --by-ear --reactive --seed 226 --limit 64 --tracks "/music/A.mp3" "/music/B.mp3"
```

The paired skill is called `bassSwap`. It requires a previous bass cut on B, matched B and a crossfader request near the middle. These checks use the history of released requests. The existing `filterB` skill prepares the incoming deck. During the paired gesture each hand grips its own filter, waits for the headphone controller to confirm the beat and steers its own dial using a shared learned wrist reader, contact policy and joint controller. The target is a positive high-pass angle of 21–29° on A and the neutral position on B. The fader stays put until a separate request moves it. The post-run evaluator checks simultaneous movement of both filter mechanisms, the final angles, jaw opening and the crossfader position.

Both decks use overlapping 100 ms sine windows with a 50 ms hop and an equal 50 ms delay in the master. A ±3° centre detent leaves the signal flat. Positive turns raise the high-pass cutoff, and negative turns lower the low-pass cutoff. The unfiltered headphone taps still drive matching. To reproduce the master from instrument positions, use `Radio(sources, cue_b=cue, smooth_filters=True)` and the original audio and cue. Replays of older sessions retain their original filter response.

The by-ear listener requests fresh audio after an intermittent connection failure, counting the attempt toward the set limit. A successful response resets the failure count. Four consecutive connection failures stop the set after the current movement. This does not retry rejected keys or malformed actions.

For a recorded set, copy the corresponding Isaac episode into the recording folder alongside the timeline. Supply the exact same source files, including any intro edits. The checker also accepts decoded stereo `.npy` arrays at 48 kHz. It checks simultaneous knob movement and compares the reconstructed master to the stored audio byte for byte.

```sh
uv run python -m experiments.isaac.verify_direction runs/radio/SESSION
uv run python -m experiments.isaac.duet_benchmark runs/radio/SESSION --tracks "/music/A.mp3" "/music/B.mp3"
```

In one live test with the same near-tempo pair and seed 226, Astra requested a 26° high-pass turn on B, an intro loop, playback, a match, 50% B, a 26° paired swap, loop release and 100% B. The match took 5.45 seconds. The fader held at 49.7% B for the swap. Both filter mechanisms turned toward their targets on 11 shared simulation steps. A reached 23.82° and B returned to −2.25°, inside the neutral range. All nine mechanism checks passed, and the reconstructed master matched exactly.

The matched overlap lasted 30.90 seconds including the hold. The fader reached B about 14.1 seconds before the incoming vocal. In two-second windows before and after the swap, the louder channel in the 40–100 Hz band changed from A by 23.18 dB to B by 23.08 dB. These are relative channel levels before master limiting, measured on this recording. The first live attempt stopped after four intermittent connection errors. In the completed retry, overlapping input clips covered three unanswered requests out of 39, through the last listen at 63.8 seconds. The music played out after the model ended the set.

### Checking the full arm motion

The early paired take described above had wrist and jaw intersections on the compact console. Its mechanism checks only established that the controls moved and the grippers withdrew. The paired mode now moves both deck modules 50 mm outward, preserving their randomized control positions and leaving the crossfader in the middle. Older episodes without `wide_deck` still render on the original board.

Isaac adds one convex collider per moving visual shell alongside the fingertip contact shapes. The controller rejects paired grasps when the RGB-estimated spacing falls below 185 mm. A separate check projects all nine moving links on each arm from proposed joint targets and rejects commands with less than 5 mm of certified separation. At a full cut the hand allows 1.3 mm of additional travel to seat the cap against the rail stop. The physical cap still determines the sound.

Copy `arm-transforms.npy` and `episode.json` from the same Isaac job into the recording folder. The trace holds every physics substep, including holds during gestures. The second command also checks the full replay clock and the USD poses recorded at render time. Keep `rendered-arms.npy`, `shots.json` and `clock.json` together in the render folder.

```sh
uv run python -m experiments.isaac.arm_clearance runs/radio/SESSION
uv run python -m experiments.isaac.arm_clearance runs/radio/SESSION --film runs/radio/SESSION/rtx
uv run --with python-fcl python -m experiments.isaac.arm_clearance runs/radio/SESSION --film runs/radio/SESSION/rtx --triangles
```

The audit checks the 81 opposing link pairs using bounds that enclose the visual triangles. It requires matching pose samples and enough separation for the entire interval under linear translation and shortest-arc rotation. An inconclusive interval fails the audit. The reported distance is a conservative lower bound. Intentional contact with the controls and other kinds of contact within the scene are outside this cross-arm test.

The optional `--triangles` pass checks actual triangle intersections in the sampled poses. It includes non-adjacent links within each arm and moving links against the fixed robot body. Parent-child joints are excluded because those parts share a mechanical interface. A pass describes the recorded motion only.

### Comparison on one near-tempo pair

Five separate live Astra sessions used the same private recordings, an extended percussion intro on B, the same cue points and scene seed 226. Both tracks were close to 120 BPM. The music and raw traces from those five earlier runs stay private. Match time runs from accepting the match request through gripper withdrawal. The overlap column counts audio blocks between 5% and 95% B with both decks playing. The last column compares the first time the crossfader meter reached 99.5% B to the approximate incoming vocal entrance, determined from source timing after each session.

| Take | Match time | Matched overlap | Fade relative to incoming vocal |
| --- | ---: | ---: | ---: |
| Streaming baseline | 35.95 s | 10.80 s | 31.75 s late |
| Intro forecast, pitch fallback after loop | 21.75 s | 13.00 s | 19.45 s early |
| Intro forecast with loop recognition | 5.00 s | 2.30 s | 16.55 s early |
| Paced fade, lost the intro estimate on release | 5.45 s | 2.40 s | 15.85 s early |
| Paced fade, retained the loop exit deadline | 5.45 s | 9.05 s | 9.95 s early |

In the last session, Astra requested an intro loop, playback, matching, loop release and a full fade. The controller heard a tempo difference of about 0.03 BPM, nudged the wheel by −40.95° and left the pitch fader alone. The second hand held the platter during the fade. All five physical checks passed. The full sweep budget was 10.00 seconds. The measured crossfader settled at 99.60% B, leaving A at about −44 dB of gain. Instrument replay reproduced the original PCM exactly.

One of 25 requests failed to connect. Overlapping successful audio clips covered the first 42.75 seconds without gaps. The 32-second outro after the end decision preserves the incoming vocal in the recording. Reissuing the previous session’s five requests at their original times in a separate Isaac test gave 8.95 seconds of matched overlap with the fix. These results describe a specific pair. Larger tempo gaps still need the slower physical pitch adjustment.

Run physical checks on the Isaac host in a fresh output folder. For a noisy trial add `--ablation dark_noise` to the trial command. Use `--ablation blank` for a rejection check.

```sh
source /workspace/taku-runtime/isaac-env.sh
export PYTHONPATH=src
python experiments/isaac/deck_trial.py --seed 83000 --count 36 --out runs/sensory/physical
python -m experiments.isaac.deck_summary runs/sensory/physical --seed 83000 --count 36
```

### Refit the visual models

Run in the same Isaac environment. These commands create candidate weights in a separate directory. Render and physics results can vary with machine, scheduling and renderer version.

```sh
mkdir -p runs/sensory/weights
python experiments/isaac/deck_capture.py --seed 30000 --count 3000 --out runs/sensory/train
python experiments/isaac/deck_capture.py --seed 90000 --count 400 --test --out runs/sensory/eval
python experiments/isaac/deck_train.py --data runs/sensory/train --steps 4200 --out runs/sensory/weights/survey.pt
python experiments/isaac/deck_slider.py --data runs/sensory/train --steps 4800 --out runs/sensory/first.pt
python experiments/isaac/deck_slider.py --data runs/sensory/train --steps 4800 --pretrain runs/sensory/first.pt --out runs/sensory/weights/sliders.pt
python experiments/isaac/deck_capture.py --wide --seed 74500 --count 960 --out runs/sensory/wide
python experiments/isaac/deck_slider.py --data runs/sensory/wide --steps 1200 --pretrain runs/sensory/weights/sliders.pt --out runs/sensory/weights/wide_sliders.pt
python experiments/isaac/performance_data.py --turn --seed 1412 --count 2400 --out runs/sensory/closeup
python experiments/isaac/rgb_train.py turn --data runs/sensory/closeup --out runs/sensory/weights --pretrain src/taku_live/checkpoints/rgb/turn.pt --steps 2400 --lr 0.00023 --batch 72
python experiments/isaac/deck_eval.py --weights runs/sensory/weights/survey.pt --data runs/sensory/eval --out runs/sensory/metrics.json
```
