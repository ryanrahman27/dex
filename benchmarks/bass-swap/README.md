# Paired filter session · seed 226

This folder records the earlier Astra 6.3 run in Isaac Sim 6. [Rebuild this mix with `--take astra`](../../README.md#earlier-astra-demo) or [check the physical trajectory](../../README.md#verify-and-render) with `benchmarks/bass-swap` in place of `benchmarks/skydive`. The public [film](../../docs/media/bass-swap.mp4) uses the measured movements with a new practice soundtrack.

| Data | Meaning |
| --- | --- |
| [report.json](report.json) | Selected fields from the local session log, including cue times, decisions, dispatches and releases. A release acknowledges withdrawal. The physical score is separate. |
| [verification.json](verification.json) | Result of verifying the original Astra requests, clip coverage and execution against the complete private log. Four attempts were unanswered. |
| `timeline.jsonl.gz` | 2,028 audio blocks in order at 20 Hz. Each block contains the instrument readings received since the previous block, plus local diagnostics. A block may contain zero or multiple readings. |
| `episode.json.gz` | Initial robot state and 1,144 control frames, including rigid poses, physical measurements and the worker’s gesture history. Camera file references are omitted. |
| [audit.json](audit.json) | Results for the original mix, including individual mechanism checks, audible overlap, timing estimates and a hash of the private stereo PCM. |
| [bass.json](bass.json) | Before and after windows for the original two channels, using the 40–100 Hz band before master limiting. |
| `arm-transforms.npy.gz` | Physics transforms for 18 moving bodies at 6,870 substeps. |
| [cuts.json](cuts.json), [clock.json](clock.json), [shots.json](shots.json) | Authored camera cuts, film frame rate and frame-by-frame camera path with fractional pose indices. |
| `rendered-arms.npy.gz` | USD transforms read back from the renderer for all 6,084 frames. |
| [clearance-report.json](clearance-report.json) | Swept cross-arm bounds and sampled full mesh intersection checks on both traces. |

The two `.npy.gz` arrays use float64 with shape `(samples, 18, 4, 4)`. The [auditor](../../experiments/isaac/arm_clearance.py) defines link order and converts the stage matrices into translation and rotation. The [clock code](../../experiments/isaac/film_motion.py) verifies that flattened audio inputs match the episode exactly before interpolating poses. The recorder starts with a rest pose, which has no matching input.

The client log is the source for musical decisions. The Isaac worker uses a local execution plan, so its internal model label can say `local` even when Astra directed the session. The requested `matchB` is recorded as `alignB` by the worker when the listener selects wheel-only alignment. This changes neither the requested goal nor the measured wheel motion.

The commercial audio, camera packets, credentials and raw API payloads are excluded. The public traces support recomputing the movement and clearance checks. Recreating the original audio requires the matching local recordings. Verifying what the model received requires the original private log. The public session summary alone cannot prove the source of a model decision.
