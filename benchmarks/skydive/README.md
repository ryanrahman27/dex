# Skydive dashboard session · seed 226

This is the 127.05-second set shown in the [film](../../docs/media/skydive.mp4). [Rebuild it on CPU](../../README.md#rebuild-the-mix-on-cpu), [repeat the nine requests](../../README.md#rehearse-without-an-api-key) or [start a new desktop session](../../README.md#direct-a-set-from-the-desktop).

| File | Contents |
| --- | --- |
| [prompt.txt](prompt.txt) | The instruction entered in Skydive. It was recorded separately from the dashboard. |
| [report.json](report.json) | Accepted choices, releases, button presses, cue times and final state. The last choice ends the set. Times are seconds except `buttons`, which uses 20 Hz ticks. |
| `timeline.jsonl.gz` | 2,541 ordered blocks of deck meters and instrument measurements. A block may hold several measurements or none. |
| `episode.json.gz` | One initial pose and 1,165 control samples. The worker records `matchB` as `alignB` when audio calls for a wheel correction alone. |
| [audit.json](audit.json) | Ten scored mechanisms, timing estimates on the original audio and the original stereo PCM hash. |
| [cuts.json](cuts.json), [clock.json](clock.json), [shots.json](shots.json) | Camera cuts, frame count and fractional pose index for each film frame. |
| `arm-transforms.npy.gz`, `rendered-arms.npy.gz` | Poses of 18 moving links at 6,996 physics samples and 7,623 film frames. Each entry is a 4×4 float64 transform. |
| [clearance-report.json](clearance-report.json) | [Swept bounds and mesh tests](../../README.md#audit-the-public-recording-on-cpu) for this trajectory. |

The worker's local plan is the execution record. The desktop selected gestures while the set ran. The dashboard records the interface as `skydive` and the operator as `unverified` because it cannot distinguish a human click from an agent click.

The camera packets, commercial audio and raw session files stay private. The public soundtrack uses the generated practice pair with the recorded controls. The mechanism measurements are identical across the two soundtracks. The audio estimates in the timeline describe the original take.
