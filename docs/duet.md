# Two hands on the mix

For the newer controller with randomized layouts and audio-only direction, see [RGB and headphone control](sensory.md). The film below uses the earlier controller.

[Watch with sound](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-duet.mp4) · [Stereo master](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/benchmarks/duet/master.wav) · [Astra decisions](../benchmarks/duet/report.json) · [Trials](../benchmarks/duet/trials.json)

![Two arms working the pitch fader, jog and crossfader](media/taku-duet.jpg)

> Start B, match it to A by ear with the pitch slider, crossfade to 50% B once aligned, scratch B twice, then finish at 100% B.

Astra 6.3 chose the five gestures, requested four extra listens and ended the set. Each of ten requests included a recent audio clip and camera views. The recording lasts 108.3 seconds on the audio clock. Look for the pitch adjustment at 21 seconds, both hands at 55 seconds and the scratch around 71 seconds. The two arms ran in one Isaac Sim 6 scene on an L40S. The film re-renders the measured poses from new angles, with the original wrist feed and audio.

## Play it

```sh
uv sync --locked
uv run python -m taku_live.console_live
```

Open [the monitor](http://127.0.0.1:8794) and press **Play the session**. Replay uses no API key or GPU. For live use, follow the [GPU and SSH setup](listening.md#play-a-new-set). Use the same revision on both machines. The simulator accepts bounded requests for a single gesture and numeric corrections from the local headphone monitor. It never receives music files or the API key.

```sh
uv run python scripts/fetch_records.py
uv run python -m taku_live.console_live --vm my-gpu --astra
```

### Continuous Astra direction

Use `--continuous` with `--astra` to let the model review its next move during long reaches and blends. Enter a musical goal in the monitor. The example below cues B on a drum intro and leaves every gesture to the model. Adjust the cue for your own track. Use recordings you have permission to send to OpenAI. The local key prompt masks input.

```sh
uv run python -m taku_live.console_live --vm my-gpu --astra --continuous \
  --tracks "/music/first.mp3" "/music/second.mp3" --intro-cue 7.31 --limit 20
```

Try “Make a smooth two-handed transition from A into B. B has a short drum intro. Keep the beats aligned and the vocals apart. Choose the gestures and timing. Finish on B alone with its loop off.”

- The local mixer runs continuously. Starting at two seconds, Astra gets separate requests approximately seven seconds apart. Each contains recent master audio with one second of overlap, up to four time-stamped booth views, the latest wrist view when available, the measured controls, the current gesture and any pending proposal. The camera refreshes during arm motion. Timestamps make repeated images visible. The 24-second audio buffer can leave gaps after a slow response.
- Each response can confirm or replace a pending proposal, ask for another listen or end the set. A gesture already in progress finishes first. If a new review is in flight when the arm finishes, the controller waits for it. A model error or exhausted budget can end the session early. There is no manual fallback. The 20-request example is a paid ceiling for one set. The default is ten. After a normal end the mixer records another ten seconds.
- The recorded decision log includes request and response times, SHA-256 digests for the supplied sound and images, and an `accepted` timestamp for dispatched choices. Run `uv run python -m experiments.isaac.verify_direction runs/radio/SESSION` against an unmodified recording. It recomputes input digests from the camera log and master WAV, measures audio coverage through the final request and checks accepted gestures against the execution log. This verifies local consistency. It cannot establish how much weight the model gave each input.

### Let Astra mix by ear

```sh
uv run python -m taku_live.console_live --vm my-gpu --astra --by-ear \
  --tracks "/music/first.mp3" "/music/second.mp3" --limit 72
```

The monitor opens without a prompt. Astra gets the job of mixing two records, the control definitions and the state of the robot. It chooses the gestures, effects and timing. The request excludes track names, beat estimates, camera views and a musical brief. The arms still use RGB locally in Isaac, and the beatmatching skill still listens to the two decks. An optional `--intro-cue` selects a starting position on B.

The first request starts after two seconds. Later requests start at least 1.5 seconds apart with one in flight at a time. Each normally includes the last four seconds of master audio. A slower response extends the next window to preserve overlap up to the 24-second buffer. When B is stopped at its starting cue, a three-second preview of B and 200 ms of silence precede the master. Only the master plays to the audience.

The model can revise its proposal while the arms move. Physical gestures can take several seconds and run to completion. A new review does not interrupt a grasp. During a scratch, the mixer spreads measured wheel displacement over three audio blocks so a missing update does not release the platter mid-stroke.

Each set can incur up to `--limit` paid requests. The default is 10, which may be too short for a full set. The maximum for this mode is 96. Only use audio you can send to OpenAI. Keep the local session directory private, including the master, cue, camera log and reports. After a normal end the recorder captures 18 seconds of playback. The verification command above checks the audio windows against the master and saved cue.

### Faster arms and live target updates

Add `--reactive` to `--astra --by-ear` on a matching client and Isaac worker. This mode keeps the same paid request limit. Start with a short set and watch the per-request and physical motion times separately.

```sh
uv run python -m taku_live.console_live --vm my-gpu --astra --by-ear --reactive \
  --tracks "/music/first.mp3" "/music/second.mp3" --limit 64
```

The robot can change an active crossfader, filter or direct pitch target without letting go. Returning the same control with a new absolute value revises the target. A slide restarts from the measured hand position. Scratch count changes take effect between complete strokes. Button presses and the beatmatching routine stay atomic. A different control is a proposal for the next gesture. A listen response lets the current movement continue. Late edits expire with their gesture.

The controller sends wheel corrections asynchronously during a matched blend. The arms retain their alignment check and minimum separation. The faster profile batches drive updates, takes six PhysX substeps per 30 Hz control tick, reduces redundant camera renders and increases joint motion during free travel. Actual speed depends on hardware, network delay, camera inference and contact. This is a simulation profile.

Each change request records its `edit_segment`. Only the worker acknowledgement sets `applied` and `edit_stage`. The verifier checks those times against the active targets and reports the final target for each gesture. Calls that failed to connect appear in `unanswered` and contribute no audio coverage. Check the `revisions` list to distinguish a live edit from an unchanged target.

### Render a smooth replay

The live mixer runs at 20 audio blocks per second. A block can receive several robot poses or none. The original monitoring edit displays the last pose received on each tick. For a presentation, the renderer can instead move the camera on a continuous clock and sample the robot at 60 fps. This is an offline reconstruction of a recorded performance. It does not rerun Astra or change the controller, sound, or duration.

Run these commands in the Isaac environment with FFmpeg and the project source on the Python path. The released take includes both the pose archive and the audio timeline. For a new run, point `--input` at the matching Isaac episode directory and `--timeline` at the local session directory. The renderer checks the measured controls before pairing them.

```sh
export PYTHONPATH="$PWD/src"
take=benchmarks/duet
out=runs/duet-60
python experiments/isaac/performance_film.py --input "$take" --timeline "$take" \
  --fps 60 --width 1920 --samples 2 --out "$out/frames"
python experiments/isaac/listening_edit.py --frames "$out/frames" --record "$take" \
  --out "$out/silent.mp4"
ffmpeg -i "$out/silent.mp4" -i "$take/master.wav" -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 256k -movflags +faststart "$out/duet.mp4"
```

The default camera alternates wider shots with details. To direct the camera yourself, pass `--cuts path/to/cuts.json`. Each entry lists start time in seconds, view, and start and end positions along that view's path. For example, `[[0,"wide",0,1],[7,"playB",0.9,0.2],[12,"desk",0,1]]` uses three shots. Available views include `wide`, `portrait`, `arc`, `desk`, `full`, `pair`, and control names. Add `--scout 2 8 13` to preview individual seconds in a separate folder.

The film smooths packet arrival jitter within each gesture and interpolates link transforms relative to their parents. The hands stay still during waits. Intermediate positions are estimates and can differ from individual packet times. Use the original timeline and pose archive for contact measurements. The smooth edit omits the intermittent wrist inset and preserves the recorded buttons and decisions on the audio clock.

### Local preset

For a private mix from your own local files, omit `--astra`. With `--intro-cue` the default sequence presses Loop on the stopped incoming deck, starts it, matches it, fades over, then releases the loop. Pick a time in seconds with at least six seconds of pre-roll and four clean beats ahead. The loop length freezes at the physical button press. Playback continues for 26 seconds after the last gesture.

```sh
uv run python -m taku_live.console_live --vm my-gpu \
  --tracks "/music/first.mp3" "/music/second.mp3" --intro-cue 7.31
```

The SSH helper accepts the same options after the port. Use `TAKU_DECKS=2 TAKU_MANUAL=1 bash scripts/dj.sh my-gpu 22 --tracks A.mp3 B.mp3 --intro-cue 7.31` and open [port 8795](http://127.0.0.1:8795). A live Astra set sends clips of the mix and camera images to OpenAI and incurs API charges. Only enable this mode for tracks you have permission to process that way.

## What moves the music

- **Listening.** The [onset network](../src/taku_live/console_listen.py) consumes spectral changes in eight bands. A period search and phase estimator read pre-fader music. The monitor re-auditions the preceding source window at the current slider speed roughly once per second. This is a digital headphone tap, with knowledge of playhead positions and fader readings. It does not use filenames, tags, supplied grids or reference tempos. The first minute supplies candidate cue points.
- **Pitch and jog.** A learned controller proposes a fader position from the acoustic tempo ratio. The gripper closes on the physical cap and follows a sliding target. A feedback rule requests small re-adjustments and turns a phase discrepancy into a signed jog angle. The hand can release and regrip for a longer turn. Only measured slider displacement sets sustained rate. A turn of the spindle while nudging advances or retards the audio by 1.8 seconds per revolution. Scratch mode uses the separate learned stroke actor and returns to the running clock. Both Sync buttons are rejected.
- **Both hands.** For `matchB`, the left hand works B. During the subsequent crossfade it stays on the wheel and receives new nudge goals every 13 physics control steps. The right hand moves the crossfader. `matchA` swaps roles. For the reverse direction, start with B audible and both decks playing. A manual pitch gesture cancels the match. A match authorizes physical adjustments during the gesture and subsequent blends. It cannot hold two free-running tracks in phase indefinitely once both hands have withdrawn.
- **Skills.** The left arm runs the trained right-arm joint network with reflected joint signs, positions and rotations. Both arms have physical finger pads and independent actuators. Wrist RGB refines nominal addresses on a known faceplate. Learned reach, motor, grasp and scratch policies run inside programmed approach, contact, verification and release phases. Fader paths, jog error conversion, the decision to regrip and hand assignment are programmed. Both arms grasp the center spindles. Rim brushing, free-form board localization and whole-body collision avoidance remain open. A minimum fingertip separation check supplements finger physics.
- **Feedback.** PhysX advances 16 substeps per 30 Hz control step. The 48 kHz stereo client delivers 50 ms blocks independently of GPU and SSH latency. In the released run the robot sent 752 updates in 108.3 seconds. The local audio clock stayed within 30.47 ms of schedule. The simulation can fall behind wall time. Astra sees clips at decision times and never controls individual joints.

### What changed during testing

The public Astra take and the first genre runs used nearest-beat matching. A long reach in the first rock test knocked the cap sideways before the grasp and timed out. A clearance waypoint fixed the repeat on seed 675. A later reset hit wrist limits during that waypoint, so the approach target was lowered. The current controller checks fresh sound, a phase discrepancy within 0.055 beats and a tempo gap under 0.7 BPM before starting a matched blend. The trial file marks which runs included that check.

A private vocal mix exposed a separate problem. Equal beat periods can put a kick against a snare. The current code compares low and high frequency energy at alternate pre-roll pulses. It uses a two-beat cycle only when both decks have consistent contrast. Otherwise it falls back to a one-beat cycle. It can confuse syncopation or a breakdown. It does not identify complete bars or vocal phrases. The musical cue and choice of records are human decisions. Use steady tracks around 84–164 BPM within the physical ±10% range. Pitch changes with speed.

## Results

These are completed development runs on six pairs, plus one reverse test. They span successive controller revisions and different contact timings. They do not establish a success rate for unseen music. The first row uses Astra. The other rows use predefined high-level gestures with live audio feedback and physical execution.

| Records in A / B order | Seed | Fader | Matched overlap | Median estimated offset |
| --- | ---: | ---: | ---: | ---: |
| Enter the Party / EDM Detection Mode | 226 | B −6.251% | 42.45 s | 0.70 ms |
| Cool Blast / Dances and Dames | 498 | B +3.331% | 5.35 s | 0.97 ms |
| Surf Inspector / Hotrock | 675 | B −6.220% | 6.50 s | 2.03 ms |
| Griphop / Carpe Diem | 701 | B −6.339% | 7.95 s | 3.20 ms |
| Gonna Start v2 / Easy Jam | 129 | B +7.165% | 7.30 s | 4.07 ms |
| Realizer / Your Call | 402 | B +4.147% | 6.05 s | 2.16 ms |
| Enter the Party / EDM Detection Mode, return to A | 226 | A +6.668% | 5.15 s | 1.08 ms |

Overlap counts blocks between 5% and 95% B while matched and playing. The table uses the listener's own phase estimate. The reverse trial deliberately crossed to B without matching first to set up the return. Only the return is scored.

For the public take we also integrated the measured fader and wheel at the audio block boundaries using independent constant-tempo reference clocks of 120 and 128 BPM with a common beat origin. The median absolute offset was **1.75 ms**, the 95th percentile **9.31 ms** and the maximum **11.06 ms**. The clocks continue under slip scratches, so this measures underlying pulse alignment, not every audible transient. On the disco pair the corresponding reference median was 6.56 ms. These estimates assume fixed tempo and known beat origins.

In the public take, both controls moved in 19 of 126 bimanual blend steps above thresholds of 0.1 mrad and 0.01 mm. The remaining steps include steady holding. The minimum distance between tool tips was 158 mm. The [benchmark](../experiments/isaac/duet_benchmark.py) checks that every recorded control input matches the pose log. With the source records it also regenerates the stereo samples without running the feedback controller. Decoder differences can affect the byte comparison.

```sh
uv run pytest -q tests/test_duet.py tests/test_listening.py
uv run python -m experiments.isaac.duet_benchmark
uv run python scripts/fetch_records.py --suite
uv run python -m experiments.isaac.duet_benchmark --records assets/records
```

The [download manifest](../scripts/fetch_records.py) pins each of the twelve tracks by ISRC and SHA-256. The command checks the artist's downloads before writing local copies under `assets/records`. To try a different pair use `--tracks` and `--seed` with the live client. The public Astra trace and per-trial summaries are included in the repository. For the RTX edit, use the [film commands](listening.md#reproduce-the-checks) with `take=benchmarks/duet`.

All twelve tracks are by [Kevin MacLeod](https://incompetech.com/music/royalty-free/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The released film and WAV use excerpts of [Enter the Party](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1100240) and [EDM Detection Mode](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1500026), mixed, repitched and scratched. Keep the credits when redistributing. The MIT license covers project code.
