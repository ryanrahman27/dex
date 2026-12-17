# Two decks, one Taku

This page describes the original Sync-button performance and its recorded results. For ongoing audio feedback, the physical pitch slider and the learned scratch actor, see [Mix by ear](listening.md). New runs also use the new scratch actor in this older interface. To reproduce its original scripted strokes, use the historical revision `d6d44fa`.

[Watch the set with sound](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-decks.mp4) · [Astra's six moves](../benchmarks/performance/plan.json) · [Score](../benchmarks/performance/tuned/score.json) · [Wrist observations](../benchmarks/performance/tuned/observations.zip)

![Taku operating a two-channel DJ controller in Isaac Sim 6](media/taku-decks.jpg)

> Play B, beatmatch it to A, blend to 45% B, scratch B twice, turn A's filter to +32 degrees, then crossfade all the way to B.

Deck A starts playing at 120 BPM. B waits at its cue at 128 BPM. Listen for the second rhythm as the fader moves toward the middle, two back-and-forth strokes on B, then the bass dropping out of A. The cut ends on B alone. Both tracks are [original 32-beat instrumentals](../experiments/isaac/performance_sound.py).

## Try your own tracks

From the root of the cloned repository, start [the local player](http://127.0.0.1:8792).

```sh
uv sync --locked
uv run python -m taku_live.console_decks
```

Load both decks and choose **Remix the recorded set**. Listen in the audio player or save the 48 kHz stereo WAV. The video keeps the original soundtrack. This mode reuses all 697 measured samples, including the little overshoot on the first transition. It needs no GPU or API key.

- The browser accepts 48 kHz, 16-bit PCM WAV, mono or stereo, 8 seconds to 10 minutes and up to 120 MB per file.
- To decode other formats locally with FFmpeg, start with `uv run python -m taku_live.console_decks --tracks song-a.mp3 song-b.flac`. Add `--bpms 120 128` to override tempo estimation.
- Use tracks with a clear steady beat near the start. The analyzer looks at spectral onsets in the first minute, searches roughly 75–176 BPM and estimates a pulse offset. It can miss a downbeat or pick half time. Manual BPM overrides accept 60–190. Short tracks wrap. Varispeed changes pitch with tempo.
- In replay mode, changing music preserves the original gesture times. New runs use A's starting tempo for the duration of blends and waits.

## Ask Astra for a new performance

Use the [Isaac Sim 6 setup](isaac.md#reproduce-on-linux) and [RGB environment](rgb.md#run-the-arm) on the GPU host. Install FFmpeg and DejaVu fonts there. Keep the same project revision on both machines. Launch **one** of these commands in the ordinary project environment. Use an SSH alias with a verified host key and noninteractive access for the remote command.

```sh
uv run python -m taku_live.console_decks --isaac-python .venv-isaac/bin/python
uv run python -m taku_live.console_decks --vm my-gpu --remote-root /workspace/taku-live --remote-env /workspace/taku-runtime/isaac-env.sh
```

The remote environment script should activate Isaac for `python`. Use `--port-ssh` for a custom SSH port. For password login on WSL or Linux with the default remote paths, use `TAKU_DECKS=1 bash scripts/dj.sh my-gpu 22` and open [port 8793](http://127.0.0.1:8793). The Python commands default to [port 8792](http://127.0.0.1:8792). Stop the server with Ctrl+C.

Enter the API key at the hidden terminal prompt or set `OPENAI_API_KEY` locally. A language request makes one paid call to `gpt-6.3-astra` with the prompt, tempos and [survey photo](../benchmarks/performance/survey.jpg). The worker receives the validated plan including instruction text and tempos over SSH. The key and source tracks stay local. The worker returns a silent video and readings. The local player then renders the mix and joins it to the video. This takes time after each prompt. It does not stream a live performance. Use `--manual` with either Python command to build a set without an API key.

Try these instructions, starting each set from A playing and B stopped.

- “Start B, sync it to A, blend to 60% B and scratch B once. Wait four beats, then finish on B.”
- “Play B, slow B down by 5 percent, blend to 65% B, turn B's filter to −30 degrees, loop B, add echo to B, then cue B.”
- “Start B and sync A to B. Set A's pitch to +4%, loop A, scratch A twice, add echo to A, cue A, then play A.”

Each request allows up to 20 operations. The arm handles one gesture at a time. Reaching and releasing take several beats, so waits add time between gestures. A missed grasp can end a take early. Inspect the measured actions and the worker's `runs/dj/<job>` logs. Successful live mixes are saved under the local `runs/dj/` directory.

## The 17 controls

The [AlphaTheta XDJ-AZ control map](https://downloads.support.alphatheta.com/software_info/all-in-one-dj-systems/XDJ-AZ/XDJ-AZ_MIDI_Message_List_E1.pdf), [Pioneer DJ OPUS-QUAD](https://www.pioneerdj.com/en/product/all-in-one-dj-systems/opus-quad/) and [Denon DJ PRIME 4+](https://www.denondj.com/prime-4-plus) informed the paired decks, central mixer, jog wheels, sync and effects. This original, compact two-channel panel fits one robot's reach. Raised jog spindles let a parallel gripper turn the wheels. It omits extra channels, a library browser, stems, separate channel EQ bands and headphone monitoring.

Each side has eight controls. Append A or B to the control name. The crossfader is shared.

| Control | Physical gesture and result |
| --- | --- |
| `play` | Press to toggle play and pause. |
| `cue` | Press to return to the first beat, stop and clear loop and sync. |
| `sync` | Press to match the other deck's tempo and beat phase. Start the incoming track first. |
| `pitch` | Slide to an absolute tempo offset from −10% to +10%. Moving the slider releases sync on this deck. |
| `jog` | Grip and scratch 1–6 cycles. Wheel motion moves the sample cursor in either direction. Release returns to the running beat grid. |
| `loop` | Press to enter or leave a four-beat loop. |
| `filter` | Turn from −65° low-pass through neutral to +65° high-pass. |
| `echo` | Press to toggle a stereo echo with repeats spaced three quarters of a beat apart. |
| `cross` | Slide between 0% B (A alone) and 100% B (B alone) with an equal-power mix curve. |

`wait` holds for 1–16 beats. Button values are zero. [The transport](../src/taku_live/console_mix.py) interprets button travel, slider positions and wheel angles sampled at 30 Hz. [The audio renderer](../experiments/isaac/performance_sound.py) interpolates the resulting sample positions at 48 kHz. Physical Sync applies software beatmatching. The robot does not listen to the music or learn beatmatching by ear.

## What is learned

1. [Astra](../src/taku_live/console_performance.py) chooses controls, order and targets in one response. It gets a reference view of the booth. It cannot issue joint commands.
2. [The arm controller](../experiments/isaac/performance_arm.py) starts at nominal addresses on a known faceplate. It tracks fader motion using gripper displacement. A learned wrist RGB network refines the target within a bounded region. Learned reach, seven-joint motion, visual dial and contact models use RGB and proprioception. No online IK, depth image or simulator object pose is supplied to these models.
3. The phase sequence, travel limits, four-beat cosine fader trajectory, ±32° wrist goals, button travel and failure checks are programmed. This is a hybrid controller. The scratch sequence itself was not learned from a DJ.
4. PhysX simulates the passive controls. Scoring and sound use the resulting motion. The [driver-free tests](../tests/test_performance.py) also remove the jog signal and inject an extra button press to check that both change the result.

### Measurements

The [recorded performance](../benchmarks/performance/tuned) passed six of six moves. Both buttons traveled 9 mm. The fader reached 46.06% B for a 45% request and finished at 100%. B completed two scratch cycles with 35 reverse ticks. A's filter reached +30.70° for a +32° request. Both transports ran in sync for 18.23 seconds. They played with the fader between 5% and 95% for 13.27 seconds. These durations refer to the 23.23-second simulation. The film adds a three-second introduction and six-second ending.

[Channel A](../benchmarks/performance/channelA/score.json) and [channel B](../benchmarks/performance/channelB/score.json) used separate local plans. Together with the Astra take they cover all 17 physical inputs. Three further runs of the same six moves passed on seeds [118](../benchmarks/performance/test118/score.json), [350](../benchmarks/performance/test350/score.json) and [402](../benchmarks/performance/test402/score.json). These are small variations on one layout, including randomized starts, lighting, wrist view, panel translation up to 4 mm horizontally and 2 mm vertically, and yaw up to 0.014 radians. Transfer to an unfamiliar commercial deck remains untested.

## Reproduce on the GPU

From the Isaac environment with assets installed, run the saved plan without another model call. To render that new take instead of the archived one, change `take` to `runs/set/live`.

```sh
export PYTHONPATH="$PWD/src"
python experiments/isaac/performance.py --score benchmarks/performance/plan.json --out runs/set/live --seed 226
take=benchmarks/performance/tuned
python experiments/isaac/performance_film.py --input "$take" --out runs/frames --width 1920 --samples 2
python experiments/isaac/performance_edit.py --input "$take" --frames runs/frames --out runs/set.mp4
python experiments/isaac/performance_film.py --replay --input "$take" --out runs/replay
```

For the 3D replay, keep the exported files together, open `booth.usdc`, select `/World/BoothCam` and play the timeline. Physics is disabled in this export so the recorded motion and attached WAV stay together.

### Wrist training

We generated 3,200 RTX images with varied control positions, approach errors, lighting, materials, wrist rotations and camera mounts. Fine-tuning the wrist encoder on the GPU gave mean absolute position errors of 1.11, 1.15 and 2.96 mm along X, Y and Z on 169 withheld images. These are image-level errors from the same generator. The [published checkpoint](../src/taku_live/checkpoints/performance/hand.pt) is used only for this panel.

```sh
export PYTHONPATH="$PWD/src"
for s in 894 895; do
  python experiments/isaac/performance_data.py --seed "$s" --count 1600 --out runs/set/data
done
python experiments/isaac/rgb_train.py hand --pretrain src/taku_live/checkpoints/rgb/hand.pt \
  --data runs/set/data --out runs/set/weights --steps 2600 --batch 80 --lr .00038
```

Use an empty data directory to reproduce this split. For a new experiment, back up the released wrist checkpoint before replacing it with `runs/set/weights/hand.pt`. To regrade all the archived sensor traces on CPU, run `uv run pytest -q tests/test_performance.py` in the regular project environment.
