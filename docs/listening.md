# Mix by ear

The [current two-hand controller](duet.md) uses physical pitch and jog movement for all matching. This page documents the earlier single-arm recording, including its electronic trim. The live setup below runs the current controller.

[Watch the performance](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/taku-listening.mp4) · [Stereo recording](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/benchmarks/listening/master.wav) · [Astra decisions](../benchmarks/listening/report.json) · [Benchmark](../benchmarks/listening/benchmark.json)

> Start B, match it to A by ear with the pitch slider, crossfade to 50% B once aligned, scratch B twice, then finish at 100% B.

![Taku using the tempo fader and jog wheel in the studio](media/taku-listening.jpg)

The arm ran in Isaac Sim 6 on an L40S. Audio ran on a separate clock in Ubuntu. This recording lasts 62.95 seconds. It includes the time spent listening, moving the arm and waiting for the model. The film uses new RTX camera angles rendered from the actual poses. The wrist inset, control values and audio come from the session.

## Replay the instrument

Run from a cloned checkout with [uv](https://docs.astral.sh/uv/) installed. Open [the monitor](http://127.0.0.1:8794) and select **Play the session**. This uses the archived views, measurements and stereo recording. It makes no API calls.

```sh
uv sync --locked
uv run python -m taku_live.console_live --replay benchmarks/listening
```

## Play a new set

Prepare the GPU host using the [Isaac 6 guide](isaac.md#reproduce-on-linux) and [RGB setup](rgb.md#run-the-arm). Use matching checkouts, a CUDA PyTorch build and the Taku assets. The audio source and dashboard stay on the local computer. Fetch the two demonstration tracks there, or pass your own authorized audio files to the Python command with `--tracks A.mp3 B.flac`.

```sh
uv run python scripts/fetch_records.py
```

For a remote GPU with a verified host key and noninteractive SSH access, run this command locally. The remote environment script should activate the Isaac Python environment. Adjust the paths and use `--port-ssh` if needed.

```sh
uv run python -m taku_live.console_live --vm my-gpu --astra \
  --remote-root /workspace/taku-live --remote-env /workspace/taku-runtime/isaac-env.sh
```

- For a local Isaac installation on Linux use `uv run python -m taku_live.console_live --isaac-python .venv-isaac/bin/python --astra`.
- The Python commands serve [port 8794](http://127.0.0.1:8794) by default. Use `--port 8795` to leave the replay monitor running.
- To use the SSH passphrase helper on Linux or WSL with the default remote paths, run `TAKU_DECKS=2 bash scripts/dj.sh my-gpu 22` after fetching the tracks. Open [port 8795](http://127.0.0.1:8795).
- For the predefined five gestures with the same live controller, omit `--astra` or set `TAKU_MANUAL=1` on the SSH helper. This uses GPU time only.
- In Astra mode, enter an API key at the hidden local terminal prompt or set `OPENAI_API_KEY` locally. Press **Start the set** to begin. Allow time for the simulator to start. **Stop** ends playback and stops scheduling new moves. A gesture or API request already in progress may finish. Ctrl+C shuts down the server.
- A live set runs up to five minutes and 18 gestures. The default limit is ten paid request attempts per set, including at most one connection retry. Set `--limit` between 1 and 20. A small limit may end a performance early. Each attempt can include the prompt, recent mixed audio, camera images, meters and action history. Use music you have permission to process this way. The key, microphone and local filesystem are never inputs to the model. The SSH worker receives tempo estimates and gestures. The local client sends selected clips and images to OpenAI with `store=False`.
- New sessions save the mixed WAV, camera stream, control inputs and decisions to `runs/radio/<session>`. The GPU saves poses and worker logs to `runs/radio/<job>`. Use `--replay runs/radio/<session>` locally to review a finished set. Local run directories are ignored by Git.

Try “Start B. Match it to A by ear. Blend to 60% B, scratch B once, then take us all the way to B.” The [two-deck control table](performance.md#the-17-controls) lists the physical inputs. This mode disables both Sync buttons. Its `matchB` command follows A with B. It also accepts cue, play, filter, pitch, jog, loop, echo and crossfader gestures. Manual pitch changes cancel the match. The current controller also accepts `matchA` for the opposite direction.

## How the system listens

**Astra 6.3** receives [audio and image inputs](https://developers.openai.com/api/docs/guides/audio-understanding) in successive Responses calls. Each decision is one validated gesture, a request to listen again, or an end signal. The local mixer keeps running during requests. At most one gesture can wait behind the one in progress. Requests are normally separated by at least five seconds. Astra receives audio clips and snapshots at decision times. The continuous audio stream runs locally. It never sends individual joint commands.

**The beat detector** receives separate, unblended cue audio from each record. It listens to five windows from the first minute, estimates tempo by consensus and selects a cue point. It then checks the audio behind each playhead about once per second. Eight bands of spectral onset features feed a trained temporal convolution network. A frequency search combines the predicted pulses with harmonic evidence, then refines the phase at recurring transients. This is a hybrid estimator. No filename, track BPM tag, reference tempo or supplied beat grid enters the detector.

**The tempo controller** estimates a pitch setting from the acoustic tempo ratio. Taku physically moves the slider using wrist RGB, joint feedback and the learned grasp and slide skills. A small network then applies temporary electronic speed corrections up to ±6% four times per second. It observes rate and phase errors, updates against fresh sound and coasts through brief ambiguous sections. Playback never jumps to another beat during matching. The slider supplies the base speed. Fine adjustment runs in software. Only fixed-tempo music within roughly 84–164 BPM and the physical ±10% pitch range is supported. Tempo changes affect key. Musical phrase alignment, downbeat identification and harmonic track selection remain open.

**The scratch actor** learns from whole-stroke rewards in a randomized wrist dynamics approximation. A cross-entropy search selects network parameters using bidirectional travel, direction order, a neutral finish and penalties for wasted motion. Inputs are measured yaw, velocity, cumulative travel, elapsed progress and gripper gap. The output controls signed wrist velocity. The runtime contains no alternating angle targets or scheduled reversal times. Duration is fixed at 32 control steps per stroke. Stroke count, reach and release phases, safety checks and slip return are still programmed. The learned motor head drives the arm. Measured platter displacement moves the audio cursor, including backward playback. The known panel addresses and bounded visual refinement from the [earlier controller](performance.md#what-is-learned) still apply.

**Real-time limits.** The mixer produces 48 kHz stereo in 50 ms blocks. The browser uses a short scheduling buffer. The physical simulation has 30 control steps per simulated second, with 16 PhysX substeps each. In this run the arm sent 598 updates over 62.95 seconds of wall time. Camera and arm latency can vary. A late block reached about 197 ms in this recording. This is an interactive simulator, and it cannot guarantee hard real-time deadlines.

## What happened in the released run

| Time | Observation |
| --- | --- |
| 2.00 s | Astra heard A, saw the board and requested Play B. |
| 7.00 s | The next request selected acoustic matching. The pitch goal was −6.26% and the physical slider reached −6.105%. |
| 13.15 and 18.15 s | Astra asked for another listen while the arm adjusted B. |
| 23.15 s | Astra requested the midpoint. The physical fader reached 51.0% B. |
| 28.15 and 35.90 s | Astra requested two scratches, then a full transition. Motion ran sequentially. |
| 47.80 and 50.05 s | A connection failed. The local audio and arm kept going. A fresh request returned the end signal. |
| 58.95 s | Taku finished the fifth move at 100% B. Four seconds of music followed. |

The two [Kevin MacLeod recordings](#music) were held out of training, then used for development and evaluation. The listener estimated 120.00 and 127.99 BPM. The reference test integrates the logged pitch and bend against the artist's published 120 and 128 BPM, assuming equal 36-second source cues and a common beat origin. During 25.25 seconds with the fader between 5% and 95%, the reconstructed running clocks differed by 1.24 ms at the median and 3.36 ms at maximum. The measurement covers transport phase. Individual drums and temporarily reversed samples can sound farther apart.

The [two-wheel trial](../benchmarks/listening/strokes/score.json) also passed two strokes on A and three on B. All 32 variations of these same tracks met the audio test thresholds. Those tests change start offsets, playback speed, noise and pitch placement. They use a simulated phase error and test the acoustic tempo estimator and correction network without running the arm. They do not show performance across unrelated music, musicians with changing tempo or unfamiliar DJ boards.

The archive includes all sensor inputs, views, the exact WAV, poses, measured results and hashes of successful model inputs. [Tests](../tests/test_listening.py) reconstruct those hashes from the recording. A previous attempt lost its local tail after a connection failure. The released client records each decision as it arrives, preserves active motion on a failed request and reduces long audio payloads for retries.

### A second pair exposed an offbeat

After the first release, we ran the five gestures with seed 402 using [“Realizer”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1900024) and [“Your Call”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1500010) by Kevin MacLeod (incompetech.com), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These tests used a manual sequence. The detector estimated 125.01 and 120.01 BPM, so this time Taku had to speed up B. During a weak passage in A, three overlapping audio windows favored an offbeat. Accepting the apparent jump moved the reference clocks 76.05 ms apart. Large jumps now require three consecutive consistent estimates with sufficient pulse strength. Weak beats during a breakdown no longer count toward that threshold.

In a new live run with the same reset and songs, the maximum offset was 4.58 ms and the median was 1.08 ms during 25.3 seconds of overlap. These are individual runs and their contact times differ. Compare the [first trace](../benchmarks/listening/disco/before) with the [retest](../benchmarks/listening/disco/after). To regrade either meter trace, call `reference(path, tempos=(125,120), cues=(36,24))` in [listening_benchmark.py](../experiments/isaac/listening_benchmark.py). The original Astra recording predates this change. No additional model calls were used for this test.

## Reproduce the checks

```sh
uv run pytest -q tests/test_listening.py
uv run python scripts/fetch_records.py
uv run python experiments/isaac/listening_benchmark.py --result runs/listening.json
```

To retrain, use the GPU environment. The script generates synthetic percussion features for 192,000 windows, optimizes the correction network through a randomized rate and phase model, and runs reward-based policy search for the wrist. The scratch validation recorded 4,096 successful simulated strokes in the training approximation. The physical trials above are the more demanding check.

```sh
export PYTHONPATH="$PWD/src"
python experiments/isaac/train_listening.py --out runs/listen/weights
```

The [three released NumPy checkpoints](../src/taku_live/checkpoints/performance) load on CPU. Use an experimental checkout to try replacements. To reconstruct the film in the GPU environment, render the archived poses and join the recorded audio. The edit uses the recorded arrival time of each control frame.

```sh
take=benchmarks/listening
python experiments/isaac/performance_film.py --input "$take" --out runs/listen/film --width 1600 --samples 2
python experiments/isaac/listening_edit.py --frames runs/listen/film --record "$take" --out runs/listen/silent.mp4
ffmpeg -i runs/listen/silent.mp4 -i "$take/master.wav" -c:v copy -c:a aac -b:a 256k -movflags +faststart runs/listen/set.mp4
```

## Music

[“Enter the Party”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1100240) and [“EDM Detection Mode”](https://incompetech.com/music/royalty-free/index.html?Search=Search&isrc=USUAN1500026) by Kevin MacLeod (incompetech.com) are licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The set uses excerpts, changes speed and pitch, scratches and blends the recordings. Include these credits with shared exports. [Spotify's developer policy](https://developer.spotify.com/policy) excludes mixing Spotify content and ingesting it into AI models. This project uses local audio files.
