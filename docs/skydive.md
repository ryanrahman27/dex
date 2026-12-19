# Operating Dex with Skydive

## Direct a live DJ set

For the featured 2:07 set, use the [short-intro launch command](../README.md#direct-a-set-from-the-desktop) and [verbatim prompt](../benchmarks/skydive/prompt.txt). That command selects port 8796. The general setup below uses the default port 8794.

Skydive can take a typed request in the ChatGPT desktop app for Windows or Mac. Check [OpenAI’s setup guide](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows) for availability, permissions and usage limits. Start Skydive separately and keep the browser visible. Close unrelated private windows before sharing your screen.

1. Set up the [Isaac worker and client](../README.md#prepare-the-gpu-host). Verify SSH access to the GPU host. In the commands below, replace `my-gpu` with your SSH alias.
2. On the client run `uv run --locked python -m dex.console_live --skydive --vm my-gpu`. For local Isaac on Linux replace `--vm my-gpu` with `--isaac-python .venv-isaac/bin/python`.
3. Open [the listening room](http://127.0.0.1:8794). Check for **Direct the set**, **Start the set** and the gesture buttons. A chapter list means you opened the replay.
4. Start Skydive from the ChatGPT sidebar and type a goal there. Stay present to supervise the set. Here is one example.

> Work only in the visible Dex dashboard. Start the set and mix A into B. Keep the vocals apart, use a smooth blend and trade the bass with both hands near halfway. Choose the timing from the live deck meters, intro estimate and camera views. Click one enabled gesture at a time, wait for Ready and check the result before your next move. Finish on B alone with its loop off, then click Finish set. Stop and report any failure.

The command defaults to two synthesized practice tracks. For the original edits append `--reference-pair "/path/to/A.mp3" "/path/to/B.mp3"` in the [documented track order](../README.md#use-the-original-recordings). For another pair use `--tracks A B` and optionally `--intro-cue SECONDS`. The audio files stay on the client. The desktop path makes no Astra API calls. GPU rental and Skydive usage still apply.

### Bring in the opening vocal sooner

For the matching radio edits, `--short-intro` skips the remaining 24 seconds of added drums. The cued bar still starts on the same kick. Keep B’s opening bar looped until A is out, then release it so the first vocal can enter a few beats later. Timing depends on the arm and the point in the bar when the button moves. The short cue leaves little time to blend if B plays without the loop.

```sh
uv run --locked python -m dex.console_live --skydive --vm my-gpu --reference-pair "/music/I Adore You.mp3" "/music/Move.mp3" --short-intro
```

Add this to your goal if you want to keep the first vocal clear.

> Loop B before pressing Play B. Keep that loop through the bass swap and the full blend. As soon as the fader reaches B and the hands are free, release B’s loop once and let the opening play.

### What each side does

Skydive sees the dashboard and clicks the same buttons you can click. Dex does not send an audio stream or a list of future moves to Skydive. The local headphone listener estimates beat alignment and intro time from audio. The display also shows mixer readings, an overview and wrist images. The arm policies and physical servo loops run on the GPU host. They continue between desktop decisions. Desktop response time varies and there is no guarantee that one prompt will complete a set.

- **Match B** becomes available once Dex hears both decks. **Swap bass** needs a cut on B, a match and a halfway blend. The menu uses completed requests and recent audio. Check the actual fader and filter readings after each motion.
- **Toggle loop B** changes the loop state. Check the B label before clicking it. The intro time is an estimate, not a vocal detector.
- Each offer accepts one click. The panel locks during motion. An expired choice requires another click. **Finish set** leaves the controls alone and records 36 more seconds for a cued intro, including the demo pairs, or 12 seconds otherwise. An episode is limited to 18 gestures and five minutes of audio.
- **Stop** ends the Dex session. Stopping Skydive alone leaves the local audio loop and any accepted gesture running.

The client saves `runs/radio/SESSION/report.json`, `timeline.jsonl` and `master.wav`. Use the report’s `job` to [retrieve and audit the GPU trace](../README.md#collect-a-new-take). The report labels the source as `dashboard` and the operator as `unverified`. A click log records what happened. To attribute the decisions, keep a separate record of the typed prompt, the desktop session and any manual intervention.

### Check the interface without a GPU

Run `uv run --locked python -m dex.console_live --skydive` and open [the chapter player](http://127.0.0.1:8794). It plays the recorded Skydive performance with the public practice soundtrack. Playback does not control a robot. The [earlier Astra recording](../README.md#earlier-astra-demo) has separate replay instructions.

```sh
uv run --locked pytest -q tests/test_skydive_dj.py
uv run --locked --with playwright python -m scripts.dj_browser_smoke
```

The browser test requires Google Chrome. It seeks within the film, then clicks the live controls against recorded instrument readings and checks the saved session. These tests do not launch Skydive or measure agent performance.

## Operate the MuJoCo workcell

For the [direct joint controller](direct.md), launch `uv run dex serve --direct --controller skydive`. Hand off between completed skills at the standard posture. Mid-motion restarts and picking objects back out of bins are outside this policy's training distribution.

Use `uv run dex serve --servo --controller skydive` for [continuous visual control](servo.md). The **Policy RGB** tab shows the local controller's camera. Switching controllers preserves this backend.

For a camera-based experiment run `uv run dex serve --vision --controller skydive` or switch from an API session already launched with `--vision`. The dashboard shows **RGB · MLP** and the same targets throughout the task. Inspect the table and wrist views after each skill. The visual dashboard hides the block-location labels and grasp identity described in the baseline instructions below. [Read the vision protocol](vision.md).

This mode also uses the desktop controls and requires no API key.

## Switch from an API mission

In the live dashboard choose **Controller → Skydive**. The server cancels any active skill, holds the current arm position and jaw command, discards late API actions and leaves the physical scene intact. Check the actual gripper and object indicators. Then start Skydive separately and tell it what remains. Example for a handoff during transport, “You are holding the green block. Place it in the teal bin, then move red to amber.”

The menu selects the local control surface and does not detect account or operating-system support. To switch back in an API-enabled session, stop the desktop agent, select **OpenAI API**, and submit a fresh goal. No policy conversion or retraining is involved.

## Before the first mission

1. On your computer, follow the repository setup and run `uv run dex serve --controller skydive --seed 42`. Keep the terminal open. Leave developer tools hidden.
2. Open [the workcell](http://127.0.0.1:8000) in a browser. Check **Connected**, advancing simulation time, a live frame, **Learned · CEM**, and **Empty**. Keep the skill panel visible. The service binds only to loopback.
3. If physics runs on a separate machine with an existing trusted SSH connection, forward the loopback port from the client using `ssh -N -L 8000:127.0.0.1:8000 user@simulation-host`. Keep the local and remote port the same for the host check. Never expose the service directly to the network.
4. In the ChatGPT desktop app, start Skydive using the official setup flow. Review screen and input permissions. Keep unrelated or sensitive windows out of view. Give Skydive the instructions below.

> Work only in the visible Dex dashboard. Pick one block at a time and place it in the requested bin. Left means teal and right means amber from the robot's perspective. After Execute skill, wait for a terminal result and check the gripper and block location. If a target moved, check its location and retry once if the block is on the table and the gripper is empty. If I change the goal, cancel the active motion if appropriate, check what is still held, and continue toward the revised destination. Never reset the scene. Stop and tell me if you cannot complete the goal.

Then issue the mission separately.

> Put the blue and green blocks in the left bin and the red block in the right bin.

Use the color and text labels. Facing the robot reverses screen left and right. A bin holds at most two blocks. The desktop agent chooses the order. The skill service receives only the current action and target.

## Corrections

Try one block first. Ask for blue in teal, then say “Actually, put blue in amber” during transport. If the gripper still holds blue, direct the next place to amber. If the robot already released blue, let it settle before picking it again. Canceling holds the measured arm position and last jaw command. Contact physics continue, so a partially completed grasp can slip. Inspect the updated state before resuming.

Stopping the desktop session does not cancel an already accepted local action. Use **Cancel & hold** for an immediate local interruption. Closing a browser tab leaves the server running.

## Assess the integration

Run a new server per episode with a new output folder. Record mission text, seed, checkpoint, interaction mode, actual correction time, human skill dispatches and final locations. An intervention to rescue a failed task is different from a request to change its goal. Save the timeline and render the simulation trace using `uv run dex replay <folder>`. A simulation replay alone cannot establish who made the decisions.

Score each mission on all three final locations, the absence of a held object and zero human skill clicks. Repeat for both assignments. Report all failures, calls, retries, task duration and any screen recording consent separately. The bundled benchmarks measure scripted execution only.

For a controlled disturbance run `uv run dex serve --developer` in a separate experiment. The operator can expand **Developer tools** and nudge a table block early in a pick. The event log labels the impulse. Report whether the agent responded to motion on screen or waited for the failure event. The automated recovery benchmark uses the event.
