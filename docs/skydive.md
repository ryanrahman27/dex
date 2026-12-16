# Operating Taku with Skydive

For the [direct joint controller](direct.md), launch `uv run taku serve --direct --controller skydive`. Hand off between completed skills at the standard posture. Mid-motion restarts and picking objects back out of bins are outside this policy's training distribution.

Use `uv run taku serve --servo --controller skydive` for [continuous visual control](servo.md). The **Policy RGB** tab shows the local controller's camera. Switching controllers preserves this backend.

For a camera-based experiment run `uv run taku serve --vision --controller skydive` or switch from an API session already launched with `--vision`. The dashboard shows **RGB · MLP** and the same targets throughout the task. Inspect the table and wrist views after each skill. The visual dashboard hides the block-location labels and grasp identity described in the baseline instructions below. [Read the vision protocol](vision.md).

The agent sees the dashboard on the desktop and can click the same controls a human uses. This mode requires no API key. Check [OpenAI's setup and eligibility guide](https://help.openai.com/en/articles/20001745-using-skydive-on-your-mac) and [the launch description](https://openai.com/index/meet-skydive/) for current availability. At publication the documented client requires macOS 26 or newer and an eligible account.

## Switch from an API mission

In the live dashboard choose **Controller → Skydive**. The server cancels any active skill, holds the current arm position and jaw command, discards late API actions and leaves the physical scene intact. Check the actual gripper and object indicators. Then start Skydive separately and tell it what remains. Example for a handoff during transport, “You are holding the green block. Place it in the teal bin, then move red to amber.”

If Skydive becomes available on Windows with the same desktop controls, use this same switch. The menu selects the local control surface and does not detect account or operating-system support. To switch back in an API-enabled session, stop the desktop agent, select **OpenAI API**, and submit a fresh goal. No policy conversion or retraining is involved.

## Before the first mission

1. On the Mac, follow the repository setup and run `uv run taku serve --controller skydive --seed 42`. Keep the terminal open. Leave developer tools hidden.
2. Open [the workcell](http://127.0.0.1:8000) in a browser. Check **Connected**, advancing simulation time, a live frame, **Learned · CEM**, and **Empty**. Keep the skill panel visible. The service binds only to loopback.
3. If physics runs on a separate machine with an existing trusted SSH connection, forward the loopback port from the Mac using `ssh -N -L 8000:127.0.0.1:8000 user@simulation-host`. Keep the local and remote port the same for the host check. Never expose the service directly to the network.
4. In ChatGPT for Mac, start Skydive using the official setup flow. Review screen and input permissions. Keep unrelated or sensitive windows out of view. Give Skydive the instructions below.

> Work only in the visible Taku Live dashboard. Pick one block at a time and place it in the requested bin. Left means teal and right means amber from the robot's perspective. After Execute skill, wait for a terminal result and check the gripper and block location. If a target moved, check its location and retry once if the block is on the table and the gripper is empty. If I change the goal, cancel the active motion if appropriate, check what is still held, and continue toward the revised destination. Never reset the scene. Stop and tell me if you cannot complete the goal.

Then issue the mission separately.

> Put the blue and green blocks in the left bin and the red block in the right bin.

Use the color and text labels. Facing the robot reverses screen left and right. A bin holds at most two blocks. The desktop agent chooses the order. The skill service receives only the current action and target.

## Corrections

Try one block first. Ask for blue in teal, then say “Actually, put blue in amber” during transport. If the gripper still holds blue, direct the next place to amber. If the robot already released blue, let it settle before picking it again. Canceling holds the measured arm position and last jaw command. Contact physics continue, so a partially completed grasp can slip. Inspect the updated state before resuming.

Stopping the desktop session does not cancel an already accepted local action. Use **Cancel & hold** for an immediate local interruption. Closing a browser tab leaves the server running.

## Assess the integration

Run a new server per episode with a new output folder. Record mission text, seed, checkpoint, interaction mode, actual correction time, human skill dispatches and final locations. An intervention to rescue a failed task is different from a request to change its goal. Save the timeline and render the simulation trace using `uv run taku replay <folder>`. A simulation replay alone cannot establish who made the decisions.

Score each mission on all three final locations, the absence of a held object and zero human skill clicks. Repeat for both assignments. Report all failures, calls, retries, task duration and any screen recording consent separately. The bundled benchmarks measure scripted execution only.

For a controlled disturbance run `uv run taku serve --developer` in a separate experiment. The operator can expand **Developer tools** and nudge a table block early in a pick. The event log labels the impulse. Report whether the agent responded to motion on screen or waited for the failure event. The automated recovery benchmark uses the event.
