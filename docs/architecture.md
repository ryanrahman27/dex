# How the workcell runs

This page covers the MuJoCo workcell. For the two-arm DJ system in Isaac Sim, see the [architecture and observation boundaries](../README.md#architecture).

The [reactive controller](reactive.md) pairs the two-camera picker with a learned withdrawal response and a placement actor that reads the tray from live RGB. A separate simulator fixture can move each tray. The fixture positions travel with dashboard snapshots, offline claims and replay traces. Only the rendered view reaches the actor. The orchestrator uses the same one-skill interface across backends.

The [adaptive pick actor](adaptive.md) reads two RGB views and proprioception. Its learned recurrent selector has no elapsed-time input. In this configuration, placement continues to use the direct policy. The orchestrator can issue the same pick and place requests across both backends.

With [direct control](direct.md), the learned actor writes eight actuator targets and handles its own stop decision. The runtime clips and rate-limits commands. A skill has a single `policy` phase, so there is no Cartesian goal in its trace. The trace records the visual memory gate and stop score under `servo`. Physical state in this file is for replay and evaluation only.

The [continuous RGB backend](servo.md) renders a fresh low-resolution image on each policy tick. A separate process generates dashboard previews, so expensive scene rendering does not queue robot commands.

This diagram describes the original state-assisted path. [Vision mode](vision.md) replaces the scene observations with RGB, removes contact and location labels from dispatch and planning, and grades saved completion claims offline.

The split between deciding and acting is the core experiment. A person, desktop agent or API planner chooses *what to move next*. The runtime owns exactly one active skill. The learned policy adjusts motion from measured state. Only the controller writes actuator commands.

```mermaid
flowchart LR
    User[Goal or correction] --> Agent[Desktop agent or human]
    Agent --> UI[Browser dashboard]
    UI -->|one request or mission| O[Controller selection]
    O -->|goal and observation| A[OpenAI Responses API]
    A -->|one proposed action| O
    O -->|validated skill| R[Skill runtime]
    S[Scripted evaluation] --> R
    R --> P[Pick or place policy]
    P --> IK[Bounded IK references]
    IK --> M[MuJoCo 4]
    M -->|proprioception and contacts| P
    M -->|physical validation| R
    M -->|camera snapshot| UI
    R -->|state and events| UI
    R -->|measured results| O
    R --> Log[Episode trace]
    Log --> Replay[Video replay]
```

## Physical model

The [scene builder](../src/taku_live/scene.py) parses the verified upstream MJCF and applies documented changes in memory. It keeps the right arm's seven joints and two finger slides. The rear finger actuator drives the front finger through the upstream coupling. All other joints are fixed for the tabletop experiment. The dynamic arm has gravity compensation, proportional gains of 650 on the proximal four joints and 220 on the wrist, with upstream force limits. See [model provenance](../THIRD_PARTY_NOTICES.md).

World coordinates use meters, +X forward from the base, +Y toward the robot's left and +Z up. Blue, green and red are 42 mm cubes with mass 45 g. A seed permutes the three initial rows and jitters both horizontal coordinates by up to 6 mm. The worktop is at 650 mm. Each tray has a floor 4 mm above the worktop and raised walls. The two slots are 56 mm apart. The tray on the robot's left is teal.

At reset the right arm starts at a solved hover pose and the blocks settle for 180 ms. A separate scratch state is used for inverse kinematics. Live object poses are never assigned by the policies. The perturbation harness applies a labeled initial velocity to an ungrasped block. Video replay sets measured joint coordinates only on a separate render model.

## Clocks and state ownership

| Component | Cadence | Responsibility |
| --- | ---: | --- |
| MuJoCo | 1,000 Hz | Contact dynamics with the upstream implicitfast integrator |
| Reference controller | 100 Hz | Clamp joint range and change in reference, integrate ten steps |
| Policy | 25 Hz | Read task state, update Cartesian goal and jaw reference |
| Trace | 25 Hz | Record measured state and sampled commands |
| Camera renderer | Up to 20 Hz | Render requested views from copied state on the main thread |
| Browser | About 8 state reads/s | Show progress and terminal events, fetch the newest JPEG separately |

The local server uses a monotonic clock to pace physics. Evaluation runs faster than wall time. These are nominal rates. HTTP requests and rendering can arrive late. The simulation thread does not wait for a desktop decision. A short lock serializes dispatch, cancel and physics ticks. Small policy inference and trace writes are synchronous. Rendering uses a separate MuJoCo data instance. Each camera retains only the newest image.

## From skill to contact

The controller estimates a tip center 159 mm along negative local Z from the upstream end-effector site. A fixed wrist orientation aligns the jaw axis with world Y. Given a target, it uses a damped least-squares solve on a six-row geometric Jacobian for up to 100 iterations. The rotational rows are weighted by 0.22. Nonconvergence fails the action. Joint targets stay inside model limits. Normal updates change each arm reference by at most 0.024 rad and the jaw reference by 1.7 mm per control tick. A hold immediately reanchors arm targets to the measured posture and retains the last gripper command.

Both policies progress through clear, align, lower, grip, lift and verify. Clear raises the fingers before moving laterally. The controller limits desired tip lead to 25 mm per axis, descent speed to 115 mm/s, and lateral error before lowering or closing to 3 mm. This protects against edge contact from unequal joint tracking lag. See [the feedback law](training.md) for the learned part.

| Skill | Requires | Physical evidence at completion |
| --- | --- | --- |
| Pick | Free gripper, settled block on a known support and inside the tested workspace | Both fingers touch the target and the center is above 715 mm after lifting and a verification dwell |
| Place | Two-sided contact with one block and an unoccupied destination slot | Fingers clear, speed below 25 mm/s, rotated box extents inside the walls and lower face within 2 mm of tray support |

The held indicator means both fingers currently contact a block. It can change during closure or after a slip. The separate success check also requires height for a pick. Each policy times out after nine simulated seconds. A target moving more than 18 mm before closure triggers `TARGET_MOVED`. A failure stops dispatch and holds. A caller can inspect the new state and issue a new action. There is no hidden automatic retry.

## Local API

Run `uv run taku serve`. The server binds to 127.0.0.1 and checks the Host header, browser origin and a custom header on writes. These are local browser protections. Any local process can send requests. Do not make this a public service.

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/state` | Revision, availability, active execution, measured locations, controller and last 16 events |
| POST | `/controller` | Select manual, openai or skydive with the current controller generation |
| POST | `/mission` | Start or replace a natural-language task on an API-enabled server |
| POST | `/mission/stop` | Invalidate pending decisions and cancel an active API skill |
| GET | `/skills` | Registered skills, target names, arm, timeout and backend |
| GET | `/camera/overview`, `/camera/table`, `/camera/wrist`, `/camera/overhead` | JPEG with simulation time, or 204 during warmup |
| POST | `/skills` | 202 with an execution ID after admission |
| POST | `/cancel/{execution_id}` | Canceled event after switching to hold |
| POST | `/perturb/{object}` | External disturbance, available only with `--developer` |

Write requests require the `X-Taku: dashboard` header. See [mission ownership and request examples](openai.md#local-mission-api). Direct skill dispatch is available in manual and desktop modes. Read the revision immediately before issuing a command. For instance, on a new manual server the first request can use this JSON body.

```json
{
  "request_id": "session1-pick1",
  "expected_scene_revision": 0,
  "skill": "pick",
  "target": "blue"
}
```

For a placement use `place` and `left` or `right`. The gripper identifies the held block. Dispatch returns a receipt. Match the execution ID in subsequent events and wait for `SUCCEEDED`, `FAILED` or `CANCELED`. A 409 indicates a rejected request such as a stale revision, conflicting ID, busy runtime, failed precondition or full bin. A 422 indicates an invalid body. A duplicate within the last 2,048 unique requests returns the original admission decision. It never starts a second motion. The revision advances at admission, termination and explicit interference. Natural movement is observed continuously.

## Trace and replay

A dashboard or demo run creates a new directory. Keep the three source files together.

- `episode.json` records the scene seed, engine, observation mode, parameters, joint and actuator order, and body-relative camera calibration.
- `events.jsonl` contains admission and terminal events with simulation time and monotonic nanoseconds. Cancellation includes the request timestamp.
- `frames.jsonl` samples measured positions, velocities, estimated tip center, grip state, active phase, Cartesian command, desired joints, bounded references and applied controls. Samples are at 25 Hz and omit intervening 100 Hz control updates.

Use `uv run taku replay runs/first --camera table`. Replay renders sampled state at simulation speed, including decisions made while stationary. It does not rerun the policy or capture the user's screen. Reproduce dynamics separately with a seeded demo and the same package versions. Stop long sessions when idle to avoid an ever-growing local trace.
