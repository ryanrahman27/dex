# Instrument bench

Taku tunes a dial, moves a fader and mates a cable plug using one shared set of motion primitives in MuJoCo 4.0.1. Each command can revisit a control. A sequence runs in one world, so a later action can spoil an earlier one.

## Try it

After the [standard setup](../README.md#run-it), start the local dashboard.

```sh
uv run --locked taku instrument --serve --port 8015
```

Open [Contact Lab](http://127.0.0.1:8015). **Sweep** reverses direction on the same dial. **Cycle** disconnects, retunes and reconnects the cable. **Recover** adds sensor corruption and physical disturbances. Try different scene seeds and both transfer fixtures. Each run resets once before its first observation.

```sh
uv run --locked taku instrument --profile oxide --seed 42 --stress \
  --sequence "fader 80, dial 28, plug in"
uv run --locked taku instrument --profile carbon --seed 17 \
  --sequence "dial 8, dial 92, plug in, fader 65, plug out, dial 35, plug in" \
  --video runs/instrument.mp4
```

To plan from language, start a separate loopback server. Supply the API key in the terminal when prompted or via the process environment.

```sh
uv run --locked taku instrument --serve --port 8016 --controller openai --model gpt-6.3-astra
```

Open [the language dashboard](http://127.0.0.1:8016). A nonempty instruction makes one paid Responses API request with the instruction and initial RGB image. A blank instruction runs the local sequence. The model proposes up to twelve ordered setpoints. The local parser rejects unknown controls, out-of-range values and intermediate plug states. No API call is needed inside the motor loop.

> Connect the lead, bring the fader to 25, then sweep the knob from 10 to 90. Disconnect, turn it back to 35 and reconnect.

## What actually moves

- The crank turns a passive hinge through a free-spinning handle. The yellow cap orbits the pink hub. The dial spans 220 degrees from 0 to 100. For a large turn, the controller subdivides the arc while maintaining grip.
- The fader has a passive prismatic joint. The green cap and the violet reference define the travel axis in the image. The policy estimates displacement along that axis, including on an angled track. Travel is 104 mm.
- The free six-degree-of-freedom plug has a keyed rectangular blade and a short trailing cable with six ball joints. The far end is loose. The gripper slides the plug on a deck, aligns it, then advances into a physical port with a roof, sill, lead-ins, side walls and stop. The cable can be pulled out and reinserted. This is a rigid connector on a flexible lead. It does not simulate inserting a bare wire, electrical continuity, a locking latch or routing a cable around obstacles.

Only the robot has actuators. The stress harness moves the receiving socket laterally and applies brief forces to the controls. It never attaches the gripper to a part. Setup randomizes poses. During manipulation the free plug, cable, wheel and fader respond to dynamics and contact.

## Control interface

[Policy.control](../src/taku_live/instrument.py) takes a single `Stroke`, a carried reference and 15 proprioceptive scalars. The scalars are seven joint angles, seven joint velocities and jaw opening divided by 66 mm. It returns the next reference and eight commands for the arm and jaw. It emits a new command every 40 ms. The bounded reference controller runs at 100 Hz with 1 kHz physics.

| Primitive | Contract | Motor head |
| --- | --- | --- |
| `reach`, `park` | Move in free space at clearance height | Transit |
| `lower`, `withdraw` | Enter or leave the contact region | Vertical |
| `pinch`, `open` | Hold a waypoint and request jaw aperture | Vertical |
| `translate`, `back_out` | Carry a grip along a line, including reversing out of a jam | Transport |
| `arc` | Follow a radius about a visible pivot at fixed height | Transport |
| `advance` | Feed the blade into a narrow opening at reduced speed | Insertion |

A primitive is parameterized by an endpoint in metres, jaw half-width, and for arcs a pivot and terminal angle. A caller can reuse a stroke independently of the three instrument recipes.

```python
from taku_live.instrument import Policy, Stroke
import numpy as np

net = Policy()
stroke = Stroke("translate", np.array([0.22, -0.19, 0.694]), 0.004)
# Within the simulation tick, carry ref between calls and start with ref = None.
# ref, eight_actuator_targets = net.control(stroke, ref, encoder_vector)
```

The recipes compile camera measurements into strokes. The transition rules, approach geometry, collision clearances, speed limits and retry logic are hand-written. The learned components are the RGB classifier, projection, shared motor heads, arm encoder and joint decoder, plus reward-optimized contact parameters. The visual network is a small pointwise classifier with geometric postprocessing. The system assumes known colored markers, two cyan calibration marks and an approximately fixed viewing direction. It cannot identify arbitrary unmarked mechanisms.

RGB is sampled for initial localization, during reach, during plug transport, and after releasing and clearing the work area. During occlusion the policy uses its last visual estimate and fresh encoders. It detects missed grasps and slips from aperture. There is no force sensor or hidden joint-state feed from the instrument to the controller. The simulator records contact, angular residuals and insertion depth for grading only.

Each target allows two corrective attempts. The fader compensation tapers over the last five scale units. For the cable, the first recovery backs out and offsets the approach. On the last attempt, the measured distance between the red and blue markers distinguishes a shallow wedge from a deeper insertion. For a shallow wedge the robot grips more firmly, backs out, raises its reference by 2 mm and sweeps 10 mm to each side to straighten the housing. A deeper insertion keeps the straight withdrawal.

## Reproduce training

Run from the repository root with working OpenGL. The six scene markers are labeled using segmentation IDs only during dataset collection. Three workers render 512 independent scenes each. The camera trainer reserves every tenth image for validation. The Torch environment is used only for training the classifier. Deployment loads numeric tensors with NumPy.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
uv run --locked python scripts/collect_instrument.py
uv run --no-project --python 3.12 --with torch==2.7.1+cu128 --with numpy \
  --extra-index-url https://download.pytorch.org/whl/cu128 python scripts/train_instrument.py
uv run --locked python scripts/refine_instrument.py
```

The classifier uses 1,415,168 sampled pixels and a 3 → 24 → 8 network. A fitted projection uses the two calibration marks and the known inlay heights. Four linear servo heads are distilled from 192,000 randomized Cartesian control examples. The joint encoder and decoder come from the existing [stacking controller](../src/taku_live/hanoi.py).

Cross-entropy policy search tunes two grip heights, two jaw settings, arc and linear compensation, insertion overtravel and lateral trim. Three generations each score eight candidates on six randomized scenes and three tasks. Four finalists are ranked on six fresh scenes, for 504 scored rollouts in total. Candidate comparisons use common seeds. The return rewards physical success and penalizes positioning error, poor alignment and interrupted motions. This is derivative-free policy search with a scripted task decomposition. Hardware and rendering differences can affect fitting and contacts.

## Transfer protocol

Training fixtures are graphite, ivory and marine. Dial radii span 39–45 mm, rails are horizontal and port side clearances are 3–4 mm. The two transfer profiles use a 46 mm or 38 mm crank, a rail tilted 10–17 degrees in either direction and 2.5 mm or 2 mm of clearance per side. Development tests used those profiles too. The release evaluation uses fresh seeds, so the evidence concerns new draws from these fixture families.

Each reset shuffles the dial and cable lanes and varies the station positions, initial settings, plug yaw and offset, inertia, mass, friction, damping, surface colors, illumination, camera position and field of view. The plug starts within 26 mm laterally of the socket and up to 0.12 radians off axis. The disturbance profile adds 8-level pixel noise, 34-row image dropouts on 24% of captures, encoder noise and a 10 ms command delay every ninth tick. During the first attempt, the socket translates 7 mm during transport, or the control receives a brief external force as the fingers open. Subsequent attempts see the displaced state.

The [independent scorer](../src/taku_live/instrument_trials.py) requires a settled dial or fader within two scale units, equivalent to 4.4 degrees or 2.08 mm. Insertion requires a stable housing, blade depth from 24 to 30.5 mm, lateral and vertical alignment and acceptable orientation. Extraction requires the blade tip to clear the mouth by 25 mm. Every requested intermediate state must pass, and the final values are graded again. Already-satisfied targets can skip motion. First-pass counts include those skips. A failed mission stays in the denominator even if later operations were never attempted.

## Run the benchmark

The following commands evaluate the checkpoint shipped with this repository. Add `--weights runs/instrument-refined/skills.npz` to evaluate a retrained policy. Adjust worker count to fit memory. A worker with rendering enabled can use around 1.7 GB.

```sh
uv run --locked python scripts/benchmark_instrument.py --count 64 --seed 550000 --out runs/nominal.json
uv run --locked python scripts/benchmark_instrument.py --count 64 --seed 570000 --stress --out runs/stress.json
uv run --locked python scripts/benchmark_instrument.py --count 32 --seed 590000 --stress --cycle --out runs/cycle.json
```

The first three requested operations are a random permutation of tuning, sliding and connecting. The cycle then extracts the plug, retunes the dial and reconnects. All reports include the checkpoint digest. See the [comparison and raw logs](../benchmarks/README.md#instrument-bench). The [film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/instrument.mp4) follows a separate fixed sequence on seed 42 at 2× playback. Its numeric overlay is simulator telemetry for viewers.
