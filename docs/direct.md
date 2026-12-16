# Direct joint control from RGB and proprioception

The planner asks for one skill, such as `pick blue` or `place left`. The [local policy](../src/taku_live/neural.py) controls the arm, fingers and end of the skill. It emits one command per frame. Closing, lifting, opening and returning to the starting posture are learned from demonstrations and refined with simulation rewards.

## Run a sort

Complete [setup](../README.md#run-it) first. Inference uses the packaged NumPy weights and a local OpenGL renderer.

```sh
uv run taku demo --direct --seed 42
uv run taku serve --direct --port 8005
```

Open [the dashboard](http://127.0.0.1:8005). Look for **RGB → JOINTS**. Choose **Policy RGB**, pick blue, and wait for **Succeeded**. Place it in the left tray. **Frames read** counts forward passes and **Policy time** is the latest measured inference time. It excludes rendering and communication.

To use another controller, run one of these commands on an available port.

```sh
uv run taku serve --direct --controller openai --model gpt-6.3-astra --port 8002
uv run taku serve --direct --controller skydive --port 8002
```

The [API planner](openai.md) sees a table image, goal, declared destinations, skill choices and recent results between decisions. The [desktop mode](skydive.md) exposes the same controls for a person or desktop agent. Switching owners preserves the scene. Hand off between completed skills. The planner's **Reported done** is a claim that can be [graded offline](vision.md). The included tests use a simulated planner and make no paid calls.

## Observation and action

| Component | What happens once every 40 ms of simulation |
| --- | --- |
| Sensor | Render one 128 × 128 RGB frame. Read seven joint angles, seven angular velocities and finger separation. |
| Encoder | A learned 3 × 3 convolution, leaky ReLU and 1 × 1 convolution yield spatial attention for the colors, trays and background. |
| Goal | A requested color selects a spatial readout for picking. For placing, a requested tray selects a learned slot readout over an 8 × 8 pooled feature grid. Tray geometry is fixed. |
| Memory | A learned gate uses the joint readings and elapsed skill time to blend the current two-number visual estimate with the previous estimate. Memory resets for each new skill. |
| Motor policy | One of two learned heads combines this state with Gaussian time features and proprioceptive feedback. It predicts seven absolute joint targets in radians, one finger actuator reference in meters and a scalar stop score. |
| Runtime | A stop score above 0.5 ends execution. Otherwise the 100 Hz low-level controller clips and rate-limits the latest command. Physics advances at 1 kHz. |

The next action is recomputed after four low-level ticks. There is no queued action chunk. Hardware and rendering determine the wall-clock rate. This experiment does not establish a latency advantage over other policy families.

The deployed actor has no world handle. The [sensor adapter](../src/taku_live/sensors.py) reads only arm encoders and finger width in addition to the camera. The simulator computes its common home pose at initialization. During a direct skill there is no inverse kinematics, Cartesian waypoint plan or hand-coded sequence of motion phases. [Boundary tests](../tests/test_direct.py) disable these paths and simulator pose, grasp and contact lookups during a physical pick and place.

The runtime checks initial visibility, pickup bounds, apparent tray capacity and finger width. Five missed frames stop a skill. Other guards reject nonfinite outputs and end execution at the 109-frame horizon. A finger-width check can reject a claimed success. It cannot verify the held object's identity or where a released object landed. The recorder saves privileged state separately for replay and evaluation.

## Training

Use Python 3.12 with the locked project dependencies. Only the training pass needs PyTorch. The following paths keep local weights separate from the released checkpoint.

```sh
uv run python scripts/bootstrap_direct.py --out runs/clone/direct.npz
uv run --with torch==2.7.1 python scripts/train_direct.py --prior runs/clone/direct.npz --out runs/direct --seed 141 --updates 8 --scenes 2
uv run taku demo --direct --checkpoints runs/direct --seed 42
```

On Ubuntu, limiting concurrent CPU libraries can improve renderer throughput. The published run used `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=4`, a laptop RTX 4060, PyTorch 2.7.1 with CUDA 12.8 and MuJoCo 4.0.1. CUDA accelerates gradient computation. Simulation and the exported actor run on the CPU. Rendering and floating-point arithmetic can vary by platform.

1. **Demonstrations.** [Fit the prior](../scripts/bootstrap_direct.py) from 96 synthetic pick trajectories and four slot trajectories generated with inverse kinematics. The teacher labels the jaw and stop time. Ridge regression fits a radial basis motor head over elapsed time and polynomial functions of the visual estimate. Perturbed encoder readings teach feedback. Time annotations initialize the memory gate. The [earlier CNN](servo.md#retrain-the-encoder) initializes vision, and 160 rendered scenes teach tray occupancy.
2. **Collect rollouts.** [The trainer](../scripts/train_direct.py) samples joint, gripper and stop outputs with independent Gaussian noise. Each scene tries two pick–place pairs in one tray. Half the intended pick trials get a sideways velocity perturbation at 0.4 s. A failed skill ends that scene. The actor receives the same image and sensor inputs as at deployment.
3. **Assign credit.** A separate value network sees privileged relative positions, contacts, grasp, lift, time and skill. Each reward includes a change in reaching, lifting or placing progress and a 0.003 step cost. The terminal reward is +3 for a verified lift or settled placement and −3 for failure. The trainer computes discounted returns with a factor of 0.985 and subtracts the pre-update value estimate. It fits the critic to sampled returns, then takes one on-policy gradient step with the normalized advantages and Gaussian log probabilities. The critic is discarded for inference.
4. **Check the export.** Backpropagation through the unrolled visual memory reaches the CNN, visual readouts, memory, feedback and motor heads. The supervised full-tray flag is a guard outside the action loss. The trainer compares the PyTorch mean actions with the NumPy rollout and aborts on a discrepancy above 0.0002. [The training log](../benchmarks/direct-training.json) records 64 skill attempts, 6,582 frames and a maximum difference under 0.000001. It includes the sampled seeds and gradient norms for each update.

## Evaluate and interpret

```sh
uv run taku evaluate --direct --seed 23000 --count 3 --out runs/direct-final-comparison.json
uv run taku evaluate --direct --checkpoints runs/clone --seed 23000 --count 3 --out runs/direct-prior-comparison.json
uv run taku evaluate --servo --seed 23000 --count 3 --out runs/direct-servo-comparison.json
uv run python scripts/benchmark_direct.py --seed 24000 --count 10
```

[Side-by-side scores and trial records](../benchmarks/README.md#direct-joint-control) cover the same task assignments before and after fine-tuning. The final command pushes blue 0.4 seconds into a reach. It runs each scene twice, once with fresh images and once replaying the last pre-push frame while proprioception stays live. The grader requires the correct block to be physically held and lifted after a short dwell.

**Limits.** The learned heads depend strongly on elapsed time. In the [recorded seed 42 run](media/direct-seed42.mp4) every skill used 103 frames including its stop decision. The gate gives new images much less influence as the fingers occlude the target. A successful early correction does not establish late recovery or adaptive grasp duration. The current training set assumes one workcell, a home posture between skills, three colored cubes and two fixed trays with two slots each. Picking out of trays, resuming an interrupted reach and changing camera geometry need separate training and tests.
