# Studio 03 · Assembly workshop

[Watch the 2× film](https://github.com/ryanrahman27/taku-live/raw/refs/heads/main/docs/media/workshop.mp4) · [Film audit](../benchmarks/workshop/film.json) · [Release log](../benchmarks/workshop/release.json) · [Weights](../src/taku_live/checkpoints/workshop/skills.npz)

A Taku robot opens a parts drawer, retrieves three switches for a miniature audio console, inserts their stems into open sockets, closes the drawer and presses a spring-loaded test button. A repair starts with misplaced parts and uses the drawer as temporary storage. The simulated test checks assembly and button travel. It does not simulate audio or electronics.

## Try a work order

After the [asset setup](../README.md#run-it), run the following from the repository root in Ubuntu.

```sh
uv run --locked taku workshop --serve --port 8012
```

Open [the dashboard](http://127.0.0.1:8012), choose a preset and select **Run work order**. Each order starts a new scene. Only the initial setup places objects directly. During the order, free joints, a sliding rail, spring force, gravity, gripper friction and contact determine the outcome. **Stop** ends the current order. Change the seed to shuffle the parts and perturb the scene.

Socket numbers follow the black tally marks on the deck. Enter three positions using R for red, G for gold, B for blue and a hyphen for empty. Each color exists once. The local planner accepts all 34 arrangements as starting states or goals. It skips correctly installed parts and tests a complete panel. A request for an unchanged, incomplete board has no work to schedule.

| Preset | Start | Goal | What the robot does | Calls |
| --- | --- | --- | --- | ---: |
| Build | `---` | `RGB` | Finds parts inside the drawer, assembles and tests | 9 |
| Swap | `BGR` | `RGB` | Exchanges the end keys while preserving gold | 11 |
| Rewire | `GBR` | `RGB` | Parks all three keys, changes their order and tests | 15 |
| Strip | `RGB` | `---` | Returns every part to the drawer and closes it | 8 |
| Custom | `-G-` | `BGR` | Completes the panel around the existing middle key | 7 |

For a terminal run or film export, use

```sh
uv run --locked taku workshop --start GBR --goal RGB --profile alloy --seed 70
uv run --locked taku workshop --start RGB --goal=--- --profile compact --seed 89
uv run --locked taku workshop --goal RGB --profile alloy --seed 70 --video runs/studio.mp4
```

The film replays the measured poses at 2× speed with separate spectator cameras, lighting, step labels and a short hold at the end. It never interpolates or replaces a failed manipulation. The live operator camera runs on a separate thread and can skip frames under load. The smaller RGB view shows the last sampled policy image.

## Schedule skills from language

```sh
uv run --locked taku workshop --serve --port 8013 --controller openai --model gpt-6.3-astra
```

Use a model available to your account. Set `OPENAI_API_KEY` in the terminal or enter the key at the hidden prompt. Open [the language dashboard](http://127.0.0.1:8013). The presets populate the instruction box in this mode. Editing the text changes the order. A nonempty instruction takes priority over the goal field and submits one billable request when run. Clearing it uses the local planner.

| Starting panel | Example instruction |
| --- | --- |
| `---` | “Install the blue key in socket three first. Put red in one and gold in two, close the drawer and test.” |
| `BGR` | “Swap red and blue. Leave the middle key alone, close the drawer and test the console.” |
| `GBR` | “Return all three keys to the drawer before rebuilding in red, gold, blue order. Test it after closing the drawer.” |
| `RGB` | “Put the red and blue keys away. Leave only gold installed and close the drawer.” |

The [language adapter](../src/taku_live/workshop_language.py) sends the instruction and one initial RGB image, together with the task rules. The model sees no object poses, segmentation IDs, simulator state or contact readings. It returns an ordered program of up to 18 calls, a final panel code and a test flag. The [validator](../src/taku_live/workshop_orders.py) checks every transition against the visually estimated initial panel before moving. Invalid schedules, occupied destinations, two simultaneous picks, an open drawer at the end and a test with missing parts are rejected. The model can still misread an instruction and propose a legal but unintended goal.

The model schedules the chain once. Local vision and encoder feedback guide the arm, including finding the shuffled keys after the drawer opens. The controller checks progress after each skill and stops on a mismatch. It does not send a second request to repair a failed program. The release benchmark uses local schedules. A simulated provider response exercises the actual dispatcher and robot in the tests. No live model success rate is claimed.

## Skill dictionary

| Model call | Learned controller | Physical contract |
| --- | --- | --- |
| `open_drawer`, `close_drawer` | Slide | From an empty hand, grip the handle, translate along the rail, release and withdraw. Verify bilateral drawer contact and finish within 6 mm of the commanded stop. |
| `pick_red`, `pick_gold`, `pick_blue` | Lift | Grasp one visible part from the drawer or the console. Both fingers must hold the selected part above 750 mm world height. |
| `insert_one`, `insert_two`, `insert_three` | Seat | Lower the held stem into an empty socket, hold alignment briefly, release and withdraw. |
| `return_part` | Seat | Choose the first visibly free drawer pocket, then use the same seating policy. The audit records the resolved pocket. |
| `test_panel` | Press | Close the fingers, depress the switch by at least 4 mm with measured finger contact and release to within 1.5 mm of rest. The lamps indicate a passed mechanical check. |

The [independent audit](../src/taku_live/workshop_trials.py) checks every resting part after each call. Each one must touch its intended support, have no gripper contact, be within 1.8 mm of the installed height and 10 mm of center, remain upright and settle below 18 mm/s and 0.42 rad/s. A controller that reports success can still fail this check. Simulator data supplies the offline labels, rewards and pass/fail gate. Motion targets come from RGB and joint measurements.

## What is learned

- A 192 × 192 oblique RGB camera sees the panel and the drawer when it opens. A small pointwise network learns a six-class segmentation from RGB, including the background, three key colors, handle and switch. It uses a 16-unit hidden layer. Spatial filtering and a learned pixel-to-bench regression recover the centers. Known socket pitch and carrier spacing determine relative offsets from the test switch and handle.
- Each action policy fits separate linear feedback heads for the motion phases. The [joint encoder and decoder](hanoi.md) are reused from Hanoi. The online actor consumes seven joint positions, seven velocities, jaw width, visual targets and the requested skill. It updates RGB targets every fourth tick on approach and tracks encoders throughout. It emits one joint and jaw command per 40 ms. The bounded servo runs at 100 Hz and MuJoCo at 1 kHz.
- Phase transitions, a slower final descent, an alignment hold, the crop and layout constraints are explicit. The policy is hybrid and includes supervised vision, imitation and reward-based parameter search. There is no online inverse kinematics in skill execution.
- The desktop tools and wood texture come from [Poly Haven](../THIRD_PARTY_NOTICES.md#workshop-assets). The working drawer moves 102 mm. Each module has a 10 mm stem. The deck has actual openings, support rails and depth stops. The decorative metal chest and tools have no collision role.

## Training and replication

The [encoder](../benchmarks/workshop/training.json) was trained on an RTX 4060 Laptop GPU with 2,304 rendered images across studio, wide and slim profiles. Every tenth image was withheld. The training set supplied 995,040 sampled pixels, and the validation set had 955 visible targets. Each action head used 24,000 synthetic noisy state and action examples. The [cross-entropy search](../benchmarks/workshop/refinement.json) tuned 14 parameters using simulator feedback on slide travel, successful grasps, landing error, switch stroke and time. Seven generations with nine candidates and eight shared scenarios per generation produced 504 missions, 56 unique physics seeds and 1,638 calls.

The training profiles vary module width, depth, height and stem width. Randomization also covers carrier order, part yaw and translation, lighting, key colors, mat brightness, camera translation, arm posture, cabinet and console placement, rail damping and friction, handle friction, mass, inertia and grip friction. The alloy and compact profiles are reserved for evaluation. Alloy multiplies the randomized mass and inertia by 1.17.

Use an OpenGL-capable Ubuntu session. PyTorch is only required to train the visual encoder. The command below uses the CUDA 12.8 build used for this run. Inference uses NumPy. Reduce the worker count on machines with limited memory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
uv run --locked python scripts/collect_workshop.py --count 768 --seed 220000
PYTHONPATH=src uv run --no-project --python 3.12 --with 'torch==2.7.1+cu128' --with numpy \
  --extra-index-url https://download.pytorch.org/whl/cu128 python scripts/train_workshop.py
uv run --locked python scripts/refine_workshop.py --workers 4 --seed 250000
uv run --locked python scripts/benchmark_workshop.py --weights runs/workshop-refined/skills.npz \
  --profiles studio slim wide --cases build repair strip --count 4 --seed 240000
uv run --locked python scripts/benchmark_workshop.py --workers 5 --count 12 --seed 270000
```

The last command evaluates the bundled checkpoint. Training writes separate files under `runs/`. The released scene includes mechanical and visual fixes made during development, and the final seating speed was selected after reward search. Retraining from this revision may produce different parameters. The release log pins the exact evaluated checkpoint by SHA-256.

## What failed and what passed

The [paired development runs](../benchmarks/workshop/validation.json) used the same 36 missions. The first pilot passed 12. Twenty correctly pressed panels confused the handle detector when the green lights came on. Four slim-key placements tipped. Separating the handle region and adding physical stops under the stems brought the total to 36. The first reward-tuned checkpoint passed 35 because one wide key caught the socket lip. Slowing the last 22 mm of descent and holding alignment for six ticks restored 36/36. The 95th-percentile landing error fell from 3.458 mm before refinement to 3.358 mm after the final change.

The frozen controller completed all [120 held-out missions](../benchmarks/workshop/release.json), seeds 270000–270119. Each task had 12 runs per held-out profile. All episodes ran without retries or intermediate resets.

| Mission | Completed | Verified calls |
| --- | ---: | ---: |
| Build from empty | 24/24 | 216 |
| Swap two keys | 24/24 | 264 |
| Rebuild all three | 24/24 | 360 |
| Return all keys | 24/24 | 192 |
| Finish a partial build | 24/24 | 168 |
| **Total** | **120/120** | **1,200** |

Across 240 socket placements the median horizontal error was 1.502 mm and the 95th percentile was 3.457 mm. For 192 storage placements those values were 1.677 and 2.844 mm. All 96 test presses reached 7.177–7.390 mm. These are correlated actions within simulated episodes. The results cover known geometry families, a calibrated camera, fixed color identities, a single drawer and a static console. They do not establish performance on arbitrary hardware, cluttered drawers, large viewpoint changes or unexpected disturbances.
