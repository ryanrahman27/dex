# Sorting and recovery results

These are local MuJoCo 4.0.1 rollouts. A scripted caller invokes the same runtime used by the browser. The evaluator reads the final physical state. These results measure skills and exclude model decisions, latency and billing.

## RGB and joint encoders

| Backend | Six-action sorts | Mean simulated duration | Early disturbances |
| --- | ---: | ---: | ---: |
| [Trained neural corrections](rgb-mlp.json) | 20/20 | 24.65 s | 10/10 |
| [Zero neural corrections](rgb-prior.json) | 20/20 | 26.75 s | 10/10 |

Both use the same camera, viewing pose, color segmentation, hand-designed motion phases and inverse kinematics. Training lowered the mean by 2.10 seconds (7.8%). The success count did not change. The impulse happens before the camera exposure, so this measures reacquisition from a displaced start. It does not measure tracking after exposure. See [reproduction commands](../docs/vision.md).

## Simulator-assisted baseline

| Backend | Six-action sorts | Median simulated duration | Disturbance recovery |
| --- | ---: | ---: | ---: |
| [Trained pick and place](learned.json) | 20/20 | 14.52 s | 10/10 |
| [Classical controller](classical.json) | 20/20 | 18.84 s | 10/10 |

The trained settings reduced median simulated motion time by about 23% in this benchmark. Both controllers reached the same success count. The timing excludes any user or agent deliberation, rendering and server startup.

## Protocol

Use ten seeds, 20000 through 20009 inclusive. Each seed shuffles the three starting rows and adds up to 6 mm of planar jitter. Run both task assignments from the same reset. The default is blue and green to teal, red to amber. The second reverses the destinations. A successful sort requires six successful skill results, and all three settled blocks must occupy their assigned bins.

For recovery, start a separate blue pick for each seed. At 80 ms of skill time apply an external +X velocity of 0.65 m/s. Require a `TARGET_MOVED` failure, wait 0.6 s, issue a fresh pick and place in amber, then verify the result. This measures event-driven recovery by the scripted caller. No object is attached or moved directly into a bin.

The JSON reports include every attempt. Within each sorting trial the call tuples contain skill, target, status and failure reason. Durations use the physics clock. Trials share one robot posture, object shape, mass, coefficient of friction and table layout. The two assignments reuse the same ten initial layouts. The sample is too narrow for a claim about arbitrary scenes or reliability in a live desktop session.

## Reproduction

```sh
uv run taku evaluate --seed 20000 --count 10 --out runs/learned.json
uv run taku evaluate --classical --seed 20000 --count 10 --out runs/classical.json
```

Earlier development runs on seeds 10000–10009 exposed edge strikes. The first trained controller completed 16/20 sorts. Tightening only the alignment check reduced the count to 14/20. Measured lateral drift during descent reached about 13 mm. A 115 mm/s descent cap and retraining restored 20/20 on those development cases before testing the separate seeds reported above. No test outcome is used in the CEM reward.

## Replay

The [included overview](../docs/media/sort-seed42.mp4) is an uncut state replay of the scripted seed 42 demo with the learned policies, 377 frames at 25 Hz. Recreate it with `uv run taku demo --seed 42 --video`. The dashboard screenshot shows a separate browser session.
