# Contributing

Start with a reproducible physical behavior. For a bug report include the package version, operating system, scene seed, backend, exact sequence of skill calls and the first unexpected event. Include a simulation-only clip when useful. Keep account data, local paths and desktop recordings out of issues and commits.

## Development loop

```sh
uv sync --locked
uv run python scripts/fetch_assets.py
uv run ruff format src scripts tests
uv run ruff check src scripts tests
uv run pytest -q
uv run taku demo --seed 42 --reverse
```

For the optional browser smoke test install Chrome and run `uv run --with playwright python scripts/browser_smoke.py`. It uses a temporary browser profile and port 8713. Screenshots stay in `runs/browser-smoke/`. Linux without a display needs an OpenGL backend for rendering. The default test suite skips browser and video rendering.

## New behavior

1. Define a single goal, explicit targets, preconditions, timeout, and measurable success in simulator coordinates.
2. Add an isolated policy and register it in the runtime. Keep mission order in the caller. A policy cannot call the HTTP API or dispatch another skill.
3. Route commands through the bounded controller. Never edit free-body poses to count a success. Mark test disturbances separately.
4. Exercise failure, cancel, reissue, and delayed results. Check the same API in manual and scripted modes.
5. For learned changes, supply the observation/action schema, seeds, training recipe, checkpoint provenance and full comparison on held-out episodes. Keep failed trials in the report.

Please open focused pull requests. Use descriptive branches such as `feature/drawer` or `fix/grasp-timeout`. Keep fetched models, dependency directories and raw run folders outside Git. Contributions are under the project MIT license.
