# AGENTS.md

Instructions for coding agents (Codex, Antigravity, Cursor, Claude Code, …) working **with** or
**on** this repository.

## Using colab-blender to make 3D assets

Read [docs/WORKFLOW.md](docs/WORKFLOW.md) (the contract) and, before writing a build script,
[docs/AUTHORING.md](docs/AUTHORING.md). Short version:

1. `cb new <name> --type script|import|generate` scaffolds a job directory.
2. Write the bpy build script (metres, Z-up, floor at Z=0; bevel edges; real proportions).
3. `cb validate <dir>/job.yaml`, then `cb run <dir>/job.yaml --json`
   (or `--detach --json`, then `cb status <id> --wait --json`).
4. Exit code 0 plus `"passed": true` is necessary but not sufficient. **Open the preview PNGs**
   (`previews.beauty`, `previews.view_*`, `previews.wireframe`) and check the model before
   reporting success. Iterate if it looks wrong.
5. Infra errors (`NOT_SIGNED_IN`, `CAPTCHA`, `USAGE_LIMIT`) need the human. Report the
   error's `hint` instead of retrying in a loop. `NO_GPU`/`RUNTIME_LOST` may be retried once
   or twice, a few minutes apart.

An MCP server is available: `colab-blender-mcp` (stdio). Config snippets are in
[docs/AGENT_SETUP.md](docs/AGENT_SETUP.md).

Only request a paid GPU (`--gpu L4|A100|G4|H100`) when the user asks: it spends their compute units.
Never switch `--profile` to get around `USAGE_LIMIT`.

Never print, commit or upload `.env`, `.env.*` or `secrets/`.

## GPU Bridge (speech, model conversion)

`bridge_*` MCP tools and the `gpu-bridge` command are a separate job queue: read [docs/GPU_BRIDGE.md](docs/GPU_BRIDGE.md).
Only use voice profiles that exist; never create one from a recording without confirmed rights. Don't give API
clients the `colab` backend unless the user asks (Colab's terms).

## Developing this repository

- `src/colab_blender/`: local CLI (`cli.py`), job schema and presets (`jobspec.py`), GCS
  (`storage.py`), Chrome/Colab automation (`browser.py`), backends, MCP server.
- `src/colab_blender/worker/`: shipped to Colab with each job. `run_job.py` must stay
  **standard-library only**. `pipeline/` runs **inside Blender's Python** (bpy, numpy only).
  `generate/` runs in Colab's Python (torch). `gpt_sovits/setup.py` is standard library only; `gpt_sovits/infer.py`
  runs in its own venv. After editing `gpt_sovits/requirements.in`, regenerate both lock files with `uv pip compile`.
- `src/gpu_bridge/`: job service. REST, MCP and CLI stay thin; logic belongs in `bridge.py` and the workloads.
- `notebooks/runner*.ipynb` are generated: change `notebook.py` and run `cb notebook`.
- Tests: `pytest` (the Blender test runs when a local Blender is found). Lint: `ruff check src tests`.
- Exporter options go through `util.call_op`, which drops kwargs that the running Blender
  version doesn't support. Keep using it so the pipeline survives Blender LTS upgrades.
