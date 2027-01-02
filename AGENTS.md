# AGENTS.md

Instructions for coding agents (Codex, Antigravity, Cursor, Claude Code, …) working **with** or **on** this repository.

## Running jobs

Read [docs/WORKFLOW.md](docs/WORKFLOW.md) (the contract). Before writing a Blender build script, also read
[docs/BLENDER_SCRIPTS.md](docs/BLENDER_SCRIPTS.md). Short version:

1. `gpu-bridge new NAME blender/script` (or `blender/import`, `blender/generate`, `gpt-sovits/synthesize`) creates a job file.
2. Edit it. For 3D scripts: metres, Z-up, floor at Z=0; bevel edges; real proportions.
3. `gpu-bridge validate NAME/job.yaml`, then `gpu-bridge run NAME/job.yaml --json`
   (or `--detach --json`, then `gpu-bridge job ID --wait --json` and `gpu-bridge save ID`).
4. For 3D jobs, exit code 0 plus `metrics.qualityChecksPassed` is necessary but not sufficient. **Open the preview PNGs**
   (`previews/`) and check the model before reporting success. Iterate if it looks wrong.
5. `NOT_SIGNED_IN`, `CAPTCHA`, `USAGE_LIMIT` and `CONFIG` need the human. Report the error's `hint` instead of retrying
   in a loop. Errors with `retryable: true` may be retried once or twice, a few minutes apart.

The same queue is available as an MCP server: `gpu-bridge mcp` ([docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)).

- Only request a paid GPU (`--gpu L4|A100|G4|H100`) when the user asks: it spends their compute units. Never edit
  `GPU_BRIDGE_PAID_GPUS` to get past `PAID_GPU_NOT_APPROVED`.
- Never switch `--profile` to get around `USAGE_LIMIT`.
- Only use voice profiles that exist; never create one from a recording without confirmed rights.
- Don't give API clients the `colab` backend unless the user asks ([Colab's terms](docs/COLAB.md#terms)).
- Never print, commit or upload `.env`, `.env.*` or `secrets/`.

## Developing this repository

Architecture, and how to add a workload or backend: [docs/GPU_BRIDGE.md](docs/GPU_BRIDGE.md#architecture).

- REST (`api.py`), MCP (`mcp_server.py`) and the CLI (`cli.py`) stay thin. Logic belongs in `bridge.py`,
  `local_client.py` (what CLI and MCP share) and the plugins.
- Workloads and backends are equal plugins: nothing outside a plugin's folder may mention it, except the `ALL` lists.
- An operation that can run code must be `trusted=True`, so that REST clients can't submit it.
- `remote/run_job.py` and every `remote/handler.py` are **standard-library only** and must not import `gpu_bridge`.
  Blender's `remote/pipeline/` runs inside Blender's Python (bpy, numpy only); `remote/generate/` in Colab's (torch);
  GPT-SoVITS's `infer.py` in its own venv. After editing its `requirements.in`, regenerate both lock files with
  `uv pip compile`.
- Published notebooks call `worker.run_job.main_colab(url)`: keep that entry point. `notebooks/runner*.ipynb` are
  generated: change `backends/colab/notebook.py` and run `gpu-bridge colab notebooks`.
- Blender operators go through `util.call_op`, which drops options that the running Blender version doesn't support.
- A background worker keeps the code it started with for up to 10 idle minutes. Stop it after editing.
- Tests: `python -m pytest` (real Blender tests run when a local Blender is found). Lint: `ruff check src tests`.
