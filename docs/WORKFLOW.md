# Workflow: the contract for agents

The single source of truth for **any** coding agent or human running jobs from this machine. Applications use the
[REST API](GPU_BRIDGE.md#rest-api) instead. Agent-specific files (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, the skill)
only point here.

## Job files

Every workload uses the same YAML file, which is also the body of `POST /v1/jobs`:

```yaml
workload: blender            # blender | gpt-sovits
operation: build             # see the workload's page
backend: colab               # local | colab. Default: local
runtime:                     # optional
  gpu: T4                    # Colab only: T4 (default) | L4 | A100 | G4 | H100 | none
  timeoutMinutes: 45         # default and maximum: GPU_BRIDGE_MAX_JOB_MINUTES (60)
  profile: work              # Colab only: account profile
input:                       # defined by the operation
  name: wooden_chair
  source: {type: script, script: ./chair.py}
```

| operation | input | page |
|---|---|---|
| `blender` `build` | build script, model file or AI generation → every output of the pipeline | [BLENDER.md](BLENDER.md) |
| `blender` `convert`, `generate` | restricted versions for API clients | [GPU_BRIDGE.md](GPU_BRIDGE.md#blender-for-api-clients) |
| `gpt-sovits` `synthesize` | one line of text → MP3 or WAV | [GPT_SOVITS.md](GPT_SOVITS.md) |

Relative paths start at the job file. Local files are copied when you submit, so later edits don't affect a queued job.

## The loop

```bash
gpu-bridge new my_asset blender/script         # my_asset/job.yaml + my_asset/my_asset.py
gpu-bridge validate my_asset/job.yaml          # cheap: schema, presets, files, and whether the backend is ready
gpu-bridge run my_asset/job.yaml --json        # blocks until done, saves the outputs, prints the result
#   or: run … --detach --json  ->  job ID --wait --json  ->  save ID --json
```

**Look at the results before you claim success.** For 3D assets:

1. `metrics.qualityChecksPassed` must be `true`. Read `report.md` for the warnings.
2. Open `previews/beauty.png` and `previews/views/*.png`. Check the shape, proportions, orientation (Z-up, standing on the
   floor) and materials.
3. If something is wrong, edit the script or job and run again. To iterate quickly on geometry, use `--backend local`
   with `previews: {turntable_frames: 0, resolution: 800, samples: 32}`. Without a GPU, always turn the turntable off: its
   72 frames took about 35 s each on a laptop CPU, which exceeds the time limit.

## Commands

| command | purpose |
|---|---|
| `new NAME TEMPLATE` | create a job file: `blender/script`, `blender/import`, `blender/generate`, `gpt-sovits/synthesize` |
| `validate JOB` | check it and print the resolved input |
| `run JOB [--detach] [--out DIR] [--json]` | run it and save the outputs to `GPU_BRIDGE_OUTPUT_DIR/<job id>/` |
| `job ID [--wait] [--json]` | state, stage, GPU, metrics, error |
| `log ID` | the job's log, with Blender output and script tracebacks |
| `save ID [--out DIR]` | copy a finished job's outputs; never overwrites |
| `list`, `cancel ID`, `upload FILE` | recent jobs; stop one; register a file for an `artifactId` field |
| `doctor [ID…]`, `health`, `capabilities` | what works here; readiness; input schemas |
| `init`, `setup WORKLOAD` | create `.env`; install a workload on this host |
| `client add\|list\|remove`, `serve` | REST API clients and server |
| `worker`, `mcp` | execute jobs without the REST API; MCP server |
| `colab login\|check\|profile\|notebooks` | the Colab backend: [COLAB.md](COLAB.md) |

All start with `gpu-bridge`. `run` and `validate` accept `--backend`, `--gpu`, `--timeout-minutes` and `--profile`, which
override the file.

Jobs run in a background worker that starts by itself, outlives the command, and exits after 10 idle minutes. One job
runs at a time per backend; the others wait.

## MCP tools

`gpu-bridge mcp` serves the same queue over stdio: `capabilities`, `validate_job`, `submit_job`, `get_job` (with
`wait_seconds`), `get_job_log`, `list_jobs`, `cancel_job`, `upload_artifact`, `save_outputs`. Setup:
[AGENT_SETUP.md](AGENT_SETUP.md).

Some MCP clients end every process they started when they close, including the worker. A job that was running then ends as
`RUNTIME_LOST`. For long jobs with such a client, keep `gpu-bridge worker` running in a terminal.

## Result

```json
{
  "id": "job-…", "workload": "blender", "operation": "build", "backend": "local",
  "state": "succeeded", "stage": null, "progress": 1.0,
  "gpu": {"name": "Tesla T4", "vramMb": 15360, "driver": "…", "cudaAvailable": true},
  "metrics": {"qualityChecksPassed": true, "triangles": 1744, "dimensionsMetres": [0.44, 0.42, 0.87],
              "failedChecks": [], "warnings": [], "runtimeSeconds": 18.3},
  "outputs": [{"filename": "previews/beauty.png", "path": "/abs/out/job-…/previews/beauty.png", "artifactId": "art_…", "…": "…"}],
  "outDir": "/abs/out/job-…",
  "error": null
}
```

`outDir` and `path` appear once the outputs are saved. `gpu` is `null` on a host without an NVIDIA GPU. A 3D job can succeed
and still fail its quality checks. Errors are `{"code", "message", "hint", "retryable"}`; all codes are in
[GPU_BRIDGE.md](GPU_BRIDGE.md#errors).

## Exit codes

| code | meaning |
|---|---|
| 0 | the job succeeded, or was queued with `--detach` |
| 1 | the job failed, e.g. an exception in the build script |
| 2 | invalid input |
| 3 | infrastructure: configuration, GPU, quota, sign-in, bucket, browser |
| 4 | timeout |
| 130 | cancelled |
