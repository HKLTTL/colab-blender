# GPU Bridge reference

Running jobs from this machine is described in [WORKFLOW.md](WORKFLOW.md). This page covers the REST API, operating the
service, and the code.

```bash
pip install -e ".[mcp,server]"
gpu-bridge init && gpu-bridge doctor
gpu-bridge client add my-app      # prints the client's token once
gpu-bridge serve                  # http://127.0.0.1:8750
```

## Settings

All settings are `GPU_BRIDGE_*`, documented in [.env.example](../.env.example). The first file found wins: `$GPU_BRIDGE_ENV`,
`./.env`, `~/.gpu-bridge/.env`. Environment variables override it. Relative paths start at that file's folder.

Jobs, artifacts and logs are kept in `.gpu-bridge/` next to the `.env`, or in `~/.gpu-bridge/state/` for the one in your
home folder. Each such folder is a separate queue. Inputs, outputs and logs are deleted after
`GPU_BRIDGE_RETENTION_DAYS`; files that `run` or `save` copied to your output folder are yours.

## REST API

Integrating an application: [CLIENT_GUIDE.md](CLIENT_GUIDE.md).

Every endpoint needs `Authorization: Bearer <token>`.

| method | path | purpose |
|---|---|---|
| GET | `/v1/capabilities` | backends, actual local GPU, workloads, JSON schemas of inputs, presets, voice profiles |
| GET | `/v1/health` | which workload/backend pairs are ready, and whether a worker runs |
| POST | `/v1/artifacts` | upload an input: the raw file as the request body. Returns `artifactId` |
| POST | `/v1/jobs` | submit. `202` for a new job, `200` when the `idempotencyKey` was already used |
| GET | `/v1/jobs/{id}` | state, stage, GPU, metrics, outputs, error |
| POST | `/v1/jobs/{id}/cancel` | request cancellation |
| GET | `/v1/artifacts/{id}` | download; `X-Checksum-SHA256` holds the checksum |

```bash
API=http://127.0.0.1:8750/v1; AUTH="Authorization: Bearer $GPU_BRIDGE_TOKEN"

curl -s -H "$AUTH" $API/jobs --json '{
  "workload": "gpt-sovits", "operation": "synthesize", "backend": "local",
  "idempotencyKey": "greeting-v1",
  "input": {"voiceProfileId": "licensed-demo-voice", "text": "今日試吓新嘅語音系統。", "language": "yue",
            "outputFormat": "mp3", "bitrateKbps": 64,
            "limits": {"maxDurationSeconds": 15, "maxBytes": 500000}}}'

curl -s -H "$AUTH" $API/jobs/job-…                    # poll every few seconds
curl -s -H "$AUTH" -o line.mp3 $API/artifacts/art_…   # outputs[0].artifactId
```

A finished job:

```json
{
  "id": "job-…", "workload": "gpt-sovits", "operation": "synthesize", "backend": "local",
  "state": "succeeded", "stage": null, "progress": 1.0, "cancelRequested": false,
  "createdAt": "…", "startedAt": "…", "finishedAt": "…",
  "runtimeId": "local",
  "gpu": {"name": "Tesla T4", "vramMb": 15360, "driver": "…", "cudaAvailable": true},
  "metrics": {"durationSeconds": 2.58, "generationSeconds": 3.15, "modelLoadSeconds": 17.05,
              "modelVersion": "v2ProPlus", "release": "20250606v2pro", "device": "cuda",
              "peakVramMb": 0, "runtimeSeconds": 3.27},
  "outputs": [{"artifactId": "art_…", "filename": "speech.mp3", "mediaType": "audio/mpeg",
               "sizeBytes": 21356, "sha256": "…", "expiresAt": "…"}],
  "error": null
}
```

The numbers only illustrate the format. `gpu` is `null` when the host has no NVIDIA GPU. `progress` is 0 when
queued, 1 when succeeded and otherwise `null`, because inference reports no fraction; use `stage`.

### Jobs

- States: `queued`, `running`, then `succeeded`, `failed` or `cancelled`. Final states never change.
- **Idempotency:** keys belong to one client and never expire. The same key and payload returns the
  existing job, whatever its state; a different payload gets `409 IDEMPOTENCY_CONFLICT`.
- **Retries:** the bridge never repeats a job by itself. When `error.retryable` is true, submit again with a
  new key, and limit how often you do.
- **Cancellation:** queued jobs end at once. A running local job stops within seconds and a Colab job within
  about two minutes. A job that finishes first stays `succeeded`.
- **Restart:** queued jobs survive. Jobs that were running end as `RUNTIME_LOST`.
- **Timeout:** `runtime.timeoutMinutes`, at most `GPU_BRIDGE_MAX_JOB_MINUTES`.
- One job runs at a time per backend.

### Blender for API clients

`build` can run scripts, so API clients can't use it. They get two operations with uploaded files instead:

| operation | input | backends |
|---|---|---|
| `convert` | `artifactId` of a GLB, binary STL or PLY | local, colab |
| `generate` | `prompt`, or `artifactId` of a PNG or JPEG; `seed` | colab |

Both also take `preset`, `exports`, `targetSizeMetres`, `textureSize` and `preview`; the schemas are in the capabilities.

### Errors

Every error looks like `{"code", "message", "hint", "retryable"}`, in `error`. The CLI and MCP use the same codes.

| code | when, and what to do |
|---|---|
| `UNAUTHORIZED` (401), `FORBIDDEN` (403) | bad token; workload, backend or operation not allowed for this client |
| `INVALID_INPUT`, `TEXT_TOO_LONG`, `UNSUPPORTED_LANGUAGE`, `UNSUPPORTED_WORKLOAD`, `UNSUPPORTED_OPERATION`, `UNSUPPORTED_BACKEND`, `VOICE_PROFILE_INVALID` (400) | rejected before any GPU work |
| `PAID_GPU_NOT_APPROVED` (403) | GPU type not listed in `GPU_BRIDGE_PAID_GPUS` |
| `NOT_FOUND` (404) | unknown, expired, or another client's |
| `IDEMPOTENCY_CONFLICT` (409) | the key was used with a different request |
| `PAYLOAD_TOO_LARGE` (413), `UNSUPPORTED_MEDIA_TYPE` (415) | uploads |
| `QUEUE_FULL`, `RATE_LIMITED` (429), `BACKEND_NOT_READY` (503) | retryable; `gpu-bridge doctor` explains the last one |
| `OUTPUT_TOO_LONG`, `OUTPUT_TOO_LARGE` | the result broke `input.limits`. Speech is never truncated |
| `RUNTIME_LOST`, `NO_GPU`, `STARTUP_TIMEOUT`, `UPLOAD_FAILED`, `STORAGE` | infrastructure, retryable |
| `PIPELINE_ERROR` | usually a bug in the build script: read the job log |
| `OUT_OF_MEMORY`, `TIMEOUT`, `SYNTHESIS_FAILED`, `ENCODING_FAILED`, `SETUP_FAILED`, `BLENDER_DOWNLOAD`, `COMMAND_FAILED`, `WORKER_CRASH`, `INTERNAL` | the job failed |
| `CONFIG` | fix `.env`; see the message |
| `NOT_SIGNED_IN`, `CAPTCHA`, `BROWSER`, `COLAB_UI`, `USAGE_LIMIT`, `GPU_MISMATCH` | Colab: [what to do](COLAB.md#errors) |

## Security

- `serve` refuses plain HTTP on anything but loopback. Pass `--tls-cert` and `--tls-key`, or put a TLS proxy or an SSH
  tunnel in front.
- Tokens are random 256-bit values, stored as SHA-256 in `secrets/`. Each client has its own workloads, backends, jobs and
  artifacts. Revoke with `gpu-bridge client remove NAME`; it takes effect immediately.
- **Nothing in the REST API runs code:** no scripts, commands, paths or URLs. Operations that can, currently Blender's
  `build`, are marked `trusted`. The job queue itself refuses them for every API client, whatever its permissions, and the
  capabilities don't list them.
- The CLI and MCP server run as your own OS user. They act as the trusted `operator`, who sees all clients' jobs.
- Uploads are typed by content, and GLB files that reference other files are refused.
- A job's request, including spoken text, is removed from the database when the job ends, and speech is never logged.

## Architecture

```text
cli.py   mcp_server.py   api.py          interfaces
   \          |            |
  local_client.py          |             local files, background worker
          \                |
           bridge.py  ------              checks, jobs, artifacts (store.py, artifacts.py)
               |
           worker.py                     executes jobs, one at a time per backend
            /      \
  workloads/        backends/            plugins
       \              /
     remote/run_job.py + workloads/<name>/remote/handler.py      runs next to the GPU
```

**Add a workload:** create `workloads/<name>/` with a `Workload` subclass in `__init__.py` ([contract](../src/gpu_bridge/workloads/base.py))
and a `remote/handler.py` with `run(task)`, and add the class to `ALL` in `workloads/__init__.py`. Its schemas, CLI choices,
templates, health checks and REST access follow from that. `remote/` is all that is shipped to a runtime.

**Add a backend:** implement `Backend` ([contract](../src/gpu_bridge/backends/base.py)) and add it to `ALL` in
`backends/__init__.py`. Its job is to run `runner_bundle(workload.remote_dir)` somewhere and bring back `work/out`.

## Running the bridge on a cloud VM

Colab compute units and Compute Engine are billed separately. The bridge never creates, starts or stops VMs.
Create a GPU VM yourself, install the bridge there, and use it as `local`:

```bash
# on the VM: poweroff only when the bridge was idle for 30 minutes (exit code 10), not after a crash
gpu-bridge serve --idle-exit-minutes 30; [ $? -eq 10 ] && sudo poweroff
# from your machine
gcloud compute ssh VM -- -L 8750:127.0.0.1:8750
```

Also set a maximum run duration on the VM itself, since a crashed bridge can't power it off.

## Roadmap

In this order:

1. **First real Colab run**, of Blender and of GPT-SoVITS. Nothing below starts before it: it will show what the remote
   side really needs.
2. **SSH backend:** any GPU machine you can reach over SSH. The runner is already independent of Colab.
3. **S3-compatible storage** beside Google Cloud Storage, in `storage.py`.

## Decisions

| decision | reason |
|---|---|
| One queue for every interface | one place for limits, recovery and history; two Colab jobs can't compete for one Chrome |
| Trusted operations instead of a separate script tool | scripts get the same queue, and the rule is enforced below the interfaces |
| REST clients default to `local` only | [Colab's terms](COLAB.md#terms) |
| Polling only; no automatic retries | paid work is never repeated by surprise |
| Starlette and uvicorn for REST | the MCP SDK already installs both |
| GPT-SoVITS release tag instead of upstream's newer `main` | newest tagged release. `main` adds v5 models and could be evaluated later |
| Chrome automation kept for Colab | Google has since released a [Colab CLI](https://github.com/googlecolab/google-colab-cli) and a [Colab MCP server](https://github.com/googlecolab/colab-mcp). Replacing the automation with one of them is worth evaluating, as a separate change |
