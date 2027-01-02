# GPU Bridge

GPU Bridge runs GPU workloads on interchangeable backends, behind one job queue that REST, MCP and the
command line share. It lives in this repository next to colab-blender, whose `cb` commands and MCP tools
are unchanged.

```text
REST (/v1)   MCP (bridge_*)          cb / original MCP tools
      \        /                               |
   Bridge: jobs, artifacts (SQLite + files)    |
          |                                    |
   Workload: gpt-sovits | blender              |
          |                                    |
   Backend: local | colab  <-------------------+   (same backend code)
```

| path | contents |
|---|---|
| `src/gpu_bridge/bridge.py`, `store.py`, `artifacts.py` | job and artifact manager |
| `src/gpu_bridge/worker.py` | executes jobs, one at a time per backend |
| `src/gpu_bridge/backends.py` | backend contract; `local`, `colab`, `gcp` (placeholder) |
| `src/gpu_bridge/workloads/` | workload contract; `gpt_sovits.py`, `blender.py` |
| `src/gpu_bridge/api.py`, `mcp_tools.py`, `cli.py` | REST, MCP and command-line interfaces |
| `src/colab_blender/worker/gpt_sovits/` | pinned installer and inference process, also shipped to Colab |

## Status

| feature | state |
|---|---|
| REST API, MCP tools, job lifecycle, crash recovery | tested |
| GPT-SoVITS on the local backend, **CPU** | tested with real synthesis (Windows) |
| GPT-SoVITS on a **CUDA GPU** (local Linux or Colab) | built, **never run**: no GPU was available |
| Blender `convert` on the local backend | tested with real Blender |
| Blender `convert` / `generate` on Colab | built, never run (the same is true of colab-blender itself) |
| `gcp` backend that controls a remote VM | not implemented; [run the bridge on the VM](#google-cloud-vm) instead |
| Training or fine-tuning voices | out of scope |

## Quick start

Needs Python 3.10+, and `ffmpeg` and `ffprobe` on PATH.

```bash
pip install -e ".[mcp,server]"
gpu-bridge setup gpt-sovits       # Linux + NVIDIA GPU; on Windows set GPT_SOVITS_DEVICE=cpu (slow, for testing)
gpu-bridge voice check            # after adding a voice profile, see below
gpu-bridge health                 # what is ready, and why not
gpu-bridge client add my-app  # prints the client's token once
gpu-bridge serve                  # http://127.0.0.1:8750
```

Settings are in `.env` ([.env.example](../.env.example)). Relative paths such as `./voices` start at the folder of the `.env`
in use, which can be `~/.colab-blender/`; `gpu-bridge voice check` prints the folder when it is empty.

## REST API

Integrating an application: [CLIENT_GUIDE.md](CLIENT_GUIDE.md).

Every endpoint needs `Authorization: Bearer <token>`.

| method | path | purpose |
|---|---|---|
| GET | `/v1/capabilities` | backends, actual local GPU, workloads, JSON schemas of inputs, voice profiles |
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

### Errors

Every error looks like `{"code", "message", "hint", "retryable"}`, in `error`.

| code | when |
|---|---|
| `UNAUTHORIZED` (401), `FORBIDDEN` (403) | bad token; workload or backend not allowed for this client |
| `INVALID_INPUT`, `TEXT_TOO_LONG`, `UNSUPPORTED_LANGUAGE`, `UNSUPPORTED_WORKLOAD`, `UNSUPPORTED_OPERATION`, `UNSUPPORTED_BACKEND`, `VOICE_PROFILE_INVALID` (400) | rejected before any GPU work |
| `PAID_GPU_NOT_APPROVED` (403) | GPU type not listed in `GPU_BRIDGE_PAID_GPUS` |
| `NOT_FOUND` (404) | unknown, expired, or another client's |
| `PAYLOAD_TOO_LARGE` (413), `UNSUPPORTED_MEDIA_TYPE` (415) | uploads |
| `QUEUE_FULL`, `RATE_LIMITED` (429), `BACKEND_NOT_READY` (503) | retryable |
| `OUTPUT_TOO_LONG`, `OUTPUT_TOO_LARGE` | the result broke `input.limits`. Speech is never truncated |
| `RUNTIME_LOST`, `NO_GPU`, `STARTUP_TIMEOUT`, `UPLOAD_FAILED`, `STORAGE` | infrastructure, retryable |
| `OUT_OF_MEMORY`, `TIMEOUT`, `SYNTHESIS_FAILED`, `ENCODING_FAILED`, `SETUP_FAILED`, `INTERNAL` | the job failed |

Colab jobs can also end with colab-blender's own codes, such as `USAGE_LIMIT`, `GPU_MISMATCH`, `NOT_SIGNED_IN`
([WORKFLOW.md](WORKFLOW.md#error-codes)).

## MCP

The existing `colab-blender-mcp` server has six extra tools: `bridge_capabilities`, `bridge_submit`,
`bridge_job`, `bridge_cancel`, `bridge_upload` and `bridge_save_artifact`. They use the same queue as REST and
act as the trusted `operator` client, because stdio MCP runs as your own user. If no worker runs, they start one
in the background; it exits after 10 idle minutes.

`submit_job`, `cancel_job` and the other original tools still handle `job.yaml` jobs. The two kinds of job id
are not interchangeable.

## GPT-SoVITS

| | |
|---|---|
| upstream | [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), release `20250606v2pro` (commit `d7c2210`), MIT |
| model | `v2ProPlus`, zero-shot from the profile's reference recording; fine-tuned weights are optional |
| weights | [XXXXRT/GPT-SoVITS-Pretrained](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained), which upstream's installer uses; tagged MIT. Pinned revision, SHA-256 checked |
| environment | own venv: Python 3.11, PyTorch 2.7.0, CUDA 12.8; packages pinned in `requirements-*.txt` |
| output | mono, 32 kHz; WAV, or MP3 at 48–160 kbps |

Public languages are `en` and `yue`. `yue` maps to upstream's `yue` mode, which reads Latin words inside
Cantonese as English. Mandarin, Japanese and Korean are left out: they need compiled packages and extra models.

On the local backend the models stay loaded between jobs until the bridge stops. Each Colab job gets a fresh
runtime, so it repeats the installation (several GB). Colab is therefore a poor fit for many short lines.

### Voice profiles

A profile is a directory `voices/<id>/` with `profile.yaml` and a reference recording. Start from
[examples/voices/template](../examples/voices/template/profile.yaml.example). Only operators can add one, and
`rights` is mandatory. **Use original or properly licensed voices only.** `voices/` is git-ignored.

### Test results (2027-01-02)

Real synthesis through the REST API on a Windows laptop **CPU**, with a CC BY 4.0 English reference clip, 64 kbps
MP3. These say nothing about GPU speed or VRAM, which remain unmeasured.

| line | audio | generation | size | Whisper large-v3-turbo heard |
|---|---|---|---|---|
| en: Welcome back, traveller. The harbour is quiet tonight. | 4.58 s | 11.3 s (first job) | 37 KB | Welcome back. Traveler, the harbor is quiet tonight. |
| yue: 今日試吓新嘅語音系統。 | 2.58 s | 3.2 s | 21 KB | 今日试下新的语音系统 |
| mixed: 我哋今晚開 meeting 傾下個 project 先啦。 | 3.14 s | 3.1 s | 26 KB | 我们今晚开 meeting 听下个 project 先啦 |

Loading the models took about 17 s. Whisper writes Cantonese in standard Chinese characters, so only 傾 → 听 in
the mixed line is a real mismatch. One line per language is a smoke test, not a quality evaluation: have a
Cantonese speaker listen before shipping, especially with a Cantonese reference voice.

Repeat it on a GPU with the variables described in `tests/test_gpt_sovits_real.py`.

## Backends

### local

The host's own GPU. `GPT_SOVITS_DEVICE=cpu` explicitly allows CPU synthesis; there is no silent fallback.

### colab

Uses colab-blender's setup ([SETUP.md](SETUP.md)): your bucket, your signed-in Chrome, one job per runtime, and the
runtime is released afterwards. The requested GPU type is checked against the one Colab assigned, and the
job reports the latter.

**API clients cannot use Colab unless you allow it** (`gpu-bridge client add NAME --backend local --backend colab`).
Checked on 2027-01-02; this is not legal advice:

- The [FAQ](https://research.google.com/colaboratory/faq.html) disallows "web service offerings not related to
  interactive compute with Colab" and "creating deepfakes" on **all** tiers, paid ones included.
- The [terms](https://research.google.com/colaboratory/tos_v5.html) disallow giving "direct or indirect access to
  Colab to any third party".

So use Colab for your own occasional jobs and tests, through MCP or a client you run yourself
([how to](CLIENT_GUIDE.md#testing-with-colab)). Use `local` or a VM for anything that serves other people.

Paid GPU types need your approval in `GPU_BRIDGE_PAID_GPUS`. A T4 also spends compute units on a paid plan.
The bridge can't see compute unit prices; `metrics.runtimeSeconds` is the basis for an estimate.

Inputs, including the reference recording and the text, are deleted from the bucket when the worker reports the end
of the job. If a runtime is lost they stay until the bucket's lifecycle rule removes them, so keep the 7-day rule from
SETUP.md.

### Google Cloud VM

Colab compute units and Compute Engine are billed separately. The bridge never creates, starts or stops VMs.
Create a GPU VM yourself, install the bridge there, and use it as `local`:

```bash
# on the VM: poweroff only when the bridge was idle for 30 minutes (exit code 10), not after a crash
gpu-bridge serve --idle-exit-minutes 30; [ $? -eq 10 ] && sudo poweroff
# from your machine
gcloud compute ssh VM -- -L 8750:127.0.0.1:8750
```

Also set a maximum run duration on the VM itself, since a crashed bridge can't power it off.

## Security

- `serve` refuses plain HTTP on anything but loopback. Pass `--tls-cert` and `--tls-key`, or put a TLS proxy or an SSH
  tunnel in front.
- Tokens are random 256-bit values, stored as SHA-256 in `secrets/`. Each client has its own workloads, backends, jobs and
  artifacts. Revoke with `gpu-bridge client remove NAME`; it takes effect immediately.
- Nothing in the API runs code: no scripts, commands, paths or URLs. Blender build scripts and `.blend` files remain
  limited to the local `cb` tools.
- Uploads are typed by content, and GLB files that reference other files are refused.
- The spoken text is removed from the database when a job ends, and never logged.

## Decisions and deviations

| decision | reason |
|---|---|
| New package `gpu_bridge` beside `colab_blender`, instead of moving code into `core/`, `backends/`, … | keeps every existing command, import and MCP tool working |
| `cb` jobs don't go through the bridge queue | unchanged semantics. Don't run a `cb` Colab job and a bridge Colab job at the same time: they share one Chrome |
| REST clients default to `local` only | Colab's terms, above |
| Polling only; no automatic retries | as specified; paid work is never repeated by surprise |
| Starlette and uvicorn for REST | the MCP SDK already installs both |
| GPT-SoVITS release tag instead of upstream's newer `main` | newest tagged release. `main` adds v5 models and could be evaluated later |
| Chrome automation kept for Colab | Google has since released a [Colab CLI](https://github.com/googlecolab/google-colab-cli) and a [Colab MCP server](https://github.com/googlecolab/colab-mcp). Replacing the automation with one of them is worth evaluating, as a separate change |
