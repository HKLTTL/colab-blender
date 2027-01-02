# The Colab backend

Runs each job in a fresh runtime of **your own** Google Colab, driven through your signed-in Chrome. It is built but has
**not yet run on real Colab**; expect to adjust something on the first run.

## Setup (one time, about 15 minutes)

You need Python 3.10+, Google Chrome (or Edge), a Google account for Colab, and a Google Cloud project for the storage
bucket. Usage fits in the free tier (5 GB in us-central1, us-east1 or us-west1).

### 1. Install

```bash
git clone https://github.com/philip-tsoi-hklttl/colab-blender.git gpu-bridge
cd gpu-bridge
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[mcp,server]"
gpu-bridge init                                   # creates .env and secrets/
```

### 2. Storage bucket and service account

With the [gcloud CLI](https://cloud.google.com/sdk/docs/install), or do the same in the Cloud Console:

```bash
PROJECT=your-project-id
BUCKET=$PROJECT-gpu-bridge
gcloud config set project $PROJECT
gcloud storage buckets create gs://$BUCKET --location=us-central1 --uniform-bucket-level-access
# auto-delete job files after 7 days
echo '{"rule":[{"action":{"type":"Delete"},"condition":{"age":7}}]}' > /tmp/lc.json
gcloud storage buckets update gs://$BUCKET --lifecycle-file=/tmp/lc.json

gcloud iam service-accounts create gpu-bridge --display-name="GPU Bridge"
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member="serviceAccount:gpu-bridge@$PROJECT.iam.gserviceaccount.com" --role="roles/storage.objectAdmin"
gcloud iam service-accounts keys create secrets/gpu-bridge-sa.json \
  --iam-account=gpu-bridge@$PROJECT.iam.gserviceaccount.com
```

Console route: **Cloud Storage → Create bucket**. Then **IAM → Service accounts → Create**, grant it *Storage Object Admin*
on the bucket (bucket → Permissions → Grant access), and use **Keys → Add key → JSON** to save the key as
`secrets/gpu-bridge-sa.json`.

If your organisation blocks service-account keys (`iam.disableServiceAccountKeyCreation`), create the project outside that
organisation, or ask an admin for an exception. The key is needed to sign the URLs the notebook uses.

Fill in `.env`:

```ini
GPU_BRIDGE_GCS_BUCKET=your-project-id-gpu-bridge
GPU_BRIDGE_GCS_CREDENTIALS=./secrets/gpu-bridge-sa.json
```

The key stays on your machine. `secrets/` and `.env` are git-ignored.

### 3. Sign in to Colab once

```bash
gpu-bridge colab login
```

A Chrome window opens with its **own browser profile** (`~/.gpu-bridge/chrome-profile`):

1. Sign in to the Google account whose Colab quota you want to use.
2. The runner notebook opens. If the repository is **private**, Colab asks you to authorise GitHub (tick *include private
   repos*).
3. Close the window.

### 4. Verify

```bash
gpu-bridge colab check --live
gpu-bridge run examples/wooden_chair/job.yaml
```

### More than one Google account

```bash
gpu-bridge colab profile add work
gpu-bridge colab login --profile work
gpu-bridge colab check --live --profile work
```

This creates `.env.work` next to `.env`, with its own Chrome folder and port; everything else is inherited unless
overridden. Use it with `--profile work` or `runtime.profile: work`, or set `GPU_BRIDGE_PROFILE` to change the default. API
clients can't choose a profile.

Profiles are for accounts with different purposes, such as personal and work. There is no automatic switching, and agents
must not change profile in response to `USAGE_LIMIT`: Colab prohibits using multiple accounts to get around limits.

### Your own copy of the notebook

`GPU_BRIDGE_COLAB_NOTEBOOK_URL` can point to any copy of `notebooks/runner.ipynb`: on GitHub (public or private), or in your
Google Drive (`https://colab.research.google.com/drive/<id>`). The notebook only bootstraps; the code travels with each job.

## Choosing a GPU

Set `runtime.gpu` in the job file, or override it with `--gpu`:

| value | card | plan |
|---|---|---|
| `T4` *(default)* | Tesla T4, 16 GB | free or paid |
| `L4` | L4, 24 GB | paid |
| `G4` | RTX PRO 6000, 96 GB | paid |
| `A100`, `H100` | AI cards without ray-tracing cores | paid |
| `none` | allow a CPU-only runtime | – |

Paid types spend compute units, so each must be listed in `GPU_BRIDGE_PAID_GPUS` first. A T4 also spends compute units on a
paid plan. The bridge can't see prices; `metrics.runtimeSeconds` is the basis for an estimate.

Each type has its own notebook (`runner-<gpu>.ipynb`), which must be on GitHub where the notebook URL points. A custom
notebook, e.g. on Drive, keeps its saved GPU. Colab can assign a different GPU than requested; the job then stops with
`GPU_MISMATCH` before doing any work.

## How it works

1. Inputs, the runner and the workload's code go to your bucket. A manifest lists **signed URLs only**: Colab never sees
   credentials.
2. Chrome opens the runner notebook, whose metadata requests the GPU, writes the manifest URL into its first code cell, and
   clicks **Runtime → Run all**. It answers the "not authored by Google" prompt and detects GPU, quota and captcha dialogs.
3. The runner checks the GPU, runs the workload, sends a heartbeat every 15 s, uploads the outputs, and **releases the
   runtime**.
4. The bridge downloads the outputs and deletes the job's files from the bucket. If a runtime is lost they stay until the
   bucket's lifecycle rule removes them, so keep the 7-day rule. They include reference recordings and text.

## Limits

- Free T4s are **not guaranteed**. Availability and quota vary, so expect occasional `NO_GPU` or `USAGE_LIMIT`.
- Sessions can be reclaimed. Keep jobs under about an hour.
- Every job installs its software again: about 350 MB for Blender, several GB for GPT-SoVITS. Colab is a poor fit for many
  short lines of speech.

## Errors

| code | what to do |
|---|---|
| `NOT_SIGNED_IN` | a person runs `gpu-bridge colab login` |
| `BROWSER` | close the Chrome window left open by the login; check `GPU_BRIDGE_CHROME_DEBUG_PORT` |
| `CAPTCHA` | a person completes the check in the Chrome window |
| `STARTUP_TIMEOUT`, `COLAB_UI` | look at `<job id>.colab.png` in the bridge's `logs` folder: Colab may have shown an unexpected dialog |
| `NO_GPU` | retry later or choose another GPU |
| `GPU_MISMATCH` | check the plan and compute units, or choose another GPU |
| `USAGE_LIMIT` | wait, usually up to a day. Don't switch accounts |
| `STORAGE`, `CONFIG` | `gpu-bridge colab check`; fix `.env` or the bucket's permissions |

## Terms

Checked on 2027-01-01 and 2027-01-02 against the [FAQ](https://research.google.com/colaboratory/faq.html) and the
[terms](https://research.google.com/colaboratory/tos_v5.html). This is not legal advice.

**Serving others.** API clients can't use Colab unless you allow it
(`gpu-bridge client add NAME --backend local --backend colab`), because:

- The FAQ disallows "web service offerings not related to interactive compute with Colab" and "creating deepfakes" on
  **all** tiers, paid ones included.
- The terms disallow giving "direct or indirect access to Colab to any third party".

Use Colab for your own occasional jobs and tests, through the command line, MCP or a client you run yourself
([how to](CLIENT_GUIDE.md#testing-with-colab)). Use `local` or a VM for anything that serves other people.

**Your own jobs.**

- Neither page mentions browser automation or batch rendering, so neither clearly allows this tool.
- The free tier disallows "bypassing the notebook UI to interact primarily via a web UI" and remote control such as SSH
  shells and remote desktops. Google may read these as covering this tool, and can terminate such runtimes without warning.
- All tiers disallow "using multiple accounts to work around access or resource usage restrictions".
- The FAQ says a paid plan with a positive compute unit balance removes the free-tier restrictions.
