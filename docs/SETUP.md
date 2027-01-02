# Setup (one time, about 15 minutes)

You need: Python 3.10+, Google Chrome (or Edge), a Google account for Colab, and a Google Cloud
project for the storage bucket. Usage fits in the GCS free tier (5 GB in us-central1, us-east1
or us-west1).

## 1. Install

```bash
git clone https://github.com/philip-tsoi-hklttl/colab-blender.git
cd colab-blender
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[mcp]"
cb init                                            # creates .env and secrets/
```

## 2. Storage bucket + service account

With the [gcloud CLI](https://cloud.google.com/sdk/docs/install), or do the same in the Cloud Console:

```bash
PROJECT=your-project-id
BUCKET=$PROJECT-colab-blender
gcloud config set project $PROJECT
gcloud storage buckets create gs://$BUCKET --location=us-central1 --uniform-bucket-level-access
# auto-delete job files after 7 days
echo '{"rule":[{"action":{"type":"Delete"},"condition":{"age":7}}]}' > /tmp/lc.json
gcloud storage buckets update gs://$BUCKET --lifecycle-file=/tmp/lc.json

gcloud iam service-accounts create colab-blender --display-name="colab-blender"
gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
  --member="serviceAccount:colab-blender@$PROJECT.iam.gserviceaccount.com" --role="roles/storage.objectAdmin"
gcloud iam service-accounts keys create secrets/colab-blender-sa.json \
  --iam-account=colab-blender@$PROJECT.iam.gserviceaccount.com
```

Console route: **Cloud Storage → Create bucket**. Then **IAM → Service accounts → Create**,
grant it *Storage Object Admin* on the bucket (bucket → Permissions → Grant access), and use
**Keys → Add key → JSON** to save the key as `secrets/colab-blender-sa.json`.

If your organisation blocks service-account keys (`iam.disableServiceAccountKeyCreation`),
create the project outside that org, or ask an admin for an exception for this project. The key
is needed to sign the URLs the notebook uses.

Fill in `.env`:

```ini
GCP_PROJECT_ID=your-project-id
GCS_BUCKET=your-project-id-colab-blender
GOOGLE_APPLICATION_CREDENTIALS=./secrets/colab-blender-sa.json
```

The key stays on your machine. `secrets/` and `.env` are git-ignored.

## 3. Sign in to Colab once

```bash
cb login
```

A Chrome window opens on a **dedicated profile** (`~/.colab-blender/chrome-profile`):
1. Sign in to the Google account whose free Colab quota you want to use.
2. The runner notebook opens. If the repo is **private**, Colab asks you to authorise GitHub
   (tick *include private repos*). If it's public there's nothing to do.
3. Close the window.

### More than one Google account

```bash
cb profile add work
cb login --profile work
cb doctor --colab --profile work
```

See [Account profiles](WORKFLOW.md#account-profiles).

## 4. Verify

```bash
cb doctor --colab
cb run examples/wooden_chair/job.yaml
```

The first run takes longer: Colab boot, then the Blender download of about 350 MB, which takes
around 30 seconds on Colab.

## Optional: local Blender for fast iteration

Install Blender 4.5 LTS and set `LOCAL_BLENDER_PATH` in `.env`, or put `blender` on PATH. Then
run `cb run job.yaml --backend local`.

## Using your own copy of the notebook

`COLAB_NOTEBOOK_URL` can point to any copy of `notebooks/runner.ipynb`: GitHub (public or
private), or a copy in your Google Drive (`https://colab.research.google.com/drive/<id>`).
The notebook only bootstraps; the worker code is uploaded with each job.
