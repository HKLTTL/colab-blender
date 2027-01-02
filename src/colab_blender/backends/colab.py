"""Colab backend: GCS hand-off + your signed-in Chrome running the runner notebook on a Colab GPU."""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time

from ..browser import ColabSession
from ..config import Config
from ..jobs import CBError, JobRecord, extract_bundle
from ..notebook import PARAM_MARKER, param_cell_text, worker_bundle
from ..storage import Storage

STARTUP_TIMEOUT_S = 8 * 60       # Run all -> first worker heartbeat
STALE_HEARTBEAT_S = 4 * 60       # worker went silent -> look for disconnects
LOST_HEARTBEAT_S = 10 * 60       # give up
CANCEL_GRACE_S = 90              # cancel requested -> worker confirms (it checks every 15 s)


def prepare(cfg: Config, job: dict, inputs: dict[str, str], log) -> tuple[Storage, str]:
    """Upload inputs + worker, write the manifest. Returns (storage, signed manifest URL)."""
    miss = cfg.missing_for_colab()
    if miss:
        raise CBError("CONFIG", "Missing configuration: " + ", ".join(miss), "Edit .env, then run `cb doctor`.")
    try:
        st = Storage(cfg)
    except Exception as e:
        raise CBError("STORAGE", f"Could not create GCS client: {e}", "Check GOOGLE_APPLICATION_CREDENTIALS.") from e
    jid = job["job_id"]
    log(f"Uploading {len(inputs)} input file(s) to gs://{cfg.gcs_bucket}/{st.key(jid, '')}")
    try:
        for rel, path in inputs.items():
            st.upload_file(jid, f"in/{rel}", path)
        st.upload_bytes(jid, "in/worker.tar.gz", worker_bundle())
        manifest = {
            "job_id": jid,
            "job": job,
            "inputs": {rel: st.sign(jid, f"in/{rel}") for rel in inputs},
            "worker_bundle": st.sign(jid, "in/worker.tar.gz"),
            "outputs": {k: st.sign(jid, f"out/{f}", "PUT") for k, f in
                        (("status", "status.json"), ("log", "log.txt"), ("bundle", "outputs.tar.gz"))},
            "control": st.sign(jid, "control.json"),
            "blender_version": job["runtime"].get("blender_version") or cfg.blender_version,
            "require_gpu": job["runtime"].get("gpu", "T4") != "none",
            "release_runtime": job["runtime"].get("release_runtime", True),
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        st.upload_bytes(jid, "manifest.json", json.dumps(manifest).encode(), "application/json")
        return st, st.sign(jid, "manifest.json")
    except CBError:
        raise
    except Exception as e:
        raise CBError("STORAGE", f"GCS upload failed: {e}",
                      "Check the bucket name and that the service account has Storage Object Admin.") from e


def _age_s(iso: str | None) -> float:
    if not iso:
        return 1e9
    return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(iso)).total_seconds()


def run(cfg: Config, job: dict, inputs: dict[str, str], rec: JobRecord, log,
        cancel: threading.Event | None = None) -> None:
    """Run one job in a fresh Colab runtime. `cancel` lets a supervising thread stop it."""
    cancel = cancel or threading.Event()
    st, manifest_url = prepare(cfg, job, inputs, log)
    jid = job["job_id"]
    rec.update(state="launching", gcs_prefix=f"gs://{cfg.gcs_bucket}/{st.key(jid, '')}")
    gpu = job["runtime"].get("gpu", "T4")
    allow_cpu = gpu == "none"
    timeout_s = job["runtime"].get("timeout_minutes", 60) * 60
    out_dir = rec.data["out_dir"]

    with ColabSession(cfg, log) as cs:
        try:
            log(f"Profile: {cfg.profile}, requested GPU: {gpu}")
            cs.open_notebook(gpu)
            cs.inject_manifest(param_cell_text(manifest_url), PARAM_MARKER)
            acc = cs.check_accelerator()
            if not allow_cpu and acc.get("accelerator") not in (None, "", "GPU"):
                log(f"Warning: notebook accelerator is {acc}; the worker will verify the GPU itself")
            if cancel.is_set():
                raise CBError("CANCELLED", "Cancelled before the runtime started")
            cs.run_all()
            rec.update(state="starting")
            status = _wait(cs, st, jid, rec, log, allow_cpu, timeout_s, cancel)
        except CBError:
            cs.screenshot(os.path.join(out_dir, "logs", "colab.png"))
            raise
        if status.get("state") != "succeeded":
            cs.screenshot(os.path.join(out_dir, "logs", "colab.png"))

    _fetch(st, jid, out_dir, log)
    rec.update(state=status.get("state", "failed"), error=status.get("error"), summary=status.get("summary"),
               gpu=status.get("gpu"))


def _wait(cs: ColabSession, st: Storage, jid: str, rec: JobRecord, log, allow_cpu: bool, timeout_s: int,
          cancel: threading.Event) -> dict:
    t0 = time.time()
    cancel_sent = None
    last_stage = None
    while True:
        cs.handle_dialogs(allow_cpu)
        status = st.read_json(jid, "out/status.json")
        elapsed = time.time() - t0
        if status:
            if status.get("stage") != last_stage:
                last_stage = status.get("stage")
                log(f"Worker stage: {last_stage}" + (f" (GPU: {status['gpu']['name']})" if status.get("gpu") else ""))
                rec.update(state="running", stage=last_stage, gpu=status.get("gpu"))
            if status.get("state") in ("succeeded", "failed", "cancelled"):
                if status.get("error"):
                    log(f"Worker error [{status['error'].get('code')}]: {status['error'].get('message')}")
                return status
            age = _age_s(status.get("heartbeat"))
            if age > LOST_HEARTBEAT_S:
                raise CBError("RUNTIME_LOST", f"No heartbeat from Colab for {int(age)} s",
                              "The runtime was probably reclaimed (free tier). Retry the job.")
            if age > STALE_HEARTBEAT_S:
                log(f"Heartbeat is {int(age)} s old; checking the Colab tab…")
        elif elapsed > STARTUP_TIMEOUT_S:
            raise CBError("STARTUP_TIMEOUT", "The notebook did not start the worker in time",
                          "See logs/colab.png. Common causes: GPU unavailable, sign-in expired, unexpected dialog.")
        if elapsed > timeout_s:
            st.upload_bytes(jid, "control.json", b'{"cancel": true}', "application/json")
            raise CBError("TIMEOUT", f"Job exceeded runtime.timeout_minutes ({timeout_s // 60})",
                          "Raise runtime.timeout_minutes or reduce previews/texture size.")
        if cancel.is_set():
            if cancel_sent is None:
                log("Cancelling…")
                st.upload_bytes(jid, "control.json", b'{"cancel": true}', "application/json")
                cancel_sent = time.time()
            elif time.time() - cancel_sent > CANCEL_GRACE_S:
                raise CBError("CANCELLED", "Cancelled, but the Colab worker did not confirm",
                              "Check Colab's Runtime > Manage sessions: the runtime may still be active.")
            time.sleep(5)
        else:
            cancel.wait(10)


def _fetch(st: Storage, jid: str, out_dir: str, log) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, "outputs.tar.gz")
    if st.download(jid, "out/outputs.tar.gz", tar_path):
        extract_bundle(tar_path, out_dir)
        log(f"Outputs downloaded to {out_dir}")
    else:
        log("No output bundle was uploaded")
        text = st.read_text(jid, "out/log.txt")
        if text:
            os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
            with open(os.path.join(out_dir, "logs", "worker.log"), "w", encoding="utf-8") as f:
                f.write(text)


def fetch(cfg: Config, rec: JobRecord, log) -> dict | None:
    """Re-sync a job from GCS (used by `cb status` / `cb fetch` for detached or interrupted runs)."""
    st = Storage(cfg)
    jid = rec.data["job_id"]
    status = st.read_json(jid, "out/status.json")
    if status and status.get("state") in ("succeeded", "failed", "cancelled"):
        if not os.path.exists(os.path.join(rec.data["out_dir"], "report.json")):
            _fetch(st, jid, rec.data["out_dir"], log)
        rec.update(state=status["state"], error=status.get("error"), summary=status.get("summary"),
                   gpu=status.get("gpu"))
    return status


def cancel(cfg: Config, job_id: str) -> None:
    Storage(cfg).upload_bytes(job_id, "control.json", b'{"cancel": true}', "application/json")
