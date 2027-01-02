"""Runs one job on Colab: bucket hand-off, and your signed-in Chrome running the runner notebook."""

from __future__ import annotations

import datetime as dt
import json
import tarfile
import time
from pathlib import Path

from ...context import Plan, RunContext
from ...errors import BridgeError
from ...storage import Storage
from ..base import runner_bundle
from .browser import ColabSession
from .config import ColabConfig
from .notebook import PARAM_MARKER, param_cell_text

STARTUP_TIMEOUT_S = 8 * 60       # Run all -> first worker heartbeat
STALE_HEARTBEAT_S = 4 * 60       # worker went silent -> look for disconnects
LOST_HEARTBEAT_S = 10 * 60       # give up
CANCEL_GRACE_S = 90              # cancel requested -> worker confirms (it checks every 15 s)
FINAL = ("succeeded", "failed", "cancelled")


def prepare(st: Storage, remote_dir: Path, plan: Plan, ctx: RunContext) -> str:
    """Upload inputs and code, write the manifest. Returns its signed URL."""
    jid = plan.job["job_id"]
    ctx.log(f"Uploading {len(plan.inputs)} input file(s) to {st.url}/jobs/{jid}/")
    try:
        for rel, path in plan.inputs.items():
            st.upload_file(jid, f"in/{rel}", path)
        st.upload_bytes(jid, "in/worker.tar.gz", runner_bundle(remote_dir))
        manifest = {
            "job": plan.job,
            "inputs": {rel: st.sign(jid, f"in/{rel}") for rel in plan.inputs},
            "worker_bundle": st.sign(jid, "in/worker.tar.gz"),
            "outputs": {k: st.sign(jid, f"out/{f}", "PUT") for k, f in
                        (("status", "status.json"), ("log", "log.txt"), ("bundle", "outputs.tar.gz"))},
            "control": st.sign(jid, "control.json"),
        }
        st.upload_bytes(jid, "manifest.json", json.dumps(manifest).encode(), "application/json")
        return st.sign(jid, "manifest.json")
    except Exception as e:
        raise BridgeError("STORAGE", f"Upload to the bucket failed: {e}",
                          "Check the bucket name and that the service account has Storage Object Admin.") from e


def _age_s(iso: str | None) -> float:
    if not iso:
        return 1e9
    return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(iso)).total_seconds()


def run(cfg: ColabConfig, remote_dir: Path, plan: Plan, out_dir: Path, ctx: RunContext) -> dict:
    """Run one job in a fresh runtime. Returns the runner's final status; the outputs are in `out_dir`."""
    st = Storage(cfg.settings)
    ctx.progress(stage="upload_inputs")
    manifest_url = prepare(st, remote_dir, plan, ctx)
    gpu = plan.job["runtime"]["gpu"]
    allow_cpu = gpu == "none"
    screenshot = str(out_dir / "logs" / "colab.png")
    ctx.progress(stage="open_colab")
    with ColabSession(cfg, ctx.log) as cs:
        try:
            ctx.log(f"Profile: {cfg.profile}, requested GPU: {gpu}")
            cs.open_notebook(gpu)
            cs.inject_manifest(param_cell_text(manifest_url), PARAM_MARKER)
            cs.check_accelerator()  # only logged: the runner verifies the GPU itself
            if ctx.cancel.is_set():
                raise BridgeError("CANCELLED", "Cancelled before the runtime started")
            cs.run_all()
            ctx.progress(stage="start_runtime")
            status = _wait(cs, st, plan.job["job_id"], out_dir, ctx, allow_cpu)
        except BridgeError:
            cs.screenshot(screenshot)
            raise
        if status["state"] != "succeeded":
            cs.screenshot(screenshot)
    _fetch(st, plan.job["job_id"], out_dir, ctx)
    return status


def _wait(cs: ColabSession, st: Storage, jid: str, out_dir: Path, ctx: RunContext, allow_cpu: bool) -> dict:
    """Poll until the runner reports the end. The bridge's worker enforces the job's time limit through ctx.cancel."""
    t0 = time.time()
    cancel_sent = None
    last_stage = None
    polls = 0
    while True:
        cs.handle_dialogs(allow_cpu)
        status = st.read_json(jid, "out/status.json")
        if status:
            if status.get("stage") != last_stage:
                last_stage = status.get("stage")
                ctx.log(f"Runner stage: {last_stage}" + (f" (GPU: {status['gpu']['name']})" if status.get("gpu") else ""))
                ctx.progress(stage=last_stage, gpu=status.get("gpu"))
            if status.get("state") in FINAL:
                return status
            age = _age_s(status.get("heartbeat"))
            if age > LOST_HEARTBEAT_S:
                raise BridgeError("RUNTIME_LOST", f"No heartbeat from Colab for {int(age)} s",
                                  "The runtime was probably reclaimed. Submit the job again.")
            if age > STALE_HEARTBEAT_S:
                ctx.log(f"Heartbeat is {int(age)} s old; checking the Colab tab…")
            if polls % 3 == 0:
                _mirror_log(st, jid, out_dir)
            polls += 1
        elif time.time() - t0 > STARTUP_TIMEOUT_S:
            raise BridgeError("STARTUP_TIMEOUT", "The notebook did not start the runner in time",
                              "See the colab.png screenshot next to the job log. Common causes: GPU unavailable, "
                              "sign-in expired, unexpected dialog.")
        if ctx.cancel.is_set():
            if cancel_sent is None:
                ctx.log("Cancelling…")
                st.request_cancel(jid)
                cancel_sent = time.time()
            elif time.time() - cancel_sent > CANCEL_GRACE_S:
                raise BridgeError("CANCELLED", "Stopped, but the Colab runner did not confirm",
                                  "Check Colab's Runtime > Manage sessions: the runtime may still be active.")
            time.sleep(5)
        else:
            ctx.cancel.wait(10)


def _mirror_log(st: Storage, jid: str, out_dir: Path) -> None:
    """Keep the runner's log readable here, while the job runs and when it is lost."""
    text = st.read_text(jid, "out/log.txt")
    if text:
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        (out_dir / "logs" / "worker.log").write_text(text, "utf-8")


def _fetch(st: Storage, jid: str, out_dir: Path, ctx: RunContext) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / "outputs.tar.gz"
    if not st.download(jid, "out/outputs.tar.gz", str(bundle)):
        ctx.log("No output bundle was uploaded")
        _mirror_log(st, jid, out_dir)
        return
    with tarfile.open(bundle) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(out_dir, filter="data")
        else:
            tar.extractall(out_dir)
    bundle.unlink()
