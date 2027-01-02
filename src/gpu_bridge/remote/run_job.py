"""Job runner for the GPU host. Standard library only: nothing is installed before it starts.

It knows no workload. The one it runs is the package next to it, `workload/`, whose handler.py has

    def run(task: Task) -> dict     # writes files to task.out_dir, returns a summary

Flow: manifest -> GPU check -> download inputs -> handler -> upload outputs -> final status -> release runtime

On Colab (notebooks/runner.ipynb; keep this entry point, published notebooks depend on it):
    from worker import run_job; run_job.main_colab(MANIFEST_URL)
On this host:
    python run_job.py --work-dir DIR --workload-dir DIR
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_PREFIX = "=== "
COLAB_ROOT = "/content"

# requested GPU type -> what nvidia-smi calls that card
GPU_NAMES = {"T4": r"\bT4\b", "L4": r"\bL4\b", "A100": r"\bA100\b", "G4": r"\bRTX PRO 6000\b", "H100": r"\bH100\b"}


class JobError(Exception):
    """Failure with a machine-readable code (see docs/GPU_BRIDGE.md#errors)."""

    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


# ----------------------------------------------------------------------------- transport

def http_get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def http_put(url: str, data: bytes, timeout: int = 600) -> None:
    req = urllib.request.Request(url, data=data, method="PUT",
                                 headers={"Content-Type": "application/octet-stream"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout):
                return
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


class Reporter:
    """Writes status.json + log to signed URLs (remote) or to files (this host), with a heartbeat."""

    def __init__(self, job_id: str, outputs: dict | None, log_path: str, control_url: str | None = None):
        self.job_id, self.outputs, self.log_path, self.control_url = job_id, outputs or {}, log_path, control_url
        self.state = {"job_id": job_id, "state": "starting", "stage": "boot", "started_at": _now(),
                      "progress": [], "gpu": None}
        self.noise: re.Pattern | None = None  # lines that are not worth keeping; set by the workload
        self.cancelled = threading.Event()
        self.proc: subprocess.Popen | None = None  # current command, killed on cancel even when it prints nothing
        self._stop = threading.Event()
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._log = open(log_path, "a", encoding="utf-8")
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def start(self):
        self.push()
        self._thread.start()

    def log(self, line: str):
        if self.noise and self.noise.match(line):
            return
        print(line, flush=True)
        with self._lock:
            self._log.write(line.rstrip("\n") + "\n")
            self._log.flush()

    def stage(self, stage: str):
        self.state["stage"] = stage
        self.state["progress"].append({"stage": stage, "at": _now()})
        self.log(STAGE_PREFIX + stage)
        self.push()

    def push(self, upload_log: bool = False):
        self.state["heartbeat"] = _now()
        data = json.dumps(self.state, indent=2).encode()
        try:
            if "status" in self.outputs:
                http_put(self.outputs["status"], data, timeout=30)
            else:
                with open(os.path.join(os.path.dirname(self.log_path), "status.json"), "wb") as f:
                    f.write(data)
            if upload_log and "log" in self.outputs:
                with self._lock, open(self.log_path, "rb") as f:
                    http_put(self.outputs["log"], f.read(), timeout=60)
        except Exception as e:  # never let reporting kill the job
            print(f"[status upload failed: {e}]", flush=True)

    def _beat(self):
        n = 0
        while not self._stop.wait(15):
            n += 1
            self.push(upload_log=n % 2 == 0)
            if self.control_url:
                try:
                    ctl = json.loads(http_get(self.control_url, timeout=15))
                    if ctl.get("cancel"):
                        self.cancelled.set()
                        if self.proc:
                            self.proc.kill()
                except Exception:
                    pass  # 404 until someone writes control.json

    def close(self):
        self._stop.set()
        self.push(upload_log=True)
        self._log.close()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- hardware

def gpu_info() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    name, mem, driver = [s.strip() for s in out.stdout.strip().splitlines()[0].split(",")]
    return {"name": name, "memory": mem, "driver": driver}


def check_gpu(requested: str, gpu: dict | None) -> None:
    """Stop early if the runtime has no GPU, or a different one (Colab can substitute, at a different price)."""
    if requested == "none":
        return
    if not gpu:
        raise JobError("NO_GPU", "Runtime has no GPU attached",
                       "GPUs are not always available. Retry later, or choose another runtime.gpu.")
    pattern = GPU_NAMES.get(requested)
    if pattern and not re.search(pattern, gpu["name"]):
        raise JobError("GPU_MISMATCH", f"Requested {requested}, but the runtime has {gpu['name']}",
                       "Paid GPUs need a Colab plan with compute units. Retry, or choose another runtime.gpu.")


# ----------------------------------------------------------------------------- job

class Task:
    """What a workload's handler gets."""

    def __init__(self, job: dict, in_dir: str, out_dir: str, gpu: dict | None, reporter: Reporter, install_dir: str):
        self.job, self.in_dir, self.out_dir, self.gpu = job, in_dir, out_dir, gpu
        self.install_dir = install_dir  # for software; survives between jobs on a persistent host
        self.reporter = reporter
        self.log, self.stage = reporter.log, reporter.stage
        self.error = JobError
        self.download, self.http_get = download, http_get

    def run(self, cmd, check: bool = True, cwd: str | None = None, env: dict | None = None) -> int:
        """Run a command, streaming its output into the job log; honours cancellation."""
        rep = self.reporter
        rep.log("$ " + " ".join(str(c) for c in cmd)[:400])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace", cwd=cwd, env=env)
        assert proc.stdout is not None
        rep.proc = proc
        for line in proc.stdout:
            rep.log(line.rstrip("\n"))
            if rep.cancelled.is_set():
                proc.kill()
                break
        code = proc.wait()
        rep.proc = None
        if rep.cancelled.is_set():
            raise JobError("CANCELLED", "Job cancelled by user")
        if check and code != 0:
            raise JobError("COMMAND_FAILED", f"{os.path.basename(str(cmd[0]))} exited with code {code}")
        return code


def load_handler(workload_dir: str):
    """Import `handler` from a workload folder, as the package `workload`."""
    for name in [n for n in sys.modules if n == "workload" or n.startswith("workload.")]:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location("workload", os.path.join(workload_dir, "__init__.py"),
                                                  submodule_search_locations=[workload_dir])
    assert spec and spec.loader
    package = importlib.util.module_from_spec(spec)
    sys.modules["workload"] = package
    spec.loader.exec_module(package)
    return importlib.import_module("workload.handler")


def execute(rep: Reporter, make_task, workload_dir: str, finish=None) -> bool:
    """Run one job and report its end. `finish` uploads the outputs, also those of a failed job."""
    error = None
    try:
        rep.state["summary"] = load_handler(workload_dir).run(make_task())
    except JobError as e:
        error = {"code": e.code, "message": e.message, "hint": e.hint}
        rep.log(f"ERROR [{e.code}] {e.message}")
    except Exception as e:
        error = {"code": "WORKER_CRASH", "message": f"{type(e).__name__}: {e}", "hint": "See the job log."}
        rep.log(traceback.format_exc())
    if finish:
        try:
            rep.stage("upload")
            finish()
        except Exception as e:
            rep.log(f"Upload failed: {e}")
            error = error or {"code": "UPLOAD_FAILED", "message": str(e), "hint": ""}
    if error:
        rep.state["error"] = error
    rep.state["state"] = "succeeded" if not error else "cancelled" if error["code"] == "CANCELLED" else "failed"
    rep.state["finished_at"] = _now()
    rep.close()
    return not error


def bundle(out_dir: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out_dir, arcname=".")
    return buf.getvalue()


def run_manifest(manifest: dict, root: str, install_dir: str) -> bool:
    """Run a job described by a manifest of signed URLs."""
    job, outputs = manifest["job"], manifest["outputs"]
    shutil.rmtree(root, ignore_errors=True)
    in_dir, out_dir = os.path.join(root, "in"), os.path.join(root, "out")
    os.makedirs(in_dir)
    rep = Reporter(job["job_id"], outputs, os.path.join(out_dir, "logs", "worker.log"), manifest.get("control"))
    rep.start()

    def make_task() -> Task:
        gpu = rep.state["gpu"] = gpu_info()
        rep.log(f"GPU: {gpu or 'none'}")
        check_gpu(job["runtime"]["gpu"], gpu)
        rep.stage("download_inputs")
        for rel, url in manifest["inputs"].items():
            download(url, os.path.join(in_dir, rel))
        return Task(job, in_dir, out_dir, gpu, rep, install_dir)

    return execute(rep, make_task, os.path.join(HERE, "workload"),
                   lambda: http_put(outputs["bundle"], bundle(out_dir)))


def main_colab(manifest_url: str) -> None:
    manifest = json.loads(http_get(manifest_url))
    ok = run_manifest(manifest, os.path.join(COLAB_ROOT, "gpu_bridge_job"), COLAB_ROOT)
    print(f"Job {manifest['job']['job_id']} {'succeeded' if ok else 'did not succeed'}", flush=True)
    try:
        from google.colab import runtime  # type: ignore

        print("Releasing Colab runtime…", flush=True)
        runtime.unassign()
    except Exception as e:
        print(f"(could not release runtime: {e})")


def main_here(work_dir: str, workload_dir: str) -> int:
    with open(os.path.join(work_dir, "job.json"), encoding="utf-8") as f:
        job = json.load(f)
    in_dir, out_dir = os.path.join(work_dir, "in"), os.path.join(work_dir, "out")
    rep = Reporter(job["job_id"], None, os.path.join(out_dir, "logs", "worker.log"))
    rep.start()

    def make_task() -> Task:
        gpu = rep.state["gpu"] = gpu_info()
        return Task(job, in_dir, out_dir, gpu, rep, os.path.join(os.path.expanduser("~"), ".cache", "gpu-bridge"))

    return 0 if execute(rep, make_task, workload_dir) else 1


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows code pages reject some characters
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--workload-dir", required=True)
    a = ap.parse_args()
    sys.exit(main_here(a.work_dir, a.workload_dir))
