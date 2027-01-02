"""Job runner for the GPU host (Colab), also used by the `local` backend.

Standard library only (Colab: no installs needed before this starts). Flow:
  manifest -> GPU check -> download inputs -> install Blender -> [generate mesh]
  -> blender pipeline (or another workload, chosen by job["workload"]) -> bundle outputs -> upload -> final status -> release runtime

Colab invocation (from notebooks/runner.ipynb):
    from worker import run_job; run_job.main_colab(MANIFEST_URL)
Local invocation:
    python run_job.py --local --job-dir DIR --out-dir OUT --blender /path/to/blender
"""

from __future__ import annotations

import argparse
import datetime as dt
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
PIPELINE_MAIN = os.path.join(HERE, "pipeline", "main.py")
NOISY = re.compile(r"^(Fra:\d+|\s*\| ?Sample|.*Remaining:|.*Synchronizing|.*Updating |.*Loading render kernels)")


# runtime.gpu -> what nvidia-smi calls that card
GPU_NAMES = {"T4": r"\bT4\b", "L4": r"\bL4\b", "A100": r"\bA100\b", "H100": r"\bH100\b", "G4": r"\bRTX PRO 6000\b"}


class JobError(Exception):
    """Failure with a machine-readable code (see docs/WORKFLOW.md#error-codes)."""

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
    """Writes status.json + log to signed URLs (Colab) or to files (local), with a heartbeat."""

    def __init__(self, job_id: str, outputs: dict | None, log_path: str, control_url: str | None = None):
        self.job_id, self.outputs, self.log_path, self.control_url = job_id, outputs or {}, log_path, control_url
        self.state = {"job_id": job_id, "state": "starting", "stage": "boot", "started_at": _now(),
                      "progress": [], "gpu": None}
        self.cancelled = threading.Event()
        self.proc: subprocess.Popen | None = None  # current command, killed on cancel even when it prints nothing
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._log = open(log_path, "a", encoding="utf-8")
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def start(self):
        self.push()
        self._thread.start()

    def log(self, line: str, echo: bool = True):
        if echo:
            print(line, flush=True)
        if not NOISY.match(line):
            with self._lock:
                self._log.write(line.rstrip("\n") + "\n")
                self._log.flush()

    def stage(self, stage: str, **extra):
        self.state["stage"] = stage
        self.state["progress"].append({"stage": stage, "at": _now()})
        self.state.update(extra)
        self.log(f"=== {stage}")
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


# ----------------------------------------------------------------------------- environment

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


def check_gpu(requested: str, gpu: dict | None, require_gpu: bool = True) -> None:
    """Stop early if Colab assigned no GPU, or a different one (it can substitute, at a different price)."""
    if not gpu:
        if require_gpu:
            raise JobError("NO_GPU", "Runtime has no GPU attached",
                           "GPUs are not always available. Retry later, choose another runtime.gpu, or set it to none.")
        return
    pattern = GPU_NAMES.get(requested)
    if pattern and not re.search(pattern, gpu["name"]):
        raise JobError("GPU_MISMATCH", f"Requested {requested}, but Colab assigned {gpu['name']}",
                       "Paid GPUs need a Colab plan with compute units. Retry, choose another runtime.gpu, "
                       "or use runtime.gpu: any to accept whatever the notebook gets.")


def optix_available() -> bool:
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return False
    return "libnvoptix.so" in out


def resolve_blender_url(series: str) -> tuple[str, str]:
    index = http_get(f"https://download.blender.org/release/Blender{series}/").decode()
    pat = re.compile(rf"blender-({re.escape(series)}\.\d+)-linux-x64\.tar\.xz")
    versions = sorted(set(pat.findall(index)), key=lambda v: [int(x) for x in v.split(".")])
    if not versions:
        raise JobError("BLENDER_DOWNLOAD", f"No Linux build found for Blender {series}")
    v = versions[-1]
    return v, f"https://download.blender.org/release/Blender{series}/blender-{v}-linux-x64.tar.xz"


def install_blender(series: str, rep: Reporter, root: str = "/content") -> str:
    version, url = resolve_blender_url(series)
    target = os.path.join(root, f"blender-{version}-linux-x64")
    exe = os.path.join(target, "blender")
    if os.path.exists(exe):
        rep.log(f"Blender {version} already installed")
        return exe
    rep.log(f"Installing Blender {version} from {url}")
    run_cmd(["bash", "-lc", "apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive "
             "apt-get -qq install -y libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 "
             "libsm6 libegl1 >/dev/null 2>&1 || true"], rep, check=False)
    tarball = os.path.join(root, os.path.basename(url))
    download(url, tarball)
    run_cmd(["tar", "-xf", tarball, "-C", root], rep)
    os.remove(tarball)
    return exe


def run_cmd(cmd, rep: Reporter, check: bool = True, cwd: str | None = None, env: dict | None = None) -> int:
    """Run a subprocess, streaming its output into the job log; honours cancellation."""
    rep.log("$ " + " ".join(str(c) for c in cmd)[:400])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            errors="replace", cwd=cwd, env=env)
    assert proc.stdout is not None
    rep.proc = proc
    for line in proc.stdout:
        rep.log(line.rstrip("\n"), echo=not NOISY.match(line))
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


# ----------------------------------------------------------------------------- job

def execute(job: dict, in_dir: str, out_dir: str, blender: str, rep: Reporter, device: str | None) -> dict:
    src = job["source"]
    if src["type"] == "generate":
        rep.stage("generate")
        sys.path.insert(0, os.path.dirname(HERE))
        from worker.generate import generate_mesh  # heavy deps, imported lazily

        mesh_path = generate_mesh(src, in_dir, os.path.join(out_dir, "generation"), rep.log)
        src["generated_mesh"] = os.path.relpath(mesh_path, in_dir)

    job.setdefault("runtime", {})["cycles_device"] = device
    job_path = os.path.join(in_dir, "_job.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)

    rep.stage("blender")
    code = run_cmd([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", PIPELINE_MAIN,
                    "--", "--job", job_path, "--in-dir", in_dir, "--out-dir", out_dir], rep, check=False)
    report_path = os.path.join(out_dir, "report.json")
    report = json.load(open(report_path, encoding="utf-8")) if os.path.exists(report_path) else {}
    if code != 0:
        raise JobError("PIPELINE_ERROR", report.get("error") or f"Blender exited with code {code}",
                       "See logs/worker.log for the Blender traceback. For script sources, fix the build script.")
    return report


def execute_gpt_sovits(job: dict, in_dir: str, out_dir: str, rep: Reporter, home: str = "/content/gpt-sovits") -> dict:
    """Install the pinned GPT-SoVITS runtime in its own venv and synthesise one line to out_dir/speech.wav."""
    from worker.gpt_sovits import setup

    rep.stage("install_gpt_sovits")
    try:
        setup.install(home, "cuda", rep.log, lambda cmd: run_cmd(cmd, rep))
    except (setup.SetupError, urllib.error.URLError, OSError) as e:
        raise JobError("SETUP_FAILED", f"GPT-SoVITS setup failed: {e}", "See logs/worker.log.") from e

    req = dict(job["tts"], out=os.path.join(out_dir, "speech.wav"))
    for key in ("ref_audio", "gpt_weights", "sovits_weights"):
        if req.get(key):
            req[key] = os.path.join(in_dir, req[key])
    req_path, res_path = os.path.join(in_dir, "_request.json"), os.path.join(in_dir, "_result.json")
    with open(req_path, "w", encoding="utf-8") as f:
        json.dump(req, f)
    rep.stage("synthesize")
    run_cmd([setup.venv_python(home), os.path.join(HERE, "gpt_sovits", "infer.py"), "--repo", setup.repo_dir(home),
             "--device", "cuda", "--request", req_path, "--result", res_path], rep, check=False)
    if not os.path.exists(res_path):
        raise JobError("SYNTHESIS_FAILED", "The inference process stopped without a result", "See logs/worker.log.")
    with open(res_path, encoding="utf-8") as f:
        res = json.load(f)
    if not res.pop("ok"):
        raise JobError(res["code"], res["message"])
    return res


def summarise(report: dict) -> dict:
    lod0 = report.get("lod0", {})
    return {
        "passed": report.get("passed"),
        "triangles": lod0.get("triangles"),
        "dimensions_m": lod0.get("dimensions_m"),
        "failed_checks": [c["id"] for c in report.get("checks", []) if c["status"] == "fail"],
        "warnings": [c["id"] for c in report.get("checks", []) if c["status"] == "warn"],
    }


def bundle(out_dir: str) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(out_dir, arcname=".")
    return buf.getvalue()


def main_colab(manifest_url: str) -> None:
    manifest = json.loads(http_get(manifest_url))
    job, outputs = manifest["job"], manifest["outputs"]
    root = "/content/cb_job"
    shutil.rmtree(root, ignore_errors=True)
    in_dir, out_dir = os.path.join(root, "in"), os.path.join(root, "out")
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    rep = Reporter(job["job_id"], outputs, os.path.join(out_dir, "logs", "worker.log"), manifest.get("control"))
    rep.start()
    ok = False
    try:
        gpu = gpu_info()
        rep.state["gpu"] = gpu
        rep.log(f"GPU: {gpu or 'none'}")
        check_gpu(job.get("runtime", {}).get("gpu", "any"), gpu, manifest.get("require_gpu", True))
        device = job.get("runtime", {}).get("cycles_device") or (
            ("OPTIX" if optix_available() else "CUDA") if gpu else None)

        rep.stage("download_inputs")
        for rel, url in manifest["inputs"].items():
            download(url, os.path.join(in_dir, rel))

        workload = job.get("workload", "blender")
        if workload == "gpt-sovits":
            rep.state["summary"] = execute_gpt_sovits(job, in_dir, out_dir, rep)
        elif workload == "blender":
            rep.stage("install_blender")
            blender = install_blender(manifest.get("blender_version", "4.5"), rep)
            report = execute(job, in_dir, out_dir, blender, rep, device)
            rep.state["summary"] = summarise(report)
        else:
            raise JobError("UNSUPPORTED_WORKLOAD", f"This worker cannot run workload {workload!r}")
        ok = True
    except JobError as e:
        rep.state["error"] = {"code": e.code, "message": e.message, "hint": e.hint}
        rep.log(f"ERROR [{e.code}] {e.message}")
    except Exception as e:
        rep.state["error"] = {"code": "WORKER_CRASH", "message": f"{type(e).__name__}: {e}",
                              "hint": "Unexpected worker failure; see logs/worker.log."}
        rep.log(traceback.format_exc())
    finally:
        try:
            rep.stage("upload")
            shutil.copy(os.path.join(in_dir, "_job.json"), os.path.join(out_dir, "job.json")) \
                if os.path.exists(os.path.join(in_dir, "_job.json")) else None
            http_put(outputs["bundle"], bundle(out_dir))
            rep.state["bundle_uploaded"] = True
        except Exception as e:
            rep.log(f"Upload failed: {e}")
            rep.state.setdefault("error", {"code": "UPLOAD_FAILED", "message": str(e), "hint": ""})
        rep.state["state"] = "succeeded" if ok and "error" not in rep.state else (
            "cancelled" if rep.state.get("error", {}).get("code") == "CANCELLED" else "failed")
        rep.state["finished_at"] = _now()
        rep.close()
    print(f"Job {job['job_id']} {rep.state['state']}", flush=True)
    if manifest.get("release_runtime", True):
        try:
            from google.colab import runtime  # type: ignore

            print("Releasing Colab runtime…", flush=True)
            runtime.unassign()
        except Exception as e:
            print(f"(could not release runtime: {e})")


def main_local(job_dir: str, out_dir: str, blender: str) -> int:
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
        job = json.load(f)
    in_dir = os.path.join(job_dir, "in")
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    rep = Reporter(job["job_id"], None, os.path.join(out_dir, "logs", "worker.log"))
    rep.start()
    ok = False
    try:
        gpu = gpu_info()
        rep.state["gpu"] = gpu
        report = execute(job, in_dir, out_dir, blender, rep, job.get("runtime", {}).get("cycles_device"))
        rep.state["summary"] = summarise(report)
        ok = True
    except JobError as e:
        rep.state["error"] = {"code": e.code, "message": e.message, "hint": e.hint}
        rep.log(f"ERROR [{e.code}] {e.message}")
    except Exception as e:
        rep.state["error"] = {"code": "WORKER_CRASH", "message": f"{type(e).__name__}: {e}", "hint": ""}
        rep.log(traceback.format_exc())
    rep.state["state"] = "succeeded" if ok else "failed"
    rep.state["finished_at"] = _now()
    rep.close()
    shutil.copy(os.path.join(in_dir, "_job.json"), os.path.join(out_dir, "job.json")) \
        if os.path.exists(os.path.join(in_dir, "_job.json")) else None
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-url")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--job-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--blender")
    a = ap.parse_args()
    if a.local:
        sys.exit(main_local(a.job_dir, a.out_dir, a.blender))
    main_colab(a.manifest_url)
