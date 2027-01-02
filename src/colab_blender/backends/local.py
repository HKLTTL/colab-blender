"""Local backend: run the same worker against a local Blender (for development, CI, or a local GPU)."""

from __future__ import annotations

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..config import Config
from ..jobs import CBError, JobRecord
from ..notebook import WORKER_DIR


def find_blender(cfg: Config) -> str:
    if cfg.local_blender_path and os.path.isfile(cfg.local_blender_path):
        return cfg.local_blender_path
    exe = shutil.which("blender")
    if exe:
        return exe
    patterns = [
        str(Path.cwd() / ".cache" / "blender" / "*" / "blender.exe"),
        str(Path.cwd() / ".cache" / "blender" / "*" / "blender"),
        r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    raise CBError("CONFIG", "No local Blender found",
                  "Set LOCAL_BLENDER_PATH in .env, or put blender on PATH.")


def spawn_tree(cmd: list[str], **kw) -> subprocess.Popen:
    """Popen whose whole process tree can be stopped with kill_tree."""
    if sys.platform != "win32":
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def kill_tree(proc: subprocess.Popen) -> None:
    """Stop a process started by spawn_tree and its children (e.g. Blender under run_job.py)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def run(cfg: Config, job: dict, inputs: dict[str, str], rec: JobRecord, log,
        cancel: threading.Event | None = None) -> None:
    blender = find_blender(cfg)
    job_dir = cfg.state_dir / "work" / job["job_id"]
    in_dir = job_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in inputs.items():
        dst = in_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (job_dir / "job.json").write_text(json.dumps(job, indent=2), "utf-8")
    out_dir = rec.data["out_dir"]
    rec.update(state="running", stage="blender", blender=blender)
    log(f"Running locally with {blender}")
    cmd = [sys.executable, os.path.join(WORKER_DIR, "run_job.py"), "--local", "--job-dir", str(job_dir),
           "--out-dir", out_dir, "--blender", blender]
    timeout = job.get("runtime", {}).get("timeout_minutes", 60) * 60
    proc = spawn_tree(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                      encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    stopped: list[str] = []
    done = threading.Event()

    def supervise():
        deadline = time.monotonic() + timeout
        while not done.wait(0.5):
            if cancel and cancel.is_set():
                stopped.append("CANCELLED")
            elif time.monotonic() > deadline:
                stopped.append("TIMEOUT")
            if stopped:
                kill_tree(proc)
                return

    threading.Thread(target=supervise, daemon=True).start()
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            log(line, verbose=not line.startswith(("[cb", "===", "ERROR")))
        proc.wait()
    finally:  # also on Ctrl+C
        done.set()
        kill_tree(proc)
    if stopped:
        shutil.rmtree(job_dir, ignore_errors=True)
        if stopped[0] == "CANCELLED":
            rec.update(state="cancelled", error={"code": "CANCELLED", "message": "Job cancelled", "hint": ""})
        else:
            rec.update(state="failed", error={"code": "TIMEOUT", "message": f"exceeded {timeout // 60} min",
                                              "hint": "Raise runtime.timeout_minutes or lower preview settings."})
        return
    status_path = os.path.join(out_dir, "logs", "status.json")
    status = json.loads(Path(status_path).read_text("utf-8")) if os.path.exists(status_path) else {}
    rec.update(state=status.get("state", "failed" if proc.returncode else "succeeded"),
               error=status.get("error"), summary=status.get("summary"))
    shutil.rmtree(job_dir, ignore_errors=True)
