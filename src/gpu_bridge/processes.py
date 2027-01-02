"""Child processes on this host, including the runner that backends ship elsewhere."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

from .context import Plan, RunContext
from .errors import BridgeError
from .remote import run_job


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


def spawn_detached(cmd: list[str], log_path: Path, env: dict[str, str]) -> None:
    """Start a process that outlives this one."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        kw = {"stdin": subprocess.DEVNULL, "stdout": log, "stderr": log, "env": {**os.environ, **env}}
        if sys.platform != "win32":
            subprocess.Popen(cmd, start_new_session=True, **kw)
            return
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        try:  # leave the job object in which some MCP clients kill the server and all its children
            subprocess.Popen(cmd, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, **kw)
        except PermissionError:  # the job object does not allow that
            subprocess.Popen(cmd, creationflags=flags, **kw)


def run_here(remote_dir: Path, plan: Plan, work: Path, ctx: RunContext) -> dict:
    """Run a job with the remote runner on this host. Returns the workload's summary."""
    in_dir, out_dir = work / "in", work / "out"
    for rel, src in plan.inputs.items():
        (in_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, in_dir / rel)
    (work / "job.json").write_text(json.dumps(plan.job), "utf-8")
    proc = spawn_tree([sys.executable, run_job.__file__, "--work-dir", str(work), "--workload-dir", str(remote_dir)],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    done = threading.Event()

    def supervise():
        while not done.wait(0.25):
            if ctx.cancel.is_set():
                kill_tree(proc)
                return

    threading.Thread(target=supervise, daemon=True).start()
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            ctx.log(line)
            if line.startswith(run_job.STAGE_PREFIX):
                ctx.progress(stage=line.removeprefix(run_job.STAGE_PREFIX))
        proc.wait()
    finally:
        done.set()
        kill_tree(proc)
    if ctx.cancel.is_set():
        raise BridgeError("CANCELLED", "Stopped")
    try:
        status = json.loads((out_dir / "logs" / "status.json").read_text("utf-8"))
    except (OSError, ValueError) as e:
        raise BridgeError("WORKER_CRASH", f"The runner exited with code {proc.returncode}", "See the job log.") from e
    return finished(status)


def finished(status: dict) -> dict:
    """The summary in a final runner status, or its error raised."""
    if status.get("state") == "succeeded":
        return status.get("summary") or {}
    e = status.get("error") or {}
    raise BridgeError(e.get("code", "WORKER_CRASH"), e.get("message", "The worker failed"), e.get("hint", ""))
