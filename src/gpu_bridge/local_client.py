"""The operator's side of the job queue, shared by the command line and the MCP server.

Both run as the operator's own OS user, so they act as the trusted `operator` client and may read local files.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import yaml

from .bridge import Bridge, JobRequest, public, public_job
from .clients import OPERATOR
from .errors import BridgeError
from .processes import spawn_detached
from .settings import Settings
from .workloads.base import validate

FINAL = ("succeeded", "failed", "cancelled")
WORKER_IDLE_MINUTES = "10"
_worker_started: dict[Path, float] = {}  # state directory -> when this process last started a worker there


class LocalClient:
    def __init__(self, settings: Settings | None = None):
        self.bridge = Bridge(settings or Settings.load())

    def ensure_worker(self) -> None:
        """Jobs run in a separate process, so they outlive this one. It exits by itself when idle."""
        settings = self.bridge.settings
        if time.monotonic() - _worker_started.get(settings.state_dir, float("-inf")) < 15 \
                or self.bridge.worker_lock.held():
            return
        _worker_started[settings.state_dir] = time.monotonic()
        spawn_detached([sys.executable, "-m", "gpu_bridge", "worker", "--idle-exit-minutes", WORKER_IDLE_MINUTES],
                       settings.state_dir / "logs" / "worker.log",
                       {"GPU_BRIDGE_ENV": str(settings.source)} if settings.source else {})

    # ------------------------------------------------------------------ submitting
    def request(self, job_file: str | None = None, **overrides) -> dict:
        """A job request from a job file and/or explicit values, which win. Local files become artifacts."""
        body, base = {}, Path.cwd()
        if job_file:
            path = Path(job_file).resolve()
            base = path.parent
            try:
                body = yaml.safe_load(path.read_text("utf-8"))
            except (OSError, UnicodeDecodeError) as e:
                raise BridgeError("INVALID_INPUT", f"Cannot read {path}: {e}") from e
            except yaml.YAMLError as e:
                raise BridgeError("INVALID_INPUT", f"{path} is not valid YAML: {e}") from e
            if not isinstance(body, dict):
                raise BridgeError("INVALID_INPUT", f"{path} must contain a job request", "See docs/WORKFLOW.md.")
        runtime = {k: overrides.pop(k) for k in ("gpu", "timeoutMinutes", "profile") if overrides.get(k) is not None}
        overrides = {k: v for k, v in overrides.items() if v is not None}
        kept = dict(body.get("runtime") or {})
        if overrides.get("backend", body.get("backend")) != body.get("backend"):
            kept = {k: v for k, v in kept.items() if k not in ("gpu", "profile")}  # chosen for the other backend
        body = {"idempotencyKey": uuid.uuid4().hex, **body, **overrides, "runtime": {**kept, **runtime}}
        workload = self.bridge.workloads.get(body.get("workload"))
        if workload and body.get("operation") in workload.operations and isinstance(body.get("input"), dict):
            body["input"] = workload.attach(
                body["operation"], body["input"], base,
                lambda p: self.bridge.artifacts.add_local(p, OPERATOR.id)["id"])
        return body

    def validate(self, body: dict) -> dict:
        checked = self.bridge.check(OPERATOR, validate(JobRequest, body, ""))
        return {"valid": True, "ready": checked.problem is None, "problem": checked.problem,
                "workload": checked.request.workload, "operation": checked.request.operation,
                "backend": checked.request.backend, "runtime": checked.row["runtime"],
                "timeoutMinutes": checked.row["timeout_minutes"], "resolvedInput": checked.resolved}

    def submit(self, body: dict) -> dict:
        job, created = self.bridge.submit(OPERATOR, body)
        if job["state"] not in FINAL:
            self.ensure_worker()
        return {**public_job(job), "created": created}

    def upload(self, path: str) -> dict:
        """Register an input file for an `artifactId` field. Typed by content, like uploads over REST."""
        if not Path(path).is_file():
            raise BridgeError("NOT_FOUND", f"{path} is not a file")
        tmp = self.bridge.artifacts.temp_path()
        shutil.copyfile(path, tmp)
        return public(self.bridge.artifacts.add_upload(tmp, OPERATOR.id))

    # ------------------------------------------------------------------ following
    def job(self, job_id: str, wait_seconds: float = 0, on_change: Callable[[dict], None] | None = None) -> dict:
        """The job, once it has ended or `wait_seconds` have passed."""
        deadline = time.monotonic() + wait_seconds
        seen = None
        while True:
            job = public_job(self.bridge.job(OPERATOR, job_id))
            if on_change and (job["state"], job["stage"]) != seen:
                seen = (job["state"], job["stage"])
                on_change(job)
            if job["state"] in FINAL:
                return job
            self.ensure_worker()  # the previous one may have exited or crashed
            if time.monotonic() >= deadline:
                return job
            time.sleep(0.5)

    def cancel(self, job_id: str) -> dict:
        return public_job(self.bridge.cancel(OPERATOR, job_id))

    def jobs(self, limit: int) -> list[dict]:
        return [{"client": j["client"], **{k: v for k, v in public_job(j).items() if k in (
            "id", "workload", "operation", "backend", "state", "stage", "createdAt", "finishedAt")},
            "errorCode": (j["error"] or {}).get("code")} for j in self.bridge.store.jobs(limit)]

    def log(self, job_id: str, tail_chars: int) -> str:
        """The runner's log, or the bridge's own when the runner has not written one."""
        self.bridge.job(OPERATOR, job_id)  # also keeps arbitrary paths out
        state = self.bridge.settings.state_dir
        texts = [p.read_text("utf-8", errors="replace") for p in (
            state / "logs" / f"{job_id}.worker.log", state / "work" / job_id / "out" / "logs" / "worker.log",
            state / "logs" / f"{job_id}.log") if p.is_file()]
        return next((t for t in texts if t.strip()), "(no log yet)")[-tail_chars:]

    def save(self, job_id: str, directory: str | None = None) -> dict:
        """Copy a finished job's outputs to <directory>/, by default OUTPUT_DIR/<job id>/. Never overwrites."""
        job = self.job(job_id)
        if job["state"] != "succeeded":
            raise BridgeError("INVALID_INPUT", f"{job_id} is {job['state']}; only succeeded jobs have outputs")
        root = Path(directory).resolve() if directory else Path(os.path.abspath(self.bridge.settings.output_dir)) / job_id
        pairs = []
        for out in job["outputs"]:
            name = PurePosixPath(out["filename"])
            dest = (root / name).resolve()
            if not dest.is_relative_to(root):
                raise BridgeError("INTERNAL", f"Unsafe output name {name}")
            row, src = self.bridge.artifact_file(OPERATOR, out["artifactId"])
            pairs.append((src, dest))
            out["path"] = str(dest)
        existing = [str(d) for _, d in pairs if d.exists()]
        if existing:
            raise BridgeError("INVALID_INPUT", f"{existing[0]} already exists", "Choose another directory.")
        for src, dest in pairs:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        return {**job, "outDir": str(root)}
