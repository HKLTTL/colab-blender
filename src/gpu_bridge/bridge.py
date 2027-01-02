"""The job and artifact manager. REST, MCP and the CLI all go through this class."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .artifacts import Artifacts, public
from .backends import load_backends
from .clients import Client
from .errors import BridgeError, error_dict
from .lock import ProcessLock
from .settings import Settings
from .store import Store
from .workloads import load_workloads
from .workloads.base import validate


class RuntimeChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu: str | None = None
    timeoutMinutes: int | None = Field(None, gt=0)
    profile: str | None = Field(None, description="account profile; local CLI and MCP only")


class JobRequest(BaseModel):
    """The body of POST /v1/jobs, and the content of a job file (which needs no idempotencyKey)."""
    model_config = ConfigDict(extra="forbid")
    workload: str
    operation: str
    backend: str = "local"
    idempotencyKey: str = Field(min_length=1, max_length=200)
    input: dict
    runtime: RuntimeChoice = Field(default_factory=RuntimeChoice)


@dataclass
class Checked:
    """A request that passed every check except readiness."""
    request: JobRequest
    resolved: dict
    row: dict
    problem: str | None


class Bridge:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.state_dir / "bridge.sqlite3")
        self.artifacts = Artifacts(settings.state_dir / "artifacts", self.store, settings.retention_days)
        self.workloads = load_workloads(settings)
        self.backends = load_backends(settings)
        self.worker_lock = ProcessLock(settings.state_dir / "worker.lock")

    # ------------------------------------------------------------------ discovery
    def _problem(self, workload_id: str, backend_id: str, runtime: dict | None = None) -> str | None:
        return self.backends[backend_id].problem(runtime) or self.workloads[workload_id].problem(backend_id)

    def capabilities(self, client: Client) -> dict:
        backends = [{"id": b.id, "allowed": client.may_use_backend(b.id), "problem": b.problem(), **b.capabilities()}
                    for b in self.backends.values()]
        workloads = [{
            "id": w.id, "version": w.version, "dependencies": w.dependencies, "licenses": w.licenses,
            "resources": w.resources,
            "operations": [{"id": name, "description": op.description, "backends": list(op.backends),
                            "inputSchema": op.schema.model_json_schema(), "outputTypes": list(op.outputs)}
                           for name, op in w.operations.items() if client.trusted or not op.trusted],
            **w.describe(client.id)} for w in self.workloads.values() if client.may_use_workload(w.id)]
        return {"backends": backends, "workloads": workloads, "limits": {
            "maxUploadBytes": self.settings.max_upload_bytes, "maxJobMinutes": self.settings.max_job_minutes,
            "artifactRetentionDays": self.settings.retention_days}}

    def health(self, client: Client) -> dict:
        ready = []
        for w in self.workloads.values():
            for b in sorted({b for op in w.operations.values() for b in op.backends}):
                if client.may_use_workload(w.id) and client.may_use_backend(b):
                    problem = self._problem(w.id, b)
                    ready.append({"workload": w.id, "backend": b, "ready": problem is None, "problem": problem})
        return {"status": "ok", "version": __version__, "workerRunning": self.worker_lock.held(),
                "runtimes": ready}

    # ------------------------------------------------------------------ jobs
    def check(self, client: Client, req: JobRequest) -> Checked:
        """Every check that needs no GPU."""
        workload = self.workloads.get(req.workload)
        if not workload:
            raise BridgeError("UNSUPPORTED_WORKLOAD", "Unknown workload", f"Known: {', '.join(self.workloads)}.")
        if not client.may_use_workload(req.workload):
            raise BridgeError("FORBIDDEN", f"This client may not use workload '{req.workload}'")
        operation = workload.operations.get(req.operation)
        if not operation:
            raise BridgeError("UNSUPPORTED_OPERATION", f"'{req.workload}' has no such operation",
                              f"Known: {', '.join(n for n, o in workload.operations.items() if client.trusted or not o.trusted)}.")
        if operation.trusted and not client.trusted:
            raise BridgeError("FORBIDDEN", f"'{req.operation}' can run code, so API clients may not use it",
                              "It is limited to the command line and MCP server on the bridge's own host.")
        backend = self.backends.get(req.backend)
        if not backend or req.backend not in operation.backends:
            raise BridgeError("UNSUPPORTED_BACKEND", f"'{req.operation}' cannot run on that backend",
                              f"Supported: {', '.join(operation.backends)}.")
        if not client.may_use_backend(req.backend):
            raise BridgeError("FORBIDDEN", f"This client may not use backend '{req.backend}'",
                              "The operator decides this per client (docs/GPU_BRIDGE.md).")
        if req.runtime.profile and not client.trusted:
            raise BridgeError("FORBIDDEN", "API clients may not choose runtime.profile")
        minutes = req.runtime.timeoutMinutes or self.settings.max_job_minutes
        if minutes > self.settings.max_job_minutes:
            raise BridgeError("INVALID_INPUT", f"runtime.timeoutMinutes may be at most {self.settings.max_job_minutes}",
                              "The operator can raise GPU_BRIDGE_MAX_JOB_MINUTES.")
        runtime = backend.check_runtime(req.runtime.model_dump(include={"gpu", "profile"}))
        data = workload.parse(req.operation, req.input)
        workload.check(req.operation, data, client.id, req.backend, lambda a: self.artifacts.get(a, client.id))
        return Checked(req, workload.resolved(req.operation, data),
                       {"input": req.input, "runtime": runtime, "timeout_minutes": minutes},
                       self._problem(req.workload, req.backend, runtime))

    def submit(self, client: Client, body: dict) -> tuple[dict, bool]:
        """Queue a job. Returns (job, created); created is False for a repeated idempotencyKey."""
        req = validate(JobRequest, body, "")
        canonical = req.model_dump(exclude={"idempotencyKey"})
        request_hash = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
        # First, so that a retry still finds its job after the input expired or the backend went down.
        existing = self.store.find(client.id, req.idempotencyKey, request_hash)
        if existing:
            return existing, False
        checked = self.check(client, req)
        if checked.problem:
            raise BridgeError("BACKEND_NOT_READY", f"{req.workload} on {req.backend}: {checked.problem}")
        return self.store.submit({
            "id": "job-" + secrets.token_hex(12), "client": client.id, "idem_key": req.idempotencyKey,
            "request_hash": request_hash, "workload": req.workload, "operation": req.operation,
            "backend": req.backend, "request": checked.row,
        }, self.settings.max_queued, self.settings.max_queued_per_client)

    def job(self, client: Client, job_id: str) -> dict:
        job = self.store.job(job_id)
        if not job or not (client.trusted or job["client"] == client.id):
            raise BridgeError("NOT_FOUND", "No such job")
        return job

    def cancel(self, client: Client, job_id: str) -> dict:
        self.job(client, job_id)
        self.store.request_cancel(job_id, error_dict("CANCELLED", "Cancelled before it started"))
        return self.job(client, job_id)

    # ------------------------------------------------------------------ artifacts
    def artifact_file(self, client: Client, artifact_id: str) -> tuple[dict, Path]:
        return self.artifacts.get(artifact_id, None if client.trusted else client.id), self.artifacts.path(artifact_id)


def public_job(job: dict) -> dict:
    """The job as clients see it. `progress` is only exact at the ends: inference gives no fraction."""
    return {
        "id": job["id"], "workload": job["workload"], "operation": job["operation"], "backend": job["backend"],
        "state": job["state"], "stage": job["stage"] if job["state"] == "running" else None,
        "progress": {"queued": 0.0, "succeeded": 1.0}.get(job["state"]),
        "cancelRequested": bool(job["cancel_requested"]) or job["state"] == "cancelled",
        "createdAt": job["created_at"], "startedAt": job["started_at"], "finishedAt": job["finished_at"],
        "runtimeId": job["runtime_id"], "gpu": job["gpu"], "metrics": job["metrics"],
        "outputs": job["outputs"] or [], "error": job["error"]}


__all__ = ["Bridge", "JobRequest", "public", "public_job"]
