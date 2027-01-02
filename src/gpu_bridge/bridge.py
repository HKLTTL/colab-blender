"""The job and artifact manager. REST, MCP and the CLI all go through this class."""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import __version__
from .artifacts import Artifacts, public
from .backends import all_backends
from .clients import Client
from .errors import BridgeError, error_dict
from .lock import ProcessLock
from .settings import Settings
from .store import Store
from .workloads import all_workloads


class RuntimeChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu: str | None = None
    timeoutMinutes: int | None = Field(None, gt=0)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workload: str
    operation: str
    backend: str = "local"
    idempotencyKey: str = Field(min_length=1, max_length=200)
    input: dict
    runtime: RuntimeChoice = Field(default_factory=RuntimeChoice)


class Bridge:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings.state_dir / "bridge.sqlite3")
        self.artifacts = Artifacts(settings.state_dir / "artifacts", self.store, settings.retention_days)
        self.workloads = all_workloads(settings)
        self.backends = all_backends(settings)
        self.worker_lock = ProcessLock(settings.state_dir / "worker.lock")

    # ------------------------------------------------------------------ discovery
    def _problem(self, workload_id: str, backend_id: str) -> str | None:
        return self.backends[backend_id].problem() or self.workloads[workload_id].setup_problem(backend_id)

    def capabilities(self, client: Client) -> dict:
        backends = [{"id": b.id, "supported": b.supported, "allowed": b.id in client.backends, "problem": b.problem(),
                     **b.capabilities()} for b in self.backends.values()]
        workloads = []
        for w in self.workloads.values():
            if w.id not in client.workloads:
                continue
            workloads.append({
                "id": w.id, "version": w.version, "dependencies": w.dependencies, "licenses": w.licenses,
                "resources": w.resources,
                "operations": [{"id": name, "description": op.description, "backends": list(op.backends),
                                "inputSchema": op.schema.model_json_schema(), "outputTypes": list(op.outputs)}
                               for name, op in w.operations.items()],
                **({"voiceProfiles": w.voices.describe(client.id)} if hasattr(w, "voices") else {})})
        return {"backends": backends, "workloads": workloads, "limits": {
            "maxUploadBytes": self.settings.max_upload_bytes, "maxTextChars": self.settings.max_text_chars,
            "maxJobMinutes": self.settings.max_job_minutes, "artifactRetentionDays": self.settings.retention_days}}

    def health(self, client: Client) -> dict:
        ready = []
        for w in self.workloads.values():
            for b in sorted({b for op in w.operations.values() for b in op.backends}):
                if w.id in client.workloads and b in client.backends:
                    problem = self._problem(w.id, b)
                    ready.append({"workload": w.id, "backend": b, "ready": problem is None, "problem": problem})
        return {"status": "ok", "version": __version__, "workerRunning": self.worker_lock.held(),
                "runtimes": ready}

    # ------------------------------------------------------------------ jobs
    def submit(self, client: Client, body: dict) -> tuple[dict, bool]:
        """Queue a job. Returns (job, created); created is False for a repeated idempotencyKey."""
        try:
            req = JobRequest.model_validate(body)
        except ValidationError as e:
            detail = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}"
                               for x in e.errors(include_input=False))
            raise BridgeError("INVALID_INPUT", detail) from e
        canonical = req.model_dump(exclude={"idempotencyKey"})
        request_hash = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
        # First, so that a retry still finds its job after the input expired or the backend went down.
        existing = self.store.find(client.id, req.idempotencyKey, request_hash)
        if existing:
            return existing, False

        workload = self.workloads.get(req.workload)
        if not workload:
            raise BridgeError("UNSUPPORTED_WORKLOAD", "Unknown workload", "See GET /v1/capabilities.")
        if req.workload not in client.workloads:
            raise BridgeError("FORBIDDEN", f"This client may not use workload '{req.workload}'")
        operation = workload.operations.get(req.operation)
        if not operation:
            raise BridgeError("UNSUPPORTED_OPERATION", f"'{req.workload}' has no such operation")
        backend = self.backends.get(req.backend)
        if not backend or not backend.supported or req.backend not in operation.backends:
            raise BridgeError("UNSUPPORTED_BACKEND", f"'{req.operation}' cannot run on that backend",
                              f"Supported: {', '.join(operation.backends)}.")
        if req.backend not in client.backends:
            raise BridgeError("FORBIDDEN", f"This client may not use backend '{req.backend}'",
                              "The operator decides this per client (docs/GPU_BRIDGE.md).")
        minutes = req.runtime.timeoutMinutes or self.settings.max_job_minutes
        if minutes > self.settings.max_job_minutes:
            raise BridgeError("INVALID_INPUT", f"runtime.timeoutMinutes may be at most {self.settings.max_job_minutes}")
        backend.check_runtime(req.runtime.model_dump())
        data = workload.parse(req.operation, req.input)
        workload.check(req.operation, data, client.id, lambda a: self.artifacts.get(a, client.id))
        problem = self._problem(req.workload, req.backend)
        if problem:
            raise BridgeError("BACKEND_NOT_READY", f"{req.workload} on {req.backend}: {problem}")

        return self.store.submit({
            "id": "job-" + secrets.token_hex(12), "client": client.id, "idem_key": req.idempotencyKey,
            "request_hash": request_hash, "workload": req.workload, "operation": req.operation,
            "backend": req.backend, "request": {**canonical, "timeout_minutes": minutes},
        }, self.settings.max_queued, self.settings.max_queued_per_client)

    def job(self, client: Client, job_id: str) -> dict:
        job = self.store.job(job_id)
        if not job or job["client"] != client.id:
            raise BridgeError("NOT_FOUND", "No such job")
        return job

    def cancel(self, client: Client, job_id: str) -> dict:
        self.job(client, job_id)
        self.store.request_cancel(job_id, error_dict("CANCELLED", "Cancelled before it started"))
        return self.job(client, job_id)

    # ------------------------------------------------------------------ artifacts
    def artifact_file(self, client: Client, artifact_id: str) -> tuple[dict, Path]:
        return self.artifacts.get(artifact_id, client.id), self.artifacts.path(artifact_id)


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
