"""Generic GPU Bridge tools, added to the existing colab-blender MCP server.

stdio MCP runs as the operator's own OS user, so it acts as the trusted `operator` client.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from colab_blender.jobs import CBError

from .bridge import Bridge, public, public_job
from .clients import OPERATOR
from .errors import error_dict
from .settings import Settings


def ensure_worker(bridge: Bridge) -> None:
    """Jobs run in a separate process, so they outlive this one. It exits by itself when idle."""
    if bridge.worker_lock.held():
        return
    kw = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} \
        if sys.platform == "win32" else {"start_new_session": True}
    logs = bridge.settings.state_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "worker.log", "a", encoding="utf-8") as log:
        subprocess.Popen([sys.executable, "-m", "gpu_bridge", "worker", "--idle-exit-minutes", "10",
                          "--profile", bridge.settings.cfg.profile],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=os.getcwd(), **kw)


def _call(fn) -> dict:
    try:
        return fn(Bridge(Settings.load()))
    except CBError as e:
        return {"error": error_dict(e.code, e.message, e.hint)}


def register(mcp) -> None:
    @mcp.tool()
    def bridge_capabilities() -> dict:
        """GPU Bridge: backends with their actual GPU, workloads (gpt-sovits speech, blender), input schemas and
        voice profiles."""
        return _call(lambda b: {**b.capabilities(OPERATOR), "health": b.health(OPERATOR)})

    @mcp.tool()
    def bridge_submit(workload: str, operation: str, input: dict, backend: str = "local", gpu: str | None = None,
                      timeout_minutes: int | None = None, idempotency_key: str | None = None) -> dict:
        """GPU Bridge: queue a job and return it at once; then poll bridge_job.
        Example: workload 'gpt-sovits', operation 'synthesize', input {"voiceProfileId", "text", "language":
        "en"|"yue", "outputFormat": "mp3"|"wav"}. See bridge_capabilities for the schemas.
        backend: 'local' or 'colab'. gpu (colab only): T4, or a paid type only when the user asks for it.
        Pass the same idempotency_key when repeating a call that may already have gone through."""
        def run(b: Bridge) -> dict:
            job, created = b.submit(OPERATOR, {
                "workload": workload, "operation": operation, "backend": backend, "input": input,
                "idempotencyKey": idempotency_key or uuid.uuid4().hex,
                "runtime": {"gpu": gpu, "timeoutMinutes": timeout_minutes}})
            if job["state"] == "queued":
                ensure_worker(b)
            return {**public_job(job), "created": created}
        return _call(run)

    @mcp.tool()
    def bridge_job(job_id: str) -> dict:
        """GPU Bridge: a job's state (queued/running/succeeded/failed/cancelled), stage, GPU, metrics, output
        artifact ids and error."""
        return _call(lambda b: public_job(b.job(OPERATOR, job_id)))

    @mcp.tool()
    def bridge_cancel(job_id: str) -> dict:
        """GPU Bridge: request cancellation. A running job can take a minute or two to stop."""
        return _call(lambda b: public_job(b.cancel(OPERATOR, job_id)))

    @mcp.tool()
    def bridge_upload(path: str) -> dict:
        """GPU Bridge: register a local .glb, .stl, .ply, .png or .jpg as an input; returns its artifactId."""
        def run(b: Bridge) -> dict:
            if not Path(path).is_file():
                raise CBError("NOT_FOUND", f"{path} is not a file")
            tmp = b.artifacts.temp_path()
            shutil.copyfile(path, tmp)
            return public(b.artifacts.add_upload(tmp, OPERATOR.id))
        return _call(run)

    @mcp.tool()
    def bridge_save_artifact(artifact_id: str, path: str) -> dict:
        """GPU Bridge: copy an output to a new local file. Existing files are not overwritten."""
        def run(b: Bridge) -> dict:
            row, src = b.artifact_file(OPERATOR, artifact_id)
            dest = Path(path).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with open(src, "rb") as r, open(dest, "xb") as w:
                    shutil.copyfileobj(r, w)
            except FileExistsError as e:
                raise CBError("INVALID_INPUT", f"{dest} already exists") from e
            return {**public(row), "path": str(dest)}
        return _call(run)
