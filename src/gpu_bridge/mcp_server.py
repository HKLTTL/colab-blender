"""The MCP server, `gpu-bridge mcp` (stdio): the job queue for coding agents. Thin: see local_client.py."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .clients import OPERATOR
from .errors import BridgeError, error_dict
from .local_client import LocalClient

INSTRUCTIONS = """GPU Bridge runs GPU jobs (3D assets with Blender, speech with GPT-SoVITS) on this host or on Google
Colab, through one queue. Workflow: write a job file (see docs/WORKFLOW.md; `capabilities` has the input schemas) ->
validate_job -> submit_job -> get_job with wait_seconds until the state is succeeded, failed or cancelled ->
save_outputs, then look at the results (for 3D models, open the preview images) before reporting success.
On Colab, T4 is the default GPU; other types spend the user's compute units, so request them only when asked.
Never switch account profiles to get around USAGE_LIMIT."""

mcp = MCPServer("gpu-bridge", instructions=INSTRUCTIONS)


def _call(fn):
    try:
        return fn(LocalClient())
    except BridgeError as e:
        return {"error": error_dict(e.code, e.message, e.hint)}


@mcp.tool()
def capabilities(workload: str | None = None) -> dict:
    """Backends with their GPU, what is ready and why not, and each workload's operations, input schemas, presets and
    voice profiles. Give a workload id ('blender', 'gpt-sovits') for only that one."""
    def run(c: LocalClient) -> dict:
        caps = c.bridge.capabilities(OPERATOR)
        caps["workloads"] = [w for w in caps["workloads"] if workload in (None, w["id"])]
        return {**caps, "health": c.bridge.health(OPERATOR)}
    return _call(run)


@mcp.tool()
def validate_job(job_file: str) -> dict:
    """Check a job file without running it. Returns the resolved input and whether the backend is ready."""
    return _call(lambda c: c.validate(c.request(job_file)))


@mcp.tool()
def submit_job(job_file: str | None = None, workload: str | None = None, operation: str | None = None,
               input: dict | None = None, backend: str | None = None, gpu: str | None = None,
               timeout_minutes: int | None = None, profile: str | None = None,
               idempotency_key: str | None = None) -> dict:
    """Queue a job and return it at once; follow it with get_job.
    Give a job_file (YAML), or workload + operation + input. Other arguments override the file.
    Examples: job_file='chair/job.yaml'; or workload='gpt-sovits', operation='synthesize',
    input={"voiceProfileId": "...", "text": "...", "language": "en"}.
    backend: 'local' or 'colab'. gpu (colab only): T4, or a paid type only when the user asks for it.
    Pass the same idempotency_key when repeating a call that may already have gone through."""
    return _call(lambda c: c.submit(c.request(
        job_file, workload=workload, operation=operation, input=input, backend=backend, gpu=gpu,
        timeoutMinutes=timeout_minutes, profile=profile, idempotencyKey=idempotency_key)))


@mcp.tool()
def get_job(job_id: str, wait_seconds: int = 0) -> dict:
    """State (queued/running/succeeded/failed/cancelled), stage, GPU, metrics, outputs and error.
    wait_seconds: wait up to this long (at most 600) for the end; call again if it still runs."""
    return _call(lambda c: c.job(job_id, min(wait_seconds, 600)))


@mcp.tool()
def get_job_log(job_id: str, tail_chars: int = 8000) -> str:
    """The end of the job's log, e.g. the Blender traceback of a failed build script."""
    res = _call(lambda c: c.log(job_id, tail_chars))
    return res if isinstance(res, str) else f"error [{res['error']['code']}]: {res['error']['message']}"


@mcp.tool()
def list_jobs(limit: int = 20) -> dict:
    """Recent jobs, newest first."""
    return _call(lambda c: {"jobs": c.jobs(limit)})


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Request cancellation. A running Colab job can take a minute or two to stop."""
    return _call(lambda c: c.cancel(job_id))


@mcp.tool()
def upload_artifact(path: str) -> dict:
    """Register a local .glb, .stl, .ply, .png or .jpg for an input field that takes an artifactId."""
    return _call(lambda c: c.upload(path))


@mcp.tool()
def save_outputs(job_id: str, directory: str | None = None) -> dict:
    """Copy a succeeded job's files to a local directory (default: the output folder). Each output gets its `path`.
    Existing files are never overwritten."""
    return _call(lambda c: c.save(job_id, directory))


def main() -> None:
    mcp.run("stdio")
