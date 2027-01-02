"""MCP server exposing colab-blender to any MCP-capable agent (Claude Code, Codex, Antigravity, Cursor…).

Thin wrapper over the `cb` CLI: jobs run in detached `cb run` processes so long Colab jobs
never block the MCP connection. Start with:  colab-blender-mcp   (stdio transport)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from mcp.server.mcpserver import MCPServer

from gpu_bridge.mcp_tools import register as register_bridge_tools

INSTRUCTIONS = """colab-blender turns a job (bpy build script, imported model, or AI text/image->3D) into
production-ready 3D assets (GLB/FBX/USDZ/OBJ/STL/.blend + baked PBR textures, LODs, preview renders,
QA report) by running headless Blender on a Google Colab GPU
(free T4 by default; L4/A100/G4/H100 need a paid plan and spend the user's compute units, so only
request them when the user asks).
Workflow: write job.yaml (+ build script) -> validate_job -> submit_job -> wait_for_job (or get_job_status
until state is succeeded/failed) -> read report_md and look at previews (beauty.png, views/*.png,
wireframe.png) -> fix the script and resubmit if needed. Read docs/AUTHORING.md before writing scripts.
The bridge_* tools are a separate, generic job queue (GPU Bridge) for speech synthesis and model conversion;
their job ids don't work with the tools above."""

mcp = MCPServer("colab-blender", instructions=INSTRUCTIONS)


def _cb(*args: str, timeout: int | None = 120) -> dict:
    proc = subprocess.run([sys.executable, "-m", "gpu_bridge.job_cli", *args, "--json"], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=os.getcwd())
    out = proc.stdout.strip()
    try:
        data = json.loads(out) if out else {}
    except json.JSONDecodeError:
        data = {"raw_stdout": out[-4000:]}
    if proc.returncode not in (0,) and not data:
        data = {"error": {"code": "CLI", "message": proc.stderr[-4000:]}}
    if isinstance(data, dict):
        data["exit_code"] = proc.returncode
        if proc.returncode and proc.stderr:
            data.setdefault("stderr_tail", proc.stderr[-2000:])
    return data


@mcp.tool()
def validate_job(job_file: str) -> dict:
    """Validate a job.yaml and return the fully resolved job (presets applied) and input files."""
    return _cb("validate", job_file)


@mcp.tool()
def submit_job(job_file: str, backend: str | None = None, gpu: str | None = None,
               profile: str | None = None) -> dict:
    """Start a job in the background. Returns job_id.
    backend: 'colab' (default) or 'local'.
    gpu: overrides runtime.gpu: T4 (free), L4, A100, G4, H100 (paid, only when the user asks), any, none.
    profile: account profile (see list_profiles). Never switch profiles to get around USAGE_LIMIT."""
    args = ["run", job_file, "--detach"]
    if backend:
        args += ["--backend", backend]
    if gpu:
        args += ["--gpu", gpu]
    if profile:
        args += ["--profile", profile]
    return _cb(*args)


@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """Current state (submitting/launching/starting/running/succeeded/failed/cancelled), stage, and on
    completion: output paths, previews, QA checks and any error with a hint."""
    return _cb("status", job_id)


@mcp.tool()
def wait_for_job(job_id: str, max_wait_seconds: int = 600) -> dict:
    """Block until the job finishes or max_wait_seconds elapses (then call again)."""
    import time

    deadline = time.time() + max_wait_seconds
    while True:
        res = _cb("status", job_id)
        if res.get("state") in ("succeeded", "failed", "cancelled") or time.time() > deadline:
            return res
        time.sleep(15)


@mcp.tool()
def get_job_logs(job_id: str, tail_chars: int = 8000) -> str:
    """Tail of the worker log (Blender output, tracebacks from build scripts)."""
    proc = subprocess.run([sys.executable, "-m", "gpu_bridge.job_cli", "logs", job_id, "--tail-chars",
                           str(tail_chars)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return proc.stdout or proc.stderr


@mcp.tool()
def list_jobs(limit: int = 20) -> list:
    """Recent jobs with state and output directory."""
    return _cb("list", "--limit", str(limit))


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Ask a running Colab job to stop."""
    return _cb("cancel", job_id)


@mcp.tool()
def new_job(name: str, source_type: str = "script", directory: str | None = None) -> dict:
    """Scaffold job.yaml (+ starter build script for source_type='script'; also 'import' or 'generate')."""
    args = ["new", name, "--type", source_type]
    if directory:
        args += ["--dir", directory]
    return _cb(*args)


@mcp.tool()
def list_profiles() -> dict:
    """Configured account profiles and whether `cb login` has been run for each."""
    return _cb("profile", "list")


@mcp.tool()
def doctor(check_colab: bool = False, profile: str | None = None) -> dict:
    """Check configuration, GCS access, Chrome profile and optionally Colab sign-in."""
    return _cb("doctor", *(["--colab"] if check_colab else []),
               *(["--profile", profile] if profile else []), timeout=300)


@mcp.tool()
def presets() -> dict:
    """Quality presets (standard, web, game, ar, hero, print) with their budgets and export formats."""
    return _cb("presets")


register_bridge_tools(mcp)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
