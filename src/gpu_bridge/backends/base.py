"""The backend contract. None of the backends provisions a billable machine by itself."""

from __future__ import annotations

import io
import tarfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from .. import remote
from ..context import Check, Plan, RunContext
from ..errors import BridgeError
from ..settings import Settings
from ..workloads.base import Workload


def public_gpu(gpu: dict | None) -> dict | None:
    """nvidia-smi's answer, e.g. {"name": "Tesla T4", "vramMb": 15360, "driver": "…", "cudaAvailable": true}."""
    if not gpu:
        return None
    mib = str(gpu.get("memory", "")).split()
    return {"name": gpu["name"], "vramMb": int(mib[0]) if mib and mib[0].isdigit() else None,
            "driver": gpu.get("driver"), "cudaAvailable": True}


def runner_bundle(workload_dir: Path) -> bytes:
    """What a remote runtime needs, as a tar.gz: worker/ (the runner) with worker/workload/ (one workload's code)."""
    def clean(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(Path(remote.__file__).parent, arcname="worker", filter=clean)
        tar.add(workload_dir, arcname="worker/workload", filter=clean)
    return buf.getvalue()


class Backend(ABC):
    id: str

    def __init__(self, settings: Settings):
        self.settings = settings

    @abstractmethod
    def capabilities(self) -> dict: ...

    @abstractmethod
    def problem(self, runtime: dict | None = None) -> str | None:
        """Why no job with these runtime choices can run here now, or None."""

    def check_runtime(self, runtime: dict) -> dict:
        """Validate runtime.gpu and runtime.profile before the job is queued; returns them with defaults."""
        for key in ("gpu", "profile"):
            if runtime.get(key):
                raise BridgeError("INVALID_INPUT", f"runtime.{key} cannot be chosen on the {self.id} backend")
        return {}

    @abstractmethod
    def execute(self, workload: Workload, plan: Plan, work: Path, runtime: dict, ctx: RunContext) -> dict:
        """Blocks until the job ends; ctx.cancel stops it. Files go to work/out; returns the handler's summary."""

    def release_lost(self, job: dict) -> None:  # noqa: B027
        """Stop remote work left behind by a bridge process that died."""

    def checks(self) -> list[Check]:
        problem = self.problem()
        return [Check(self.id, problem is None, problem or "ready")]

    # Adds the subcommands of `gpu-bridge <backend id>` to an argparse subparsers object.
    add_commands: Callable[..., None] | None = None
