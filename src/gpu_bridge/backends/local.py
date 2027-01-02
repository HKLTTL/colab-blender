"""This host's own GPU, including a cloud VM on which GPU Bridge itself runs."""

from __future__ import annotations

from ..context import Check
from ..remote.run_job import gpu_info
from .base import Backend, public_gpu


class LocalBackend(Backend):
    id = "local"

    def capabilities(self) -> dict:
        return {"description": "This host's own GPU, including a cloud VM that runs GPU Bridge",
                "gpu": public_gpu(gpu_info())}

    def problem(self, runtime=None) -> str | None:
        return None  # each workload checks what it needs

    def execute(self, workload, plan, work, runtime, ctx) -> dict:
        ctx.progress(gpu=gpu_info(), runtime_id="local")
        return workload.run_local(plan, work, ctx)

    def checks(self) -> list[Check]:
        gpu = gpu_info()
        return [Check("GPU on this host", True, gpu["name"] if gpu else "none (CPU only)")]
