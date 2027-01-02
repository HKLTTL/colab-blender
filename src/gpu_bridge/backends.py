"""Compute backends: where a workload's job runs.

`execute` blocks until the job ends; RunContext.cancel stops it. None of these provisions a billable
machine by itself: Colab assigns its own runtimes, and a cloud VM is one you started yourself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from colab_blender import jobspec
from colab_blender.backends import colab
from colab_blender.jobs import JobRecord
from colab_blender.storage import Storage
from colab_blender.worker.run_job import gpu_info

from .errors import BridgeError
from .settings import Settings
from .workloads.base import Plan, RunContext, Workload

FREE_GPUS = ("T4", "none")


def public_gpu(gpu: dict | None) -> dict | None:
    """nvidia-smi's answer, e.g. {"name": "Tesla T4", "vramMb": 15360, "driver": "…", "cudaAvailable": true}."""
    if not gpu:
        return None
    mib = str(gpu.get("memory", "")).split()
    return {"name": gpu["name"], "vramMb": int(mib[0]) if mib and mib[0].isdigit() else None,
            "driver": gpu.get("driver"), "cudaAvailable": True}


class Backend(ABC):
    id: str
    supported = True

    def __init__(self, settings: Settings):
        self.settings = settings

    @abstractmethod
    def capabilities(self) -> dict: ...

    @abstractmethod
    def problem(self) -> str | None:
        """Why no job can run here now, or None."""

    def check_runtime(self, runtime: dict) -> None:
        """Validate the client's runtime choices before the job is queued."""
        if runtime.get("gpu"):
            raise BridgeError("INVALID_INPUT", f"runtime.gpu cannot be chosen on the {self.id} backend")

    def connect(self, rec: JobRecord) -> None:  # noqa: B027
        """Report the hardware before a job, where it is known in advance."""

    @abstractmethod
    def execute(self, workload: Workload, plan: Plan, rec: JobRecord, ctx: RunContext) -> None: ...

    def release_lost(self, job_id: str) -> None:  # noqa: B027
        """Stop remote work left behind by a bridge process that died."""

    def disconnect(self) -> None:  # noqa: B027
        """Drop client-side resources. Never stops a billable machine."""


class LocalBackend(Backend):
    id = "local"

    def capabilities(self) -> dict:
        return {"description": "This host's own GPU, including a cloud VM that runs GPU Bridge",
                "runtimeId": "local", "gpu": public_gpu(gpu_info()), "canProvision": False}

    def problem(self) -> str | None:
        return None  # each workload checks what it needs

    def connect(self, rec: JobRecord) -> None:
        rec.update(gpu=gpu_info(), runtime_id="local")

    def execute(self, workload, plan, rec, ctx) -> None:
        workload.run_local(plan, rec, ctx)


class ColabBackend(Backend):
    id = "colab"

    def capabilities(self) -> dict:
        return {"description": "Your own interactive Colab session, one fresh runtime per job",
                "runtimeId": None, "gpu": None, "canProvision": False,
                "gpuTypes": [{"type": g, "paid": g not in FREE_GPUS, "approved": self._approved(g)}
                             for g in jobspec.GPU_TYPES],
                "notes": "The GPU is known once Colab assigns it; see the job's gpu field. Availability is not "
                         "guaranteed. Not for third-party clients: see docs/GPU_BRIDGE.md#colab."}

    def _approved(self, gpu: str) -> bool:
        return gpu in FREE_GPUS or gpu in self.settings.paid_gpus

    def problem(self) -> str | None:
        missing = self.settings.cfg.missing_for_colab()
        return "missing configuration: " + ", ".join(missing) if missing else None

    def check_runtime(self, runtime: dict) -> None:
        gpu = runtime.get("gpu") or "T4"
        if gpu not in jobspec.GPU_TYPES:
            raise BridgeError("INVALID_INPUT", f"runtime.gpu must be one of {', '.join(jobspec.GPU_TYPES)}")
        if not self._approved(gpu):
            raise BridgeError("PAID_GPU_NOT_APPROVED", f"{gpu} spends Colab compute units",
                              "The operator must approve it in GPU_BRIDGE_PAID_GPUS.")

    def execute(self, workload, plan, rec, ctx) -> None:
        cfg, job_id = self.settings.cfg, plan.job["job_id"]
        rec.update(runtime_id=f"colab:{job_id}")
        colab.run(cfg, plan.job, plan.inputs, rec, ctx.log, ctx.cancel)
        # The worker has finished with the bucket: don't leave private inputs there.
        try:
            Storage(cfg).delete_job(job_id)
        except Exception as e:
            ctx.log(f"Could not delete the job's bucket files: {type(e).__name__}")

    def release_lost(self, job_id: str) -> None:
        colab.cancel(self.settings.cfg, job_id)


class GcpBackend(Backend):
    """Placeholder so clients can see that remote-controlled VMs are not implemented."""
    id = "gcp"
    supported = False

    def capabilities(self) -> dict:
        return {"description": "Not implemented. Run GPU Bridge on your VM and use its local backend",
                "runtimeId": None, "gpu": None, "canProvision": False}

    def problem(self) -> str | None:
        return "not implemented; see docs/GPU_BRIDGE.md#google-cloud-vm"

    def execute(self, workload, plan, rec, ctx) -> None:
        raise BridgeError("UNSUPPORTED_BACKEND", "The gcp backend is not implemented")


def all_backends(settings: Settings) -> dict[str, Backend]:
    return {b.id: b for b in (LocalBackend(settings), ColabBackend(settings), GcpBackend(settings))}
