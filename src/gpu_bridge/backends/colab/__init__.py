"""Your own interactive Colab session: one fresh runtime per job, driven through your signed-in Chrome.

Colab's terms rule out serving third parties with it, so REST clients cannot use it unless you allow it
(docs/COLAB.md#terms).
"""

from __future__ import annotations

from ...context import Check
from ...errors import BridgeError
from ...processes import finished
from ...storage import Storage
from ..base import Backend
from . import commands, session
from .config import ColabConfig
from .notebook import GPU_TYPES

FREE_GPUS = ("T4", "none")


class ColabBackend(Backend):
    id = "colab"
    add_commands = staticmethod(commands.add_commands)

    def __init__(self, settings):
        super().__init__(settings)
        self.paid_gpus = {g.strip() for g in settings.get("PAID_GPUS").split(",") if g.strip()}

    def _config(self, runtime: dict | None = None) -> ColabConfig:
        return ColabConfig.load(self.settings, (runtime or {}).get("profile"))

    def capabilities(self) -> dict:
        return {"description": "Your own interactive Colab session, one fresh runtime per job", "gpu": None,
                "gpuTypes": [{"type": g, "paid": g not in FREE_GPUS, "approved": self._approved(g)}
                             for g in (*GPU_TYPES, "none")],
                "notes": "The GPU is known once Colab assigns it; see the job's gpu field. Availability is not "
                         "guaranteed. Not for third-party clients: see docs/COLAB.md#terms."}

    def _approved(self, gpu: str) -> bool:
        return gpu in FREE_GPUS or gpu in self.paid_gpus

    def problem(self, runtime=None) -> str | None:
        try:
            cfg = self._config(runtime)
        except BridgeError as e:
            return e.message
        missing = cfg.missing()
        if missing:
            return "missing configuration: " + ", ".join(missing)
        return None if cfg.signed_in_once else f"Chrome profile not set up: run `{cfg.login_command}`"

    def check_runtime(self, runtime) -> dict:
        gpu = runtime.get("gpu") or "T4"
        if gpu not in (*GPU_TYPES, "none"):
            raise BridgeError("INVALID_INPUT", f"runtime.gpu must be one of {', '.join(GPU_TYPES)} or none")
        if not self._approved(gpu):
            raise BridgeError("PAID_GPU_NOT_APPROVED", f"{gpu} spends Colab compute units",
                              "The operator must approve it in GPU_BRIDGE_PAID_GPUS.")
        # Resolved now, so that the job keeps its account whatever environment the worker has.
        return {"gpu": gpu, "profile": self._config(runtime).profile}

    def execute(self, workload, plan, work, runtime, ctx) -> dict:
        cfg = self._config(runtime)
        job_id = plan.job["job_id"]
        ctx.progress(runtime_id=f"colab:{job_id}")
        status = session.run(cfg, workload.remote_dir, plan, work / "out", ctx)
        # The runner has finished with the bucket: don't leave private inputs there.
        try:
            Storage(cfg.settings).delete_job(job_id)
        except Exception as e:
            ctx.log(f"Could not delete the job's bucket files: {type(e).__name__}")
        return finished(status)

    def release_lost(self, job) -> None:
        Storage(self._config(job["request"]["runtime"]).settings).request_cancel(job["id"])

    def checks(self) -> list[Check]:
        return commands.checks(self._config())
