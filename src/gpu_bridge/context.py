"""What a running job shares with the backend and workload that execute it."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class Plan:
    """What a backend needs to run one job."""
    job: dict                                             # the remote runner's job.json
    inputs: dict[str, str] = field(default_factory=dict)  # name on the runner -> local path


@dataclass
class Check:
    """One line of `gpu-bridge doctor`."""
    name: str
    ok: bool
    detail: str = ""
    hint: str = ""


class RunContext:
    def __init__(self, log: Callable[[str], None], progress: Callable[..., None]):
        self.log = log
        self.progress = progress  # progress(stage=…, gpu=…, runtime_id=…); gpu as nvidia-smi reports it
        self.cancel = threading.Event()
        self.reason: str | None = None

    def stop(self, reason: str) -> None:
        """Ask the job to stop, and remember why."""
        if not self.cancel.is_set():
            self.reason = reason
            self.cancel.set()
