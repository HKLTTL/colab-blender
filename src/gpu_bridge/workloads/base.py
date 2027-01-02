"""The workload contract."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from colab_blender.jobs import JobRecord

from ..errors import BridgeError
from ..settings import Settings


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Operation:
    description: str
    schema: type[Input]
    outputs: tuple[str, ...]  # media types
    backends: tuple[str, ...]


@dataclass
class Plan:
    """What a backend needs to run one job."""
    job: dict                                    # the worker's job.json
    inputs: dict[str, str] = field(default_factory=dict)  # name on the worker -> local path


@dataclass
class Output:
    path: Path
    filename: str


class RunContext:
    """Lets the worker stop a running job, and remembers why."""

    def __init__(self, log: Callable[..., None]):
        self.log = log
        self.cancel = threading.Event()
        self.reason: str | None = None

    def stop(self, reason: str) -> None:
        if not self.cancel.is_set():
            self.reason = reason
            self.cancel.set()


class Workload(ABC):
    id: str
    version: str
    dependencies: dict[str, str]
    licenses: dict[str, str]
    resources: dict[str, str]
    operations: dict[str, Operation]

    def __init__(self, settings: Settings):
        self.settings = settings

    def parse(self, operation: str, data: dict) -> Input:
        try:
            return self.operations[operation].schema.model_validate(data)
        except ValidationError as e:
            # Report which fields are wrong without echoing their values.
            detail = "; ".join(f"input.{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors(include_input=False))
            raise BridgeError("INVALID_INPUT", detail, "See GET /v1/capabilities for the input schema.") from e

    @abstractmethod
    def check(self, operation: str, data: Input, client: str, artifact: Callable[[str], dict]) -> None:
        """Checks beyond the schema, before the job is queued. `artifact` looks up one of the client's artifacts."""

    @abstractmethod
    def setup_problem(self, backend: str) -> str | None:
        """Why this workload cannot run on `backend` right now, or None."""

    @abstractmethod
    def prepare(self, operation: str, data: Input, client: str, runtime: dict, workdir: Path,
                artifact: Callable[[str], tuple[dict, Path]]) -> Plan: ...

    @abstractmethod
    def run_local(self, plan: Plan, rec: JobRecord, ctx: RunContext) -> None:
        """Run on this host. Reports through `rec` like colab_blender's backends do."""

    @abstractmethod
    def collect(self, data: Input, out_dir: Path, summary: dict) -> tuple[list[Output], dict]:
        """Validate the worker's files. Returns (outputs, metrics)."""

    def close(self) -> None:  # noqa: B027
        """Release anything kept warm."""
