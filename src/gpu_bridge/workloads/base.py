"""The workload contract.

A workload is a folder: this class in __init__.py for the bridge's side, and remote/handler.py for the GPU's side
(see remote/run_job.py). Only remote/ is shipped to a runtime, so it must not import the rest of gpu_bridge.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from ..context import Check, Plan, RunContext
from ..errors import BridgeError
from ..processes import run_here
from ..settings import Settings


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


def validate(schema: type[BaseModel], data, prefix: str = "input.") -> BaseModel:
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        # Report which fields are wrong without echoing their values.
        detail = "; ".join(f"{prefix}{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}"
                           for x in e.errors(include_input=False))
        raise BridgeError("INVALID_INPUT", detail, "The capabilities list the input schemas.") from e


@dataclass(frozen=True)
class Operation:
    description: str
    schema: type[BaseModel]
    outputs: tuple[str, ...]  # media types
    backends: tuple[str, ...]
    trusted: bool = False     # only for the local CLI and MCP, never for REST clients: it can run code


@dataclass
class Output:
    path: Path
    filename: str


class Workload(ABC):
    id: str
    version: str
    dependencies: dict[str, str]
    licenses: dict[str, str]
    resources: dict[str, str]
    operations: dict[str, Operation]
    templates: dict[str, Callable[[str], dict[str, str]]] = {}  # `gpu-bridge new`: name -> {file name: content}

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def remote_dir(self) -> Path:
        return Path(inspect.getfile(type(self))).parent / "remote"

    # ------------------------------------------------------------------ before the job is queued
    def parse(self, operation: str, data: dict) -> BaseModel:
        return validate(self.operations[operation].schema, data)

    def attach(self, operation: str, data: dict, base: Path, add: Callable[[Path], str]) -> dict:
        """CLI and MCP only: replace local paths (relative to `base`) in the input with artifact ids from `add`."""
        return data

    @abstractmethod
    def check(self, operation: str, data, client: str, backend: str, artifact: Callable[[str], dict]) -> None:
        """Checks beyond the schema. `artifact` looks up one of the client's artifacts."""

    def resolved(self, operation: str, data) -> dict:
        """The input with its defaults filled in, for `gpu-bridge validate`."""
        return data.model_dump(mode="json")

    @abstractmethod
    def problem(self, backend: str) -> str | None:
        """Why this workload cannot run on `backend` right now, or None."""

    # ------------------------------------------------------------------ the job
    @abstractmethod
    def prepare(self, operation: str, data, client: str, artifact: Callable[[str], tuple[dict, Path]]) -> Plan: ...

    def run_local(self, plan: Plan, work: Path, ctx: RunContext) -> dict:
        """Run on this host, writing to work/out. Returns the handler's summary."""
        return run_here(self.remote_dir, plan, work, ctx)

    @abstractmethod
    def collect(self, operation: str, data, out_dir: Path, summary: dict) -> tuple[list[Output], dict]:
        """Validate the worker's files. Returns (outputs, metrics)."""

    # ------------------------------------------------------------------ host
    def describe(self, client: str) -> dict:
        """Extra entries for this workload in the capabilities."""
        return {}

    def install(self) -> None:
        raise BridgeError("CONFIG", f"{self.id} has no installer", "See docs/GPU_BRIDGE.md.")

    def checks(self) -> list[Check]:
        problem = self.problem("local")
        return [Check(f"{self.id} on this host", problem is None, problem or "ready")]

    def close(self) -> None:  # noqa: B027
        """Release anything kept warm."""
