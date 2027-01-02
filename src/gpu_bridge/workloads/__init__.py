"""Workloads: what can run. Each one validates input, prepares a worker job, and collects the outputs."""

from ..settings import Settings
from .base import Operation, Output, Plan, Workload
from .blender import BlenderWorkload
from .gpt_sovits import GptSovitsWorkload

__all__ = ["Operation", "Output", "Plan", "Workload", "all_workloads"]


def all_workloads(settings: Settings) -> dict[str, Workload]:
    return {w.id: w for w in (GptSovitsWorkload(settings), BlenderWorkload(settings))}
