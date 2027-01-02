"""Workloads: what can run. Each is a folder that implements base.Workload; add a new one to ALL."""

from ..settings import Settings
from .base import Workload
from .blender import BlenderWorkload
from .gpt_sovits import GptSovitsWorkload

ALL: tuple[type[Workload], ...] = (BlenderWorkload, GptSovitsWorkload)
IDS = tuple(w.id for w in ALL)


def load_workloads(settings: Settings) -> dict[str, Workload]:
    return {w.id: w(settings) for w in ALL}
