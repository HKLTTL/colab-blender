"""Backends: where jobs run. Each implements base.Backend; add a new one to ALL."""

from ..settings import Settings
from .base import Backend
from .colab import ColabBackend
from .local import LocalBackend

ALL: tuple[type[Backend], ...] = (LocalBackend, ColabBackend)
IDS = tuple(b.id for b in ALL)


def load_backends(settings: Settings) -> dict[str, Backend]:
    return {b.id: b(settings) for b in ALL}
