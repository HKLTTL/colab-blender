"""Settings: GPU_BRIDGE_* from .env (see .env.example) and the environment.

The core's own settings are attributes. Plugins read theirs with get/path/number, so that a new
workload or backend needs no change here.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

from .errors import BridgeError

PREFIX = "GPU_BRIDGE_"
HOME_DIR = Path.home() / ".gpu-bridge"


def env_file() -> Path | None:
    explicit = os.environ.get("GPU_BRIDGE_ENV")
    if explicit:
        if not Path(explicit).is_file():
            raise BridgeError("CONFIG", f"GPU_BRIDGE_ENV points to {explicit}, which does not exist")
        return Path(explicit).resolve()
    return next((p for p in (Path.cwd() / ".env", HOME_DIR / ".env") if p.is_file()), None)


def read_values(path: Path) -> dict[str, str]:
    """The non-empty GPU_BRIDGE_* entries of an env file, without the prefix."""
    return {k.removeprefix(PREFIX): v for k, v in dotenv_values(path).items() if k.startswith(PREFIX) and v}


class Settings:
    def __init__(self, values: dict[str, str], base: Path, source: Path | None = None):
        self.values, self.base, self.source = values, base, source
        # Jobs, artifacts and logs. Inside ~/.gpu-bridge itself no second hidden directory is needed.
        self.state_dir = base / ("state" if base == HOME_DIR else ".gpu-bridge")
        self.clients_file = self.path("CLIENTS_FILE", "secrets/gpu-bridge-clients.json")
        self.output_dir = self.path("OUTPUT_DIR", "out")
        self.max_job_minutes = self.number("MAX_JOB_MINUTES", 60)
        self.max_queued = self.number("MAX_QUEUED", 50)
        self.max_queued_per_client = self.number("MAX_QUEUED_PER_CLIENT", 10)
        self.requests_per_minute = self.number("REQUESTS_PER_MINUTE", 120)
        self.max_upload_bytes = self.number("MAX_UPLOAD_MB", 100) * 2**20
        self.retention_days = self.number("RETENTION_DAYS", 7, float)

    @classmethod
    def load(cls) -> Settings:
        """Environment variables win over the .env file."""
        source = env_file()
        environment = {k.removeprefix(PREFIX): v for k, v in os.environ.items() if k.startswith(PREFIX) and v}
        return cls({**(read_values(source) if source else {}), **environment},
                   source.parent if source else Path.cwd(), source)

    def overlay(self, values: dict[str, str]) -> Settings:
        """A copy in which `values` win."""
        return Settings({**self.values, **values}, self.base, self.source)

    def get(self, key: str, default: str = "") -> str:
        return self.values.get(key) or default

    def path(self, key: str, default: str) -> Path:
        """Relative paths start at the folder of the .env in use."""
        return self.base / os.path.expanduser(os.path.expandvars(self.get(key, default)))

    def number(self, key: str, default, kind=int):
        try:
            value = kind(self.get(key) or default)
        except ValueError:
            value = 0
        if value <= 0:
            raise BridgeError("CONFIG", f"{PREFIX}{key} must be a positive number")
        return value
