"""Settings from .env (GPU_BRIDGE_*, GPT_SOVITS_*), on top of colab-blender's own configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from colab_blender.config import Config, read_env

from .errors import BridgeError


@dataclass
class Settings:
    cfg: Config
    state_dir: Path
    clients_file: Path
    voices_dir: Path
    sovits_home: Path
    sovits_device: str = "cuda"
    paid_gpus: frozenset[str] = field(default_factory=frozenset)
    max_job_minutes: int = 30
    max_queued: int = 50
    max_queued_per_client: int = 10
    requests_per_minute: int = 120
    max_upload_bytes: int = 100 * 2**20
    retention_days: float = 7
    max_text_chars: int = 300

    @classmethod
    def load(cls, profile: str | None = None) -> Settings:
        cfg = Config.load(profile)
        env_path, env = read_env()
        base = env_path.parent if env_path else Path.cwd()

        def path(key: str, default: str) -> Path:
            return base / os.path.expanduser(os.path.expandvars(env.get(key) or default))

        def num(key: str, default, kind=int):
            try:
                value = kind(env.get(key) or default)
            except ValueError:
                value = 0
            if value <= 0:
                raise BridgeError("CONFIG", f"{key} must be a positive number")
            return value

        device = env.get("GPT_SOVITS_DEVICE") or "cuda"
        if device not in ("cuda", "cpu"):
            raise BridgeError("CONFIG", "GPT_SOVITS_DEVICE must be cuda or cpu")
        return cls(
            cfg=cfg,
            state_dir=cfg.state_dir / "bridge",
            clients_file=path("GPU_BRIDGE_CLIENTS_FILE", "secrets/gpu-bridge-clients.json"),
            voices_dir=path("GPU_BRIDGE_VOICES_DIR", "voices"),
            sovits_home=path("GPT_SOVITS_HOME", "~/.gpu-bridge/gpt-sovits"),
            sovits_device=device,
            paid_gpus=frozenset(g.strip() for g in (env.get("GPU_BRIDGE_PAID_GPUS") or "").split(",") if g.strip()),
            max_job_minutes=num("GPU_BRIDGE_MAX_JOB_MINUTES", 30),
            max_queued=num("GPU_BRIDGE_MAX_QUEUED", 50),
            max_queued_per_client=num("GPU_BRIDGE_MAX_QUEUED_PER_CLIENT", 10),
            requests_per_minute=num("GPU_BRIDGE_REQUESTS_PER_MINUTE", 120),
            max_upload_bytes=num("GPU_BRIDGE_MAX_UPLOAD_MB", 100) * 2**20,
            retention_days=num("GPU_BRIDGE_RETENTION_DAYS", 7, float),
            max_text_chars=num("GPU_BRIDGE_MAX_TEXT_CHARS", 300),
        )
