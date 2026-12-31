"""Configuration from .env (see .env.example)."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

HOME_DIR = Path.home() / ".colab-blender"


def env_file() -> Path | None:
    for cand in (os.environ.get("COLAB_BLENDER_ENV"), Path.cwd() / ".env", HOME_DIR / ".env"):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _find_chrome() -> str | None:
    candidates = [
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
        p = shutil.which(name)
        if p:
            return p
    return None


@dataclass
class Config:
    gcp_project_id: str = ""
    gcs_bucket: str = ""
    credentials: str = ""
    gcs_prefix: str = "colab-blender"
    signed_url_hours: int = 8
    colab_notebook_url: str = ""
    chrome_path: str | None = None
    chrome_profile_dir: str = str(HOME_DIR / "chrome-profile")
    chrome_debug_port: int = 9333
    chrome_headless: bool = False
    blender_version: str = "4.5"
    local_blender_path: str = ""
    output_dir: str = "./out"
    source: str | None = None
    state_dir: Path = field(default_factory=lambda: Path.cwd() / ".colab-blender")

    @classmethod
    def load(cls) -> Config:
        path = env_file()
        vals = {**(dotenv_values(path) if path else {}), **{k: v for k, v in os.environ.items()}}
        base = path.parent if path else Path.cwd()

        def get(key, default=""):
            v = vals.get(key)
            return v if v not in (None, "") else default

        def p(v):
            if not v:
                return v
            v = os.path.expanduser(os.path.expandvars(v))
            return str((base / v).resolve()) if not os.path.isabs(v) else v

        return cls(
            gcp_project_id=get("GCP_PROJECT_ID"),
            gcs_bucket=get("GCS_BUCKET").removeprefix("gs://").strip("/"),
            credentials=p(get("GOOGLE_APPLICATION_CREDENTIALS")),
            gcs_prefix=get("GCS_PREFIX", "colab-blender").strip("/"),
            signed_url_hours=int(get("SIGNED_URL_HOURS", "8")),
            colab_notebook_url=get("COLAB_NOTEBOOK_URL"),
            chrome_path=get("CHROME_PATH") or _find_chrome(),
            chrome_profile_dir=p(get("CHROME_PROFILE_DIR", str(HOME_DIR / "chrome-profile"))),
            chrome_debug_port=int(get("CHROME_DEBUG_PORT", "9333")),
            chrome_headless=get("CHROME_HEADLESS", "false").lower() in ("1", "true", "yes"),
            blender_version=get("BLENDER_VERSION", "4.5"),
            local_blender_path=p(get("LOCAL_BLENDER_PATH")),
            output_dir=p(get("OUTPUT_DIR", "./out")),
            source=str(path) if path else None,
            state_dir=base / ".colab-blender",
        )

    def missing_for_colab(self) -> list[str]:
        miss = []
        if not self.gcs_bucket:
            miss.append("GCS_BUCKET")
        if not self.credentials or not os.path.isfile(self.credentials):
            miss.append("GOOGLE_APPLICATION_CREDENTIALS (service-account JSON key file)")
        if not self.colab_notebook_url:
            miss.append("COLAB_NOTEBOOK_URL")
        if not self.chrome_path:
            miss.append("CHROME_PATH (Chrome/Edge not found)")
        return miss
