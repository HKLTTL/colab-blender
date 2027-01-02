"""Colab settings and account profiles.

A profile is a file .env.NAME next to the .env. It overrides any setting for one Google account, and must have its
own Chrome directory and port.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ... import storage
from ...errors import BridgeError
from ...settings import HOME_DIR, PREFIX, Settings, read_values

DEFAULT_PROFILE = "default"  # the plain .env, without an overlay
DEFAULT_PORT = 9333
RUNNER = "runner.ipynb"
NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
RESERVED = (DEFAULT_PROFILE, "example")


def profile_file(name: str, base: Path) -> Path:
    if not NAME.fullmatch(name) or name in RESERVED:
        raise BridgeError("CONFIG", f"Invalid profile name {name!r}",
                          "Use lowercase letters, digits, - and _ ('default' and 'example' are reserved).")
    return base / f".env.{name}"


def list_profiles(settings: Settings) -> list[str]:
    names = [p.name.removeprefix(".env.") for p in settings.base.glob(".env.*") if p.is_file()]
    return sorted(n for n in names if NAME.fullmatch(n) and n not in RESERVED)


def add_profile(settings: Settings, name: str) -> Path:
    """Create `.env.<name>` with its own Chrome directory and debugging port."""
    if not settings.source:
        raise BridgeError("CONFIG", "No .env found", "Run `gpu-bridge init` first; profiles extend it.")
    path = profile_file(name, settings.base)
    if path.exists():
        raise BridgeError("CONFIG", f"{path} already exists", "Edit it, or choose another name.")
    used = {ColabConfig.load(settings, p).chrome_debug_port for p in (DEFAULT_PROFILE, *list_profiles(settings))}
    port = next(p for p in range(DEFAULT_PORT + 1, 65535) if p not in used)
    path.write_text(f"""# GPU Bridge profile '{name}'. Settings here override .env; everything else is inherited.
GPU_BRIDGE_CHROME_PROFILE_DIR=~/.gpu-bridge/chrome-profile-{name}
GPU_BRIDGE_CHROME_DEBUG_PORT={port}

# Optional overrides, for example a separate bucket and key:
# GPU_BRIDGE_GCS_BUCKET=
# GPU_BRIDGE_GCS_CREDENTIALS=./secrets/{name}-sa.json
# GPU_BRIDGE_COLAB_NOTEBOOK_URL=
""", "utf-8")
    return path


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
class ColabConfig:
    settings: Settings  # with the profile's overrides; the bucket can differ per profile
    profile: str = DEFAULT_PROFILE
    notebook: str = ""
    chrome_path: str | None = None
    chrome_profile_dir: str = ""
    chrome_debug_port: int = DEFAULT_PORT
    chrome_headless: bool = False

    @classmethod
    def load(cls, settings: Settings, profile: str | None = None) -> ColabConfig:
        """Precedence: profile file > environment variables > .env."""
        profile = profile or settings.get("PROFILE", DEFAULT_PROFILE)
        if profile != DEFAULT_PROFILE:
            path = profile_file(profile, settings.base)
            if not path.is_file():
                raise BridgeError("CONFIG", f"Unknown profile '{profile}' ({path} not found)",
                                  f"Create it with `gpu-bridge colab profile add {profile}`.")
            values = read_values(path)
            # Never inherit these two: the profile would silently use the default Google account.
            missing = [PREFIX + k for k in ("CHROME_PROFILE_DIR", "CHROME_DEBUG_PORT") if k not in values]
            if missing:
                raise BridgeError("CONFIG", f"{path} must set {' and '.join(missing)}",
                                  "Each profile needs its own Chrome directory and port.")
            settings = settings.overlay(values)
        return cls(settings, profile, settings.get("COLAB_NOTEBOOK_URL"),
                   settings.get("CHROME_PATH") or _find_chrome(),
                   str(settings.path("CHROME_PROFILE_DIR", str(HOME_DIR / "chrome-profile"))),
                   settings.number("CHROME_DEBUG_PORT", DEFAULT_PORT),
                   settings.get("CHROME_HEADLESS").lower() in ("1", "true", "yes"))

    def command(self, command: str) -> str:
        return f"gpu-bridge {command}" + (f" --profile {self.profile}" if self.profile != DEFAULT_PROFILE else "")

    @property
    def login_command(self) -> str:
        return self.command("colab login")

    @property
    def signed_in_once(self) -> bool:
        return Path(self.chrome_profile_dir).is_dir()

    def notebook_url(self, gpu: str) -> str:
        """The runner notebook that requests `gpu`. Custom notebooks keep whatever GPU they were saved with."""
        if gpu in ("T4", "none") or not self.notebook.endswith("/" + RUNNER):
            return self.notebook
        return self.notebook.removesuffix(RUNNER) + f"runner-{gpu.lower()}.ipynb"

    def missing(self) -> list[str]:
        miss = storage.missing(self.settings)
        if not self.notebook:
            miss.append("GPU_BRIDGE_COLAB_NOTEBOOK_URL")
        if not self.chrome_path:
            miss.append("GPU_BRIDGE_CHROME_PATH (Chrome/Edge not found)")
        return miss
