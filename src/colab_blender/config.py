"""Configuration from .env (see .env.example)."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from .jobs import CBError

HOME_DIR = Path.home() / ".colab-blender"
DEFAULT_PROFILE = "default"  # the plain .env, without an overlay
DEFAULT_PORT = 9333
RUNNER = "runner.ipynb"


def env_file() -> Path | None:
    for cand in (os.environ.get("COLAB_BLENDER_ENV"), Path.cwd() / ".env", HOME_DIR / ".env"):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def read_env() -> tuple[Path | None, dict]:
    """(.env path, its values overridden by environment variables)."""
    path = env_file()
    return path, {**(dotenv_values(path) if path else {}), **os.environ}


def profile_file(name: str, base: Path) -> Path:
    """`.env.<name>` next to the main .env."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in (DEFAULT_PROFILE, "example"):
        raise CBError("CONFIG", f"Invalid profile name {name!r}",
                      "Use lowercase letters, digits, - and _ ('default' and 'example' are reserved).")
    return base / f".env.{name}"


def list_profiles() -> list[str]:
    env = env_file()
    if not env:
        return []
    names = [p.name.removeprefix(".env.") for p in env.parent.glob(".env.*") if p.is_file()]
    return sorted(n for n in names if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", n) and n not in (DEFAULT_PROFILE, "example"))


def add_profile(name: str) -> Path:
    """Create `.env.<name>` with its own Chrome profile directory and debugging port."""
    env = env_file()
    if not env:
        raise CBError("CONFIG", "No .env found", "Run `cb init` first; profiles extend it.")
    path = profile_file(name, env.parent)
    if path.exists():
        raise CBError("CONFIG", f"{path} already exists", "Edit it, or choose another name.")
    used = {Config.load(p).chrome_debug_port for p in (DEFAULT_PROFILE, *list_profiles())}
    port = next(p for p in range(DEFAULT_PORT + 1, 65535) if p not in used)
    path.write_text(f"""# colab-blender profile '{name}'. Settings here override .env; everything else is inherited.
# Use it with: cb <command> --profile {name}
CHROME_PROFILE_DIR=~/.colab-blender/chrome-profile-{name}
CHROME_DEBUG_PORT={port}

# Optional overrides, for example a separate bucket and key:
# GCP_PROJECT_ID=
# GCS_BUCKET=
# GOOGLE_APPLICATION_CREDENTIALS=./secrets/{name}-sa.json
# COLAB_NOTEBOOK_URL=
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
class Config:
    gcp_project_id: str = ""
    gcs_bucket: str = ""
    credentials: str = ""
    gcs_prefix: str = "colab-blender"
    signed_url_hours: int = 8
    colab_notebook_url: str = ""
    chrome_path: str | None = None
    chrome_profile_dir: str = str(HOME_DIR / "chrome-profile")
    chrome_debug_port: int = DEFAULT_PORT
    chrome_headless: bool = False
    blender_version: str = "4.5"
    local_blender_path: str = ""
    output_dir: str = "./out"
    source: str | None = None
    profile: str = DEFAULT_PROFILE
    state_dir: Path = field(default_factory=lambda: Path.cwd() / ".colab-blender")

    @classmethod
    def load(cls, profile: str | None = None) -> Config:
        """Precedence: profile file > environment variables > .env."""
        path, vals = read_env()
        base = path.parent if path else Path.cwd()
        profile = profile or vals.get("COLAB_BLENDER_PROFILE") or DEFAULT_PROFILE
        if profile != DEFAULT_PROFILE:
            pf = profile_file(profile, base)
            if not pf.is_file():
                raise CBError("CONFIG", f"Unknown profile '{profile}' ({pf} not found)",
                              f"Create it with `cb profile add {profile}`, or see `cb profile list`.")
            overlay = {k: v for k, v in dotenv_values(pf).items() if v}
            # Never inherit these two: the profile would silently use the default Google account.
            missing = [k for k in ("CHROME_PROFILE_DIR", "CHROME_DEBUG_PORT") if k not in overlay]
            if missing:
                raise CBError("CONFIG", f"{pf} must set {' and '.join(missing)}",
                              "Each profile needs its own Chrome directory and port.")
            vals.update(overlay)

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
            chrome_debug_port=int(get("CHROME_DEBUG_PORT", str(DEFAULT_PORT))),
            chrome_headless=get("CHROME_HEADLESS", "false").lower() in ("1", "true", "yes"),
            blender_version=get("BLENDER_VERSION", "4.5"),
            local_blender_path=p(get("LOCAL_BLENDER_PATH")),
            output_dir=p(get("OUTPUT_DIR", "./out")),
            source=str(path) if path else None,
            profile=profile,
            state_dir=base / ".colab-blender",
        )

    @property
    def login_cmd(self) -> str:
        return "cb login" + (f" --profile {self.profile}" if self.profile != DEFAULT_PROFILE else "")

    def notebook_url(self, gpu: str = "T4") -> str:
        """The runner notebook that requests `gpu`. Custom notebooks keep whatever GPU they were saved with."""
        url = self.colab_notebook_url
        if gpu in ("T4", "any", "none") or not url.endswith("/" + RUNNER):
            return url
        return url.removesuffix(RUNNER) + f"runner-{gpu.lower()}.ipynb"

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
