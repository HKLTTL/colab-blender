"""FFmpeg helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from ...errors import BridgeError


def missing_tools() -> list[str]:
    return [t for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if proc.returncode:
        raise BridgeError("ENCODING_FAILED", f"{cmd[0]} failed: {proc.stderr.strip()[-300:]}")
    return proc.stdout


def duration(path: Path) -> float:
    try:
        return float(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]))
    except ValueError as e:
        raise BridgeError("ENCODING_FAILED", "The audio file has no readable duration") from e


def encode_mp3(src: Path, dest: Path, kbps: int) -> None:
    _run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map_metadata", "-1", "-ac", "1",
          "-c:a", "libmp3lame", "-b:a", f"{kbps}k", str(dest)])
