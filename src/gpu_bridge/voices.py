"""Voice profiles: operator-managed directories <voices>/<id>/profile.yaml with a reference recording.

A profile without rights metadata is refused. Clients only ever see ids and languages.
"""

from __future__ import annotations

import datetime as dt
import re
import wave
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from colab_blender.worker.gpt_sovits import setup

from .errors import BridgeError

Language = Literal["en", "yue"]


class Rights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    basis: Literal["original", "licensed", "public-domain"]
    holder: str = Field(min_length=1, description="who owns the recording")
    evidence: str = Field(min_length=1, description="licence, contract or consent reference")
    approved_by: str = Field(min_length=1)
    approved_on: dt.date


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    model_version: str = setup.MODEL_VERSION
    reference_audio: str
    reference_text: str = Field(min_length=1)
    reference_language: Language
    languages: list[Language] = Field(min_length=1)
    rights: Rights
    clients: list[str] | None = Field(None, description="API clients allowed to use it; default: all")
    gpt_weights: str | None = None
    sovits_weights: str | None = None


class Voices:
    def __init__(self, root: Path):
        self.root = root

    def ids(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob("*/profile.yaml"))

    def load(self, voice_id: str) -> tuple[Profile, dict[str, Path]]:
        """Validated profile and its files. Raises BridgeError."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", voice_id) or not (self.root / voice_id / "profile.yaml").is_file():
            raise BridgeError("NOT_FOUND", "No such voice profile")
        base = (self.root / voice_id).resolve()

        def bad(message: str) -> BridgeError:
            return BridgeError("VOICE_PROFILE_INVALID", f"Voice profile '{voice_id}': {message}",
                               "An operator must fix it (gpu-bridge voice check).")

        try:
            profile = Profile.model_validate(yaml.safe_load((base / "profile.yaml").read_text("utf-8")))
        except ValidationError as e:
            raise bad("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())) from e
        except yaml.YAMLError as e:
            raise bad("profile.yaml is not valid YAML") from e
        if profile.model_version != setup.MODEL_VERSION:
            raise bad(f"model_version must be {setup.MODEL_VERSION}")
        files = {}
        for key in ("reference_audio", "gpt_weights", "sovits_weights"):
            name = getattr(profile, key)
            if name is None:
                continue
            path = (base / name).resolve()
            if not path.is_relative_to(base) or not path.is_file():
                raise bad(f"{key} must be a file inside the profile directory")
            files[key] = path
        try:
            with wave.open(str(files["reference_audio"])) as w:
                seconds = w.getnframes() / w.getframerate()
        except (wave.Error, EOFError) as e:
            raise bad("reference_audio must be a PCM WAV file") from e
        if not 3 <= seconds <= 10:
            raise bad(f"reference_audio must last 3 to 10 seconds (it lasts {seconds:.1f})")
        return profile, files

    def for_client(self, voice_id: str, client_id: str) -> tuple[Profile, dict[str, Path]]:
        profile, files = self.load(voice_id)
        if profile.clients is not None and client_id not in (*profile.clients, "operator"):
            raise BridgeError("NOT_FOUND", "No such voice profile")
        return profile, files

    def describe(self, client_id: str) -> list[dict]:
        out = []
        for voice_id in self.ids():
            try:
                p, _ = self.for_client(voice_id, client_id)
            except BridgeError:
                continue
            out.append({"id": voice_id, "version": p.version, "modelVersion": p.model_version, "languages": p.languages})
        return out
