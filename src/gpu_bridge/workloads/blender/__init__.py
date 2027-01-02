"""Blender: production-ready 3D assets from build scripts, existing models, or AI text/image to 3D.

Build scripts are arbitrary Python and .blend files can embed it, so `build`, which accepts both, is a trusted
operation: only the local CLI and MCP can submit it. REST clients get `convert` and `generate`.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, model_validator

from ...context import Check, Plan
from ...errors import BridgeError
from ...settings import Settings
from ..base import Input, Operation, Output, Workload, validate
from . import jobspec

PRESET = Literal["standard", "web", "game", "ar", "print"]
EXPORT = Literal["glb", "fbx", "usdz", "stl", "ply"]


class _Asset(Input):
    preset: PRESET = "web"
    exports: list[EXPORT] = Field(default_factory=lambda: ["glb"], min_length=1)
    targetSizeMetres: float | None = Field(None, gt=0, le=1000)
    textureSize: Literal[512, 1024, 2048, 4096] = 2048
    preview: bool = Field(True, description="also return a rendered PNG")


class Convert(_Asset):
    artifactId: str


class Generate(_Asset):
    prompt: str | None = Field(None, min_length=1, max_length=500)
    artifactId: str | None = Field(None, description="reference image, instead of a prompt")
    seed: int | None = Field(None, ge=0, lt=2**32)

    @model_validator(mode="after")
    def _one_source(self):
        if (self.prompt is None) == (self.artifactId is None):
            raise ValueError("give either prompt or artifactId")
        return self


ACCEPTS = {"convert": (".glb", ".stl", ".ply"), "generate": (".png", ".jpg")}
MODEL_OUTPUTS = ("model/gltf-binary", "application/octet-stream", "model/vnd.usdz+zip", "model/stl", "model/ply",
                 "image/png", "application/json")


def find_blender(settings: Settings) -> str | None:
    configured = settings.get("BLENDER_PATH")
    if configured:
        path = settings.path("BLENDER_PATH", "")
        return str(path) if path.is_file() else None
    exe = shutil.which("blender")
    if exe:
        return exe
    for pattern in (*(str(d / ".cache" / "blender" / "*" / name) for d in (settings.base, Path.cwd())
                      for name in ("blender.exe", "blender")),
                    r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
                    "/Applications/Blender.app/Contents/MacOS/Blender"):
        hits = sorted(h for h in glob.glob(pattern) if os.path.isfile(h))
        if hits:
            return hits[-1]
    return None


class BlenderWorkload(Workload):
    id = "blender"
    version = "1"
    licenses = {"Blender": "GPL", "TripoSR": "MIT", "SDXL-Turbo": "Stability AI Community License",
                "Hunyuan3D-2mini (build only)": "Tencent Hunyuan Non-Commercial"}
    resources = {"gpu": "optional for models and scripts (CPU works, slower); NVIDIA CUDA to generate"}
    operations = {
        "build": Operation("Full pipeline from a bpy script, a model file or AI generation; returns every file",
                           jobspec.BuildSpec, ("*/*",), ("local", "colab"), trusted=True),
        "convert": Operation("Clean up, bake and export an uploaded model", Convert, MODEL_OUTPUTS, ("local", "colab")),
        "generate": Operation("Text or image to 3D with TripoSR", Generate, MODEL_OUTPUTS, ("colab",)),
    }
    templates = {kind: functools.partial(jobspec.scaffold, kind) for kind in ("script", "import", "generate")}

    def __init__(self, settings):
        super().__init__(settings)
        self.series = settings.get("BLENDER_VERSION", "4.5")
        self.dependencies = {"blender": self.series}

    def attach(self, operation, data, base, add) -> dict:
        if operation != "build" or data.get("files"):
            return data
        source, files = jobspec.local_files(validate(jobspec.Source, data.get("source"), "input.source."), base)
        return {**data, "source": source, "files": {name: add(path) for name, path in files.items()}}

    def _spec(self, operation, data, artifact) -> jobspec.BuildSpec:
        """convert and generate are restricted ways to describe a build."""
        if operation == "build":
            return data
        source: dict = {"type": "import"} if operation == "convert" else {
            "type": "generate", "generator": "triposr", "prompt": data.prompt, "seed": data.seed}
        files = {}
        if data.artifactId:
            name = artifact(data.artifactId)["filename"]
            files[name] = data.artifactId
            source["file" if operation == "convert" else "image"] = name
        return jobspec.BuildSpec.model_validate({
            "name": "asset", "preset": data.preset, "source": source, "exports": data.exports, "files": files,
            "pipeline": {"target_size_m": data.targetSizeMetres, "texture_size": data.textureSize},
            "previews": {"enabled": data.preview, "views": False, "wireframe": False, "turntable_frames": 0}})

    def check(self, operation, data, client, backend, artifact) -> None:
        if operation != "build" and data.artifactId:
            ext = Path(artifact(data.artifactId)["filename"]).suffix
            if ext not in ACCEPTS[operation]:
                raise BridgeError("INVALID_INPUT", f"{operation} accepts {', '.join(ACCEPTS[operation])}, not {ext}")
        spec = self._spec(operation, data, artifact)
        for name, artifact_id in spec.files.items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise BridgeError("INVALID_INPUT", f"input.files: {name!r} is not a plain relative path")
            artifact(artifact_id)
        main = getattr(spec.source, jobspec.SCRIPT_OR_MODEL[spec.source.type])
        if main and main not in spec.files:
            raise BridgeError("INVALID_INPUT", f"input.files has no entry for {main}")
        if spec.source.type == "generate" and backend == "local":
            raise BridgeError("UNSUPPORTED_BACKEND", "AI generation does not run on the local backend",
                              "It installs packages into the runtime's Python. Use colab.")

    def resolved(self, operation, data) -> dict:
        return jobspec.resolve(data) if operation == "build" else super().resolved(operation, data)

    def problem(self, backend: str) -> str | None:
        if backend == "local" and not find_blender(self.settings):
            return "no Blender found: set GPU_BRIDGE_BLENDER_PATH, or put blender on PATH"
        return None

    def prepare(self, operation, data, client, artifact) -> Plan:
        spec = self._spec(operation, data, lambda a: artifact(a)[0])
        job = {**jobspec.resolve(spec), "blender_version": spec.blender_version or self.series}
        return Plan(job, {name: str(artifact(a)[1]) for name, a in spec.files.items()})

    def run_local(self, plan, work, ctx) -> dict:
        plan.job["blender"] = find_blender(self.settings)
        return super().run_local(plan, work, ctx)

    def collect(self, operation, data, out_dir, summary) -> tuple[list[Output], dict]:
        try:
            report = json.loads((out_dir / "report.json").read_text("utf-8"))
        except (OSError, ValueError) as e:
            raise BridgeError("PIPELINE_ERROR", "Blender produced no report") from e
        if operation == "build":  # the whole tree, so that the paths in report.json stay valid
            files = (p.relative_to(out_dir) for p in sorted(out_dir.rglob("*")) if p.is_file())
            outputs = [Output(out_dir / p, p.as_posix()) for p in files if p.parts[0] != "logs"]
        else:
            names = [p for kind, paths in report.get("files", {}).items() if kind != "textures" for p in paths]
            names += [p for k, p in report.get("previews", {}).items() if k == "beauty"] + ["report.json"]
            outputs = [Output(out_dir / n, Path(n).name) for n in dict.fromkeys(names) if (out_dir / n).is_file()]
        return outputs, {"qualityChecksPassed": summary.get("passed"), "triangles": summary.get("triangles"),
                         "dimensionsMetres": summary.get("dimensions_m"),
                         "failedChecks": summary.get("failed_checks"), "warnings": summary.get("warnings")}

    def describe(self, client) -> dict:
        return {"presets": jobspec.PRESETS}

    def checks(self) -> list[Check]:
        exe = find_blender(self.settings)
        return [Check("Blender on this host", bool(exe), exe or "not found", self.problem("local") or "")]
