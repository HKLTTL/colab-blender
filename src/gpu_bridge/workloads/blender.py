"""Blender through the bridge: converting uploaded models, and AI text/image to 3D.

Build scripts are arbitrary Python, so `source.type: script` stays with the trusted `cb` CLI and the
existing MCP tools, and .blend uploads (which can embed scripts) are not accepted.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from colab_blender import jobspec
from colab_blender.backends import local
from colab_blender.jobs import CBError

from ..errors import BridgeError
from .base import Input, Operation, Output, Plan, Workload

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


class BlenderWorkload(Workload):
    id = "blender"
    version = "1"
    licenses = {"Blender": "GPL", "TripoSR": "MIT", "SDXL-Turbo": "Stability AI Community License"}
    resources = {"gpu": "optional for convert (CPU works, slower); NVIDIA CUDA for generate"}
    operations = {
        "convert": Operation("Clean up, bake and export an uploaded model", Convert, MODEL_OUTPUTS, ("local", "colab")),
        "generate": Operation("Text or image to 3D with TripoSR", Generate, MODEL_OUTPUTS, ("colab",)),
    }

    def __init__(self, settings):
        super().__init__(settings)
        self.dependencies = {"blender": settings.cfg.blender_version}

    def check(self, operation, data, client, artifact) -> None:
        if data.artifactId:
            ext = Path(artifact(data.artifactId)["filename"]).suffix
            if ext not in ACCEPTS[operation]:
                raise BridgeError("INVALID_INPUT", f"{operation} accepts {', '.join(ACCEPTS[operation])}, not {ext}")

    def setup_problem(self, backend: str) -> str | None:
        if backend == "local":
            try:
                local.find_blender(self.settings.cfg)
            except CBError as e:
                return e.message
        return None

    def prepare(self, operation, data, client, runtime, workdir, artifact) -> Plan:
        source: dict = {"type": "import"} if operation == "convert" else {
            "type": "generate", "generator": "triposr", "prompt": data.prompt, "seed": data.seed}
        if data.artifactId:
            row, path = artifact(data.artifactId)
            shutil.copy2(path, workdir / row["filename"])
            source["file" if operation == "convert" else "image"] = row["filename"]
        spec = jobspec.JobSpec.model_validate({
            "name": "asset", "preset": data.preset, "source": source, "exports": data.exports,
            "pipeline": {"target_size_m": data.targetSizeMetres, "texture_size": data.textureSize},
            "previews": {"enabled": data.preview, "views": False, "wireframe": False, "turntable_frames": 0},
            "runtime": {k: v for k, v in runtime.items() if k in ("gpu", "timeout_minutes")}})
        job, inputs = jobspec.resolve(spec, str(workdir), job_id=runtime["job_id"])
        return Plan({"workload": self.id, **job}, inputs)

    def run_local(self, plan, rec, ctx) -> None:
        local.run(self.settings.cfg, plan.job, plan.inputs, rec, ctx.log, ctx.cancel)

    def collect(self, data, out_dir, summary) -> tuple[list[Output], dict]:
        try:
            report = json.loads((out_dir / "report.json").read_text("utf-8"))
        except (OSError, ValueError) as e:
            raise BridgeError("PIPELINE_ERROR", "Blender produced no report") from e
        names = [p for kind, paths in report.get("files", {}).items() if kind != "textures" for p in paths]
        names += [p for k, p in report.get("previews", {}).items() if k == "beauty"] + ["report.json"]
        outputs = [Output(out_dir / n, Path(n).name) for n in dict.fromkeys(names) if (out_dir / n).is_file()]
        return outputs, {"qualityChecksPassed": summary.get("passed"), "triangles": summary.get("triangles"),
                         "failedChecks": summary.get("failed_checks"), "warnings": summary.get("warnings")}
