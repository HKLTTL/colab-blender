"""Job specification (job.yaml) -> validated, preset-resolved job dict for the worker."""

from __future__ import annotations

import datetime as dt
import glob
import os
import re
import secrets
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

MAPS = Literal["basecolor", "roughness", "metallic", "normal", "ao", "emission", "alpha"]
FORMATS = Literal["glb", "gltf", "fbx", "usdz", "usd", "obj", "stl", "ply", "blend"]

# Recommended presets. `standard` is the default: GLB is the master interchange format
# (web, Unity via glTFast, Unreal glTF importer, Godot, Blender, three.js, Android), FBX
# for legacy DCC/engine pipelines, USDZ for Apple AR Quick Look, .blend as editable source.
PRESETS: dict[str, dict[str, Any]] = {
    "standard": {
        "pipeline": {"target_tris": 50_000, "texture_size": 2048, "lods": [1.0, 0.5, 0.25],
                     "maps": ["basecolor", "roughness", "metallic", "normal", "ao"]},
        "exports": ["glb", "fbx", "usdz", "blend"],
        "qa": {"max_texture_size": 4096},
    },
    "web": {  # three.js / <model-viewer> / e-commerce: small downloads
        "pipeline": {"target_tris": 30_000, "texture_size": 2048, "lods": [1.0],
                     "maps": ["basecolor", "roughness", "metallic", "normal", "ao"]},
        "exports": ["glb", "usdz"],
        "qa": {"max_texture_size": 2048},
    },
    "game": {  # Unity / Unreal / Godot props with LOD chain
        "pipeline": {"target_tris": 50_000, "texture_size": 2048, "lods": [1.0, 0.5, 0.25, 0.1],
                     "maps": ["basecolor", "roughness", "metallic", "normal", "ao"]},
        "exports": ["glb", "fbx", "blend"],
        "qa": {"max_texture_size": 4096},
    },
    "ar": {  # Apple AR Quick Look + Android Scene Viewer
        "pipeline": {"target_tris": 100_000, "texture_size": 2048, "lods": [1.0],
                     "maps": ["basecolor", "roughness", "metallic", "normal", "ao"]},
        "exports": ["usdz", "glb"],
        "qa": {"max_texture_size": 2048},
    },
    "hero": {  # film / archviz / marketing renders: high detail, no LODs
        "pipeline": {"target_tris": 500_000, "texture_size": 4096, "lods": [1.0], "triangulate": False,
                     "maps": ["basecolor", "roughness", "metallic", "normal", "ao", "emission"]},
        "exports": ["blend", "usd", "fbx", "glb"],
        "qa": {"max_texture_size": 8192},
    },
    "print": {  # 3D printing: watertight geometry matters, textures don't
        "pipeline": {"target_tris": 300_000, "bake": "never", "lods": [1.0], "uv": "keep"},
        "exports": ["stl", "obj", "blend"],
        "qa": {"fail_on": ["empty", "non_manifold", "open_boundaries", "roundtrip_mismatch"]},
        "previews": {"turntable_frames": 0},
    },
}

DEFAULT_FAIL_ON = ["empty", "missing_uvs", "over_budget", "roundtrip_mismatch"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_M):
    type: Literal["script", "import", "generate"]
    # script
    script: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    # import
    file: str | None = None
    extra_files: list[str] = Field(default_factory=list, description="globs: textures, .mtl, .bin …")
    # generate
    prompt: str | None = None
    image: str | None = None
    generator: Literal["triposr", "hunyuan3d-mini"] = "triposr"
    text2image_model: str = "stabilityai/sdxl-turbo"
    seed: int | None = None
    mc_resolution: int = 256
    material: dict[str, Any] | None = None
    # import + generate
    rotate_deg: list[float] | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.type == "script" and not self.script:
            raise ValueError("source.type=script needs source.script")
        if self.type == "import" and not self.file:
            raise ValueError("source.type=import needs source.file")
        if self.type == "generate" and not (self.prompt or self.image):
            raise ValueError("source.type=generate needs source.prompt or source.image")
        return self


class Pipeline(_M):
    target_size_m: float | None = Field(None, description="scale so the longest side is this many metres")
    origin: Literal["bottom_center", "center", "keep"] = "bottom_center"
    join: bool = True
    cleanup: bool = True
    merge_distance: float = 0.0001
    shading: Literal["keep", "smooth", "auto", "flat"] = "keep"
    triangulate: bool = True
    retopo: Literal["auto", "none", "decimate", "remesh"] = "auto"
    target_tris: int | None = None
    uv: Literal["auto", "smart", "keep"] = "auto"
    bake: Literal["auto", "always", "never"] = "auto"
    texture_size: Literal[512, 1024, 2048, 4096, 8192] | None = None
    maps: list[MAPS] | None = None
    bake_samples: int = 16
    lods: list[float] | None = None
    draco: bool = False


class Previews(_M):
    enabled: bool = True
    beauty: bool = True
    views: bool = True
    wireframe: bool = True
    turntable_frames: int = 72
    resolution: int = 1600
    samples: int = 128
    hdri: Literal["studio", "city", "courtyard", "forest", "interior", "night", "sunrise", "sunset"] = "studio"


class QA(_M):
    max_tris: int | None = None
    max_texture_size: int | None = None
    fail_on: list[str] | None = None


GPU_TYPES = ("T4", "L4", "A100", "G4", "H100")  # all but T4 need a paid Colab plan
GPU_CHOICES = (*GPU_TYPES, "any", "none")


class Runtime(_M):
    backend: Literal["colab", "local"] = "colab"
    gpu: Literal["T4", "L4", "A100", "G4", "H100", "any", "none"] = "T4"
    timeout_minutes: int = 60
    blender_version: str | None = None
    cycles_device: Literal["OPTIX", "CUDA", "CPU"] | None = None
    release_runtime: bool = True


class JobSpec(_M):
    version: int = 1
    name: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    preset: Literal["standard", "web", "game", "ar", "hero", "print"] = "standard"
    source: Source
    pipeline: Pipeline = Field(default_factory=Pipeline)
    exports: list[FORMATS] | None = None
    previews: Previews = Field(default_factory=Previews)
    qa: QA = Field(default_factory=QA)
    runtime: Runtime = Field(default_factory=Runtime)


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def load(path: str) -> tuple[JobSpec, str]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return JobSpec.model_validate(data), os.path.dirname(os.path.abspath(path))


def new_job_id(name: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32]
    return f"{slug}-{stamp}-{secrets.token_hex(2)}"


def resolve(spec: JobSpec, base_dir: str, job_id: str | None = None) -> tuple[dict, dict[str, str]]:
    """Return (worker job dict, {relative_input_path: absolute_local_path})."""
    # Precedence: model defaults < preset < values the user actually wrote.
    preset = PRESETS[spec.preset]
    user = spec.model_dump(exclude_unset=True, exclude_none=True)
    job = {}
    for section, model in (("pipeline", Pipeline), ("previews", Previews), ("qa", QA)):
        job[section] = _merge(_merge(model().model_dump(exclude_none=True), preset.get(section, {})),
                              user.get(section, {}))
    job["exports"] = spec.exports or preset["exports"]
    job["pipeline"].setdefault("texture_size", 2048)
    job["pipeline"].setdefault("lods", [1.0])
    job["qa"].setdefault("fail_on", DEFAULT_FAIL_ON)
    tt = job["pipeline"].get("target_tris")
    if tt and "max_tris" not in job["qa"]:
        job["qa"]["max_tris"] = int(tt * 1.1)
    if spec.source.type == "generate" and "shading" not in user.get("pipeline", {}):
        job["pipeline"]["shading"] = "auto"  # marching-cubes meshes look faceted when flat-shaded
    job["name"] = spec.name
    job["job_id"] = job_id or new_job_id(spec.name)
    job["preset"] = spec.preset

    src = spec.source.model_dump(exclude_none=True)
    inputs: dict[str, str] = {}

    def add(path_field: str):
        p = os.path.normpath(os.path.join(base_dir, src[path_field]))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"source.{path_field}: {p} not found")
        rel = os.path.basename(p)
        inputs[rel] = p
        src[path_field] = rel

    if spec.source.type == "script":
        add("script")
    elif spec.source.type == "import":
        main_dir = os.path.dirname(os.path.normpath(os.path.join(base_dir, src["file"])))
        add("file")
        for pattern in spec.source.extra_files:
            matches = glob.glob(os.path.join(base_dir, pattern), recursive=True)
            if not matches:
                raise FileNotFoundError(f"source.extra_files: nothing matches {pattern}")
            for m in map(os.path.normpath, matches):
                if os.path.isfile(m):
                    # keep layout relative to the main file so relative texture paths still resolve
                    rel = os.path.relpath(m, main_dir).replace("\\", "/")
                    if rel.startswith(".."):
                        rel = os.path.basename(m)
                    inputs[rel] = m
    elif spec.source.type == "generate" and spec.source.image:
        add("image")
    src.pop("extra_files", None)
    job["source"] = src
    job["runtime"] = spec.runtime.model_dump(exclude_none=True)
    return job, inputs


def scaffold(name: str, kind: str) -> str:
    """YAML template for `cb new`."""
    body = {
        "script": f"""source:
  type: script
  script: ./{name}.py        # bpy build script (see docs/AUTHORING.md)
  params: {{}}""",
        "import": """source:
  type: import
  file: ./model.fbx          # obj | fbx | glb/gltf | usd/usdz | ply | stl | abc | blend
  extra_files: ["textures/*"]
  # rotate_deg: [90, 0, 0]    # fix up-axis if the import lies on its side""",
        "generate": """source:
  type: generate
  prompt: "a weathered bronze oil lantern"   # or image: ./reference.png
  generator: triposr          # triposr (MIT) | hunyuan3d-mini (non-commercial)
  seed: 42
  # rotate_deg: [0, 0, 0]""",
    }[kind]
    return f"""version: 1
name: {name}
preset: standard             # standard | web | game | ar | hero | print
{body}
pipeline:
  target_size_m: null        # e.g. 0.9 -> longest side 0.9 m
  # texture_size: 2048
  # lods: [1.0, 0.5, 0.25]
# exports: [glb, fbx, usdz, blend]
previews:
  turntable_frames: 72
runtime:
  backend: colab             # colab | local
  gpu: T4                    # T4 | L4 | A100 | G4 | H100 (paid except T4) | any | none
  timeout_minutes: 60
"""
