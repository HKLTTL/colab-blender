"""The `build` input (docs/BLENDER.md) -> validated, preset-resolved job for the pipeline."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...errors import BridgeError

MAPS = Literal["basecolor", "roughness", "metallic", "normal", "ao", "emission", "alpha"]
SCRIPT_OR_MODEL = {"script": "script", "import": "file", "generate": "image"}  # source.type -> its file field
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


class BuildSpec(_M):
    name: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    preset: Literal["standard", "web", "game", "ar", "hero", "print"] = "standard"
    source: Source
    pipeline: Pipeline = Field(default_factory=Pipeline)
    exports: list[FORMATS] | None = None
    previews: Previews = Field(default_factory=Previews)
    qa: QA = Field(default_factory=QA)
    blender_version: str | None = Field(None, pattern=r"^\d+\.\d+$", description="series to install, e.g. 4.5")
    cycles_device: Literal["OPTIX", "CUDA", "CPU"] | None = None
    files: dict[str, str] = Field(default_factory=dict, description="name on the runner -> artifactId; the CLI and "
                                  "MCP fill this in from the paths in `source`")


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def local_files(source: Source, base: Path) -> tuple[dict, dict[str, Path]]:
    """Resolve the local paths in `source`. Returns (source with runner-relative names, {name: local path})."""
    src = source.model_dump(exclude_none=True, exclude_unset=True, exclude={"extra_files"})
    key = SCRIPT_OR_MODEL[source.type]
    if not src.get(key):
        return src, {}
    main = Path(os.path.normpath(base / src[key]))
    if not main.is_file():
        raise BridgeError("INVALID_INPUT", f"source.{key}: {main} not found")
    files = {main.name: main}
    src[key] = main.name
    for pattern in source.extra_files:
        matches = [Path(os.path.normpath(m)) for m in glob.glob(str(base / pattern), recursive=True)]
        if not matches:
            raise BridgeError("INVALID_INPUT", f"source.extra_files: nothing matches {pattern}")
        for m in matches:
            if m.is_file():
                # keep the layout relative to the main file, so relative texture paths still resolve
                inside = m.is_relative_to(main.parent)
                files[m.relative_to(main.parent).as_posix() if inside else m.name] = m
    return src, files


def resolve(spec: BuildSpec) -> dict:
    """The job for the in-Blender pipeline."""
    # Precedence: model defaults < preset < values the user actually wrote.
    preset = PRESETS[spec.preset]
    user = spec.model_dump(exclude_unset=True, exclude_none=True)
    job: dict[str, Any] = {"name": spec.name, "preset": spec.preset}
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
    job["source"] = spec.source.model_dump(exclude_none=True, exclude={"extra_files"})
    job["cycles_device"] = spec.cycles_device
    return job


def scaffold(kind: str, name: str) -> dict[str, str]:
    """Files for `gpu-bridge new`."""
    source = {
        "script": f"""    type: script
    script: ./{name}.py          # bpy build script (docs/BLENDER_SCRIPTS.md)
    params: {{}}""",
        "import": """    type: import
    file: ./model.fbx            # obj | fbx | glb/gltf | usd/usdz | ply | stl | abc | blend
    extra_files: ["textures/*"]
    # rotate_deg: [90, 0, 0]     # fix the up-axis if the import lies on its side""",
        "generate": """    type: generate
    prompt: "a weathered bronze oil lantern"   # or image: ./reference.png
    generator: triposr           # triposr (MIT) | hunyuan3d-mini (non-commercial)
    seed: 42""",
    }[kind]
    files = {"job.yaml": f"""workload: blender
operation: build
backend: colab                   # colab | local
runtime:
  gpu: T4                        # Colab only. T4 | L4 | A100 | G4 | H100 (paid except T4) | none
  timeoutMinutes: 60
input:                           # docs/BLENDER.md
  name: {name}
  preset: standard               # standard | web | game | ar | hero | print
  source:
{source}
  pipeline:
    target_size_m: null          # e.g. 0.9 -> longest side 0.9 m
  previews:
    turntable_frames: 72
"""}
    if kind == "script":
        files[f"{name}.py"] = '''"""Build script: create mesh objects in metres, Z up, floor at Z=0.
Globals: PARAMS, ASSET_NAME, kit. See docs/BLENDER_SCRIPTS.md."""

mat = kit.pbr("body", color="#8899aa", roughness=0.4)
body = kit.box("body", size=(0.4, 0.4, 0.4), location=(0, 0, 0.2), material=mat)
kit.bevel(body, width=0.01)
'''
    return files
