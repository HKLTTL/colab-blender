# Blender: 3D assets

`build` turns a job file into a complete asset. API clients get [restricted operations](GPU_BRIDGE.md#blender-for-api-clients)
instead, because build scripts and .blend files can run code.

| `source.type` | input | typical use |
|---|---|---|
| `script` | a bpy build script ([BLENDER_SCRIPTS.md](BLENDER_SCRIPTS.md)) | agent-authored procedural models |
| `import` | obj / fbx / glb / gltf / usd(z) / ply / stl / abc / blend (+ textures) | clean up, optimise and convert existing assets |
| `generate` | `prompt` (text→image→3D) or `image` (image→3D); Colab only | TripoSR (MIT) or Hunyuan3D-2mini (non-commercial) |

Pipeline: build or import → convert to meshes → join → clean up (merge doubles, loose and degenerate geometry, normals) →
scale and origin → **retopology** (decimate or voxel-remesh to `target_tris` when over budget) → triangulate → UV unwrap →
**bake** PBR maps (high→low when retopologised) → one clean Principled material → LODs → export → Cycles previews → QA,
including a GLB re-import round-trip.

For the local backend, install Blender 4.5 LTS and put it on PATH or set `GPU_BRIDGE_BLENDER_PATH`.

## Output

```
<output folder>/<job id>/
  model/       <name>.glb (+ _LOD1.._LODn.glb), <name>.fbx (all LODs), <name>.usdz, obj/, <name>.stl, <name>.blend
  textures/    <name>_basecolor.png, _roughness, _metallic, _normal (OpenGL/glTF convention), _ao, _orm (packed R=AO G=Rough B=Metal)
  previews/    beauty.png, views/{front,right,back,top}.png, wireframe.png, turntable.mp4
  report.json  machine-readable QA (stats, checks, files)
  report.md    human-readable QA
  job.json     fully resolved job (presets applied)
```

## Job file

```yaml
workload: blender
operation: build
backend: colab                  # colab | local
input:
  name: wooden_chair            # [A-Za-z0-9_-]; used for file names
  preset: standard              # standard | web | game | ar | hero | print

  source:
    type: script                # script | import | generate
    # script
    script: ./chair.py
    params: {seat_height: 0.45} # passed to the script as PARAMS
    # import
    file: ./model.fbx
    extra_files: ["textures/*"] # globs, uploaded keeping paths relative to `file`
    # generate
    prompt: "an antique bronze oil lantern"   # text -> SDXL-Turbo image -> 3D
    image: ./reference.png                    # or image -> 3D directly
    generator: triposr          # triposr (MIT) | hunyuan3d-mini (Tencent non-commercial licence)
    seed: 7
    mc_resolution: 256          # TripoSR marching-cubes resolution
    material: {color: "#8a8f98", roughness: 0.4, metallic: 1.0}  # override for untextured output
    # import + generate
    rotate_deg: [90, 0, 0]      # fix the up-axis (check previews/views/front.png)

  pipeline:                     # unset values come from the preset
    target_size_m: null         # scale so the longest side = N metres (set this for generate/import)
    origin: bottom_center       # bottom_center | center | keep
    join: true                  # merge into one object (forced when retopologising)
    cleanup: true
    merge_distance: 0.0001
    shading: keep               # keep | smooth | auto (smooth by angle) | flat   (generate defaults to auto)
    triangulate: true           # keeps tangent space consistent with the baked normal map
    retopo: auto                # auto (decimate if > 1.25 x target_tris) | none | decimate | remesh
    target_tris: 50000
    uv: auto                    # auto (unwrap if missing) | smart (always re-unwrap) | keep
    bake: auto                  # auto (procedural materials / retopo / no UVs) | always | never
    texture_size: 2048          # 512 | 1024 | 2048 | 4096 | 8192
    maps: [basecolor, roughness, metallic, normal, ao]   # + emission, alpha
    bake_samples: 16
    lods: [1.0, 0.5, 0.25]      # decimation ratios; LOD0 first
    draco: false                # Draco mesh compression in GLB (smaller, but needs decoder support)

  exports: [glb, fbx, usdz, blend]   # glb gltf fbx usdz usd obj stl ply blend

  previews:
    enabled: true
    beauty: true                # previews/beauty.png
    views: true                 # previews/views/{front,right,back,top}.png (orthographic)
    wireframe: true             # previews/wireframe.png
    turntable_frames: 72        # previews/turntable.mp4 (0 = off)
    resolution: 1600
    samples: 128
    hdri: studio                # studio city courtyard forest interior night sunrise sunset

  qa:
    max_tris: 55000             # default: 1.1 x target_tris
    max_texture_size: 4096
    fail_on: [empty, missing_uvs, over_budget, roundtrip_mismatch]
    # all check ids: over_budget empty non_manifold open_boundaries missing_uvs degenerate_faces
    #                scale texture_size roundtrip_mismatch

  blender_version: "4.5"        # series for remote runtimes; default GPU_BRIDGE_BLENDER_VERSION
  cycles_device: null           # OPTIX | CUDA | CPU (auto: OptiX when the driver has it)
```

`backend` and `runtime` are described in [WORKFLOW.md](WORKFLOW.md#job-files).

## Presets: which one to use

| preset | use for | exports | LOD0 budget | textures | LODs |
|---|---|---|---|---|---|
| **standard** *(default)* | general-purpose deliverable | GLB, FBX, USDZ, .blend | 50k tris | 2K | 1, ½, ¼ |
| web | three.js, `<model-viewer>`, e-commerce | GLB, USDZ | 30k | 2K | – |
| game | Unity / Unreal / Godot props | GLB, FBX (with `_LODn`), .blend | 50k | 2K | 1, ½, ¼, ⅒ |
| ar | Apple AR Quick Look, Android Scene Viewer | USDZ, GLB | 100k | 2K | – |
| hero | film, archviz, marketing renders | .blend, USD, FBX, GLB | 500k | 4K (+emission) | – |
| print | 3D printing | STL, OBJ, .blend | 300k | none | – |

**Recommendation:** treat **GLB as the master format**. It is the most portable PBR format:
web, Unity (glTFast), Unreal (glTF importer), Godot, Blender, Windows/macOS viewers and Android
all read it. Add **FBX** only for engines or DCC tools that need it; it carries all LODs with
`_LODn` naming, so Unity/Unreal build LOD groups automatically. Add **USDZ** for Apple AR. Keep
the **.blend** as the editable source. Textures use the metal/roughness workflow with an
OpenGL-convention normal map, which is what glTF expects. Unreal users can plug in the packed
`_orm.png`.

Budgets come from common platform guidance: under 100k triangles and textures up to 2048 px
for mobile AR; 30k or fewer for fast web loading; 50k LOD0 for a mid-size game prop.
