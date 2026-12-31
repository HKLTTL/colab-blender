# Writing build scripts (`source.type: script`)

A build script is plain Blender Python that **creates mesh objects**. The pipeline handles
everything else: applying modifiers, joining, cleanup, UVs, GPU baking of procedural
materials, LODs, export and previews.

## Contract

- It runs in an **empty scene**: no default cube, camera or light.
- **Units are metres. Z is up. The object stands on the floor (Z = 0).** Build at real-world size.
  A chair seat sits at about 0.45 m and a mug is about 0.1 m tall.
- Globals: `PARAMS` (dict from `source.params`), `ASSET_NAME`, `cbkit` (helpers below), plus
  anything you import (`bpy`, `bmesh`, `mathutils`, `math`, `random`, …).
- You can use top-level code, or define `build(params)` and let the pipeline call it.
- Cameras, lights and objects with `hide_render = True` are discarded. Curves, text and
  metaballs are converted to meshes. **Modifiers are applied** (bevel, subdivision, array,
  mirror, solidify, boolean…).
- Use **Principled BSDF** materials. Procedural node setups (noise, wave, color ramp, bump,
  Mix Shader of Principled BSDFs, vertex colours) are fine because they get baked. Glass,
  transmission, SSS and volumes don't bake into a metal/rough PBR set, so avoid them for game
  or web assets.
- Seed any randomness (`random.seed(PARAMS.get("seed", 0))`) so reruns are reproducible.

## cbkit helpers

```python
mat  = cbkit.pbr("paint", color="#3a6ea5", roughness=0.4, metallic=0.0)   # flat PBR
wood = cbkit.wood("oak", light="#c99a63", dark="#8a5a2e", grain_axis="X") # procedural, grain along X
m    = cbkit.metal("steel", color="#9a9ca1", roughness=0.35)              # noisy-roughness metal
p    = cbkit.worn_paint("paint", color="#c0392b", under="#6b6b6b", wear=0.35)

ob = cbkit.box("seat", size=(0.44, 0.42, 0.035), location=(0, 0, 0.45), material=wood)
ob = cbkit.cylinder("leg", radius=0.02, depth=0.45, location=(0, 0, 0.225), vertices=32, material=m)
ob = cbkit.sphere("knob", radius=0.03, location=(0, 0, 1)); ob = cbkit.torus("ring", 0.1, 0.01)
cbkit.bevel(ob, width=0.004, segments=3)   # rounds hard edges: the single biggest realism win
cbkit.subsurf(ob, levels=2)
cbkit.assign(ob, mat)
cbkit.hex_color("#ff8800")                 # -> linear RGBA
```

## Quality checklist (what separates "professional" from "programmer art")

1. **Bevel every hard edge** (`cbkit.bevel`, 2–5 mm on furniture). Real objects never have perfectly sharp edges, and bevels catch highlights.
2. **Real proportions.** Look up reference dimensions before modelling.
3. **Material variety and wear.** Use 2–4 materials with roughness variation. Pure flat colours read as fake.
4. **Grain and pattern direction.** Make one wood material per grain direction (`grain_axis`).
5. **No interpenetrating junk.** Parts may touch or overlap slightly, but don't leave hidden geometry inside.
6. **Budget.** Stay well under the preset's `target_tris` (standard/game 50k, web 30k, AR 100k). Use `vertices=24–48` on cylinders, not 256.
7. **Check the previews** (`beauty.png`, `views/*.png`, `wireframe.png`) after every run, and iterate.

## Example

See [`examples/wooden_chair/chair.py`](../examples/wooden_chair/chair.py).

## Debugging

- Python errors in the script fail the job with `PIPELINE_ERROR`. `cb logs <job_id>` shows the
  traceback.
- To iterate fast, set `runtime.backend: local` with a local Blender, and use
  `previews: {views: false, turntable_frames: 0, samples: 32}`.
