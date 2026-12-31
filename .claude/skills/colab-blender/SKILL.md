---
name: colab-blender
description: Create production-ready 3D models (GLB/FBX/USDZ/OBJ/STL/.blend with baked PBR textures, LODs, previews, QA report) by running headless Blender on a free Google Colab T4 GPU. Use when asked to model, generate, convert, optimise or export a 3D asset, write a Blender/bpy build script, or turn a prompt or image into a 3D model.
---

# colab-blender

Contract: `docs/WORKFLOW.md`. Read `docs/AUTHORING.md` before writing a build script, and
`docs/JOB_SPEC.md` for every job field and preset.

## Steps

1. **Choose the source**
   - Model it procedurally (most controllable): `--type script`
   - The user provides a model file: `--type import`
   - Prompt or image to AI mesh: `--type generate` (TripoSR, MIT; Hunyuan3D-mini is non-commercial)
2. **Scaffold:** `.venv/Scripts/cb new <name> --type <type>` (Windows) or `.venv/bin/cb …`.
3. **Write** the script or job: real-world metres, Z-up, floor at Z=0, bevelled edges,
   2–4 materials. Pick the preset that fits the use (`standard` by default; `web`, `game`,
   `ar`, `hero`, `print`).
4. **Validate:** `cb validate <dir>/job.yaml`
5. **Run:** `cb run <dir>/job.yaml --json`. This blocks for about 4–15 minutes on Colab. For
   long jobs, run it in the background with `--detach --json`, then `cb status <id> --wait --json`.
   Use `--backend local` for quick iterations if a local Blender is configured.
6. **Inspect.** Read `report_md`, then **Read the images** at `previews.beauty`,
   `previews.view_front`, `previews.view_right` and `previews.wireframe`. Check shape,
   proportions, orientation and materials. If it's wrong, fix and rerun. Don't claim success
   from exit code 0 alone.
7. **Report** the output paths (`files.glb[0]` etc.), triangle count, dimensions and any QA
   warnings.

## When things fail

- `PIPELINE_ERROR`: `cb logs <id>`, then fix the script traceback.
- `NOT_SIGNED_IN`, `CAPTCHA`, `USAGE_LIMIT`, `CONFIG`: these need the human. Tell them the
  `hint` (e.g. "run `! cb login`"). Don't loop.
- `NO_GPU` / `RUNTIME_LOST`: retry once or twice a few minutes apart, then report.
