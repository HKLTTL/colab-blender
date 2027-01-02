---
name: gpu-bridge
description: Run GPU jobs on a local GPU or Google Colab. Creates production-ready 3D models (GLB/FBX/USDZ/OBJ/STL/.blend with baked PBR textures, LODs, previews, QA report) with headless Blender, and speaks English or Cantonese text with GPT-SoVITS. Use when asked to model, generate, convert, optimise or export a 3D asset, write a Blender/bpy build script, turn a prompt or image into a 3D model, or synthesise speech.
---

# gpu-bridge

Contract: `docs/WORKFLOW.md`. Run the CLI as `.venv/Scripts/gpu-bridge` (Windows) or `.venv/bin/gpu-bridge`.

## 3D assets

Read `docs/BLENDER_SCRIPTS.md` before writing a build script; `docs/BLENDER.md` has every field and preset.

1. **Choose the source:** model it procedurally (`blender/script`, most controllable), clean up a file the user
   provides (`blender/import`), or prompt or image to AI mesh (`blender/generate`, Colab only; TripoSR is MIT,
   Hunyuan3D-mini non-commercial).
2. **Scaffold:** `gpu-bridge new <name> blender/script`
3. **Write** the script or job: real-world metres, Z-up, floor at Z=0, bevelled edges, 2–4 materials. Pick the preset
   that fits the use (`standard` by default; `web`, `game`, `ar`, `hero`, `print`).
4. **Validate:** `gpu-bridge validate <name>/job.yaml`
5. **Run:** `gpu-bridge run <name>/job.yaml --json`. Colab is expected to take several minutes: run it in the
   background, or use `--detach`, then `gpu-bridge job <id> --wait --json` and `gpu-bridge save <id> --json`. Use
   `--backend local` for quick iterations if a local Blender is configured.
6. **Inspect.** Read `report.md` in `outDir`, then **Read the images** `previews/beauty.png`, `previews/views/front.png`,
   `previews/views/right.png` and `previews/wireframe.png`. Check shape, proportions, orientation and materials. If it's
   wrong, fix and rerun. Don't claim success from exit code 0 alone.
7. **Report** the output paths, triangle count, dimensions and any QA warnings.

## Speech

1. `gpu-bridge doctor gpt-sovits` lists the voice profiles. Never create one without confirmed rights
   (`docs/GPT_SOVITS.md`).
2. `gpu-bridge new <name> gpt-sovits/synthesize`, set `voiceProfileId`, `text` and `language`, then `gpu-bridge run`.

## When things fail

- `PIPELINE_ERROR`: `gpu-bridge log <id>`, then fix the script's traceback.
- `NOT_SIGNED_IN`, `CAPTCHA`, `USAGE_LIMIT`, `CONFIG`, `BACKEND_NOT_READY`: usually need the human. Tell them the message
  and `hint` (e.g. "run `! gpu-bridge colab login`"). Don't loop.
- `NO_GPU` / `RUNTIME_LOST`: retry once or twice a few minutes apart, then report.
