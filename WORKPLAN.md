# Workplan: Colab + T4 + Blender as an agent workflow

**Goal:** one command or one agent tool call that starts a **free-tier Google Colab** notebook,
gets a **T4 GPU**, runs headless **Blender**, and returns validated, production-ready 3D assets.
It's packaged so any coding agent (Claude Code, Codex, Antigravity, Cursor) uses it the same way.

## Decisions (2026-12-31)

| # | Question | Decision |
|---|---|---|
| 1 | Backend | **Free consumer Colab**. It has no API, so Playwright drives the user's own Chrome profile (signed in once with `cb login`). Colab Enterprise was dropped. |
| 2 | Config | `.env` (template `.env.example`): GCS bucket, service-account key path, notebook URL, Chrome settings, Blender version. |
| 3 | Geometry sources | **All three**: `script` (agent-written bpy), `import` (obj/fbx/glb/usd/ply/stl/abc/blend), `generate` (text→SDXL-Turbo→TripoSR, or Hunyuan3D-2mini). |
| 4 | Formats/budgets | **GLB is the master format.** Presets: `standard` (GLB+FBX+USDZ+.blend, 50k tris, 2K PBR, LOD0–2, default), `web`, `game`, `ar`, `hero`, `print`. See docs/JOB_SPEC.md. |
| 5 | Repo | git repo with GitHub remote `philip-tsoi-hklttl/colab-blender` (private). |

## Architecture (as built)

```
cb run job.yaml ──► validate + preset ──► upload inputs + worker.tar.gz to GCS, write manifest (signed URLs)
   │
   ├─► Chrome (dedicated profile, CDP) opens notebooks/runner.ipynb (metadata: GPU/T4)
   │     sets MANIFEST_URL via Colab's notebook model → Runtime ▸ Run all → answers dialogs
   │
   │   Colab runtime: nvidia-smi → install Blender (latest 4.5.x) → [AI generate] →
   │   blender -b pipeline/main.py → heartbeats every 15 s → upload outputs.tar.gz → runtime.unassign()
   │
   └─► poll status.json → download + extract → out/<job_id>/  (+ JSON result, exit code)
```

In-Blender pipeline: script/import/generated → meshes → join → cleanup → scale/origin →
retopology (decimate/remesh when over budget) → triangulate → smart UV → **GPU bake** (emission
trick for basecolor/roughness/metallic, native normal/AO, high→low when retopologised, uniform
maps collapse to constants) → single Principled material → LODs → GLB/FBX/USD(Z)/OBJ/STL/PLY/.blend →
Cycles previews (beauty, ortho views, wireframe, turntable) → QA, including a GLB re-import round-trip.

Agent layer: `cb` CLI (`--json`, documented exit/error codes) · MCP server `colab-blender-mcp` ·
`AGENTS.md` / `CLAUDE.md` / `GEMINI.md` / Claude skill. All point to `docs/WORKFLOW.md`.

## Status

| Phase | State | Notes |
|---|---|---|
| 0 Decisions + spike | ✅ | Colab DOM probed: `command` ids (`runall`, …) and `notebookModel.getCells()[i].setText()` verified on live Colab |
| 1 Repo scaffold | ✅ | pyproject, `.env.example`, `cb init/doctor`, ruff + pytest |
| 2 Blender worker | ✅ verified locally (Blender 4.5.18, CPU) | script, import and retopo + high→low bake paths all produce passing reports |
| 3 Runner notebook | ✅ generated | the end-to-end run on Colab still needs the user's GCS + Google sign-in |
| 4 Colab backend | ✅ built, ⏳ **not yet run against real Colab** | needs `.env` (bucket + key) and `cb login` |
| 5 Agent layer | ✅ | CLI, MCP (smoke-tested over stdio), skill, AGENTS/CLAUDE/GEMINI, config snippets |
| 6 Hardening | partial | retries on uploads, heartbeat/staleness, cancel, timeout, screenshots on failure. Still to do: validate real Colab dialog texts, OptiX on Colab drivers |
| 7 AI generation | ✅ built, ⏳ untested | TripoSR / Hunyuan3D need a CUDA GPU; first Colab run will validate deps |

## Next steps (need the user)

1. Create the GCS bucket and service-account key (docs/SETUP.md §2) and fill in `.env`.
2. `cb login` → sign in to Google (and authorise GitHub in Colab, since the repo is private).
3. `cb doctor --colab`, then `cb run examples/wooden_chair/job.yaml -v`. Watch the first run;
   adjust dialog handling in `browser.py` if Colab shows something unexpected.
4. `cb run examples/generate_lantern/job.yaml` to validate the AI generation deps on a T4.

## Risks

- **Free T4 availability and quota aren't guaranteed.** These surface as `NO_GPU` / `USAGE_LIMIT` with hints.
- **Colab UI changes.** The automation prefers stable hooks (command ids, notebook model) and
  falls back to text and keyboard. Each failure saves `logs/colab.png`.
- **ToS.** Free Colab is meant for interactive use. The tool runs one job per session and
  releases the VM, but heavy unattended use may be throttled.
- **Generator dependencies drift** (TripoSR pins, torchmcubes build). Installs are unpinned and run at job time.
