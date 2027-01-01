# colab-blender workflow (the agent contract)

This is the single source of truth for **any** coding agent (Claude Code, Codex, Antigravity,
Cursor, …) or human using colab-blender. Agent-specific files (`CLAUDE.md`, `AGENTS.md`,
`GEMINI.md`, `.claude/skills/colab-blender/SKILL.md`) only point here.

## What it does

`job.yaml` → free Google Colab **T4 GPU** → headless **Blender** → `out/<job_id>/`:

```
out/<job_id>/
  model/       <name>.glb (+ _LOD1.._LODn.glb), <name>.fbx (all LODs), <name>.usdz, obj/, <name>.stl, <name>.blend
  textures/    <name>_basecolor.png, _roughness, _metallic, _normal (OpenGL/glTF convention), _ao, _orm (packed R=AO G=Rough B=Metal)
  previews/    beauty.png, views/{front,right,back,top}.png, wireframe.png, turntable.mp4
  report.json  machine-readable QA (stats, checks, files)
  report.md    human-readable QA
  job.json     fully resolved job (presets applied)
  logs/        worker.log (Blender output), status.json, colab.png (screenshot on Colab failures)
```

Three source types, all through the same pipeline:

| `source.type` | input | typical use |
|---|---|---|
| `script` | a bpy build script ([AUTHORING.md](AUTHORING.md)) | agent-authored procedural models |
| `import` | obj / fbx / glb / gltf / usd(z) / ply / stl / abc / blend (+ textures) | clean up, optimise and convert existing assets |
| `generate` | `prompt` (text→image→3D) or `image` (image→3D) | AI generation: TripoSR (MIT) or Hunyuan3D-2mini (non-commercial) |

Pipeline per job: build or import → convert to meshes → join → clean up (merge doubles, loose
and degenerate geometry, normals) → scale and origin → **retopology** (decimate or voxel-remesh
to `target_tris` when over budget) → triangulate → UV unwrap → **GPU bake** of PBR maps (high→low
when retopologised) → one clean Principled material → LODs → export → Cycles previews → QA,
including a GLB re-import round-trip.

## The loop for agents

```bash
cb new my_asset --type script        # scaffolds my_asset/job.yaml + my_asset/my_asset.py
# ... write the build script (read docs/AUTHORING.md first) ...
cb validate my_asset/job.yaml        # cheap: schema + presets + input files
cb run my_asset/job.yaml --json      # blocks until done (Colab: ~4–15 min); prints the result JSON
#   or: cb run ... --detach --json   -> {"job_id": ...};  then  cb status <job_id> --wait --json
```

Then **look at the results before you claim success**:
1. `passed` must be `true`. Read `report_md` for the warnings.
2. Open `previews.beauty` and `previews.view_front/right/top`, and check the shape, proportions,
   orientation (Z-up, standing on the floor) and materials.
3. If something is wrong, edit the script or job and run again. To iterate quickly on geometry,
   use `--backend local`, or set `previews: {views: false, turntable_frames: 0}`.

Use `runtime.backend: local` (needs a local Blender) for quick iterations. Use Colab for
GPU-heavy final runs: 4K bakes, AI generation, turntables.

## CLI reference

| command | purpose |
|---|---|
| `cb init` | create `.env` from the template |
| `cb login` | one-time: sign the dedicated Chrome profile in to Google (and GitHub if the notebook repo is private) |
| `cb doctor [--colab] [--json]` | verify config, GCS read/write/sign, Chrome, Colab sign-in |
| `cb new NAME --type script\|import\|generate` | scaffold a job |
| `cb validate JOB` | validate and print the resolved job |
| `cb run JOB [--backend colab\|local] [--detach] [--json] [-v]` | run a job |
| `cb run JOB --print-manifest` | upload only; paste the URL into the notebook by hand (debugging) |
| `cb status ID [--wait] [--json]` | state; syncs outputs from GCS when finished |
| `cb logs ID` | worker log (Blender stdout, script tracebacks) |
| `cb fetch ID` | (re)download outputs of a finished Colab job |
| `cb list` / `cb cancel ID` / `cb clean [ID]` | housekeeping (`clean` deletes the job's GCS files) |
| `cb presets` | show the quality presets |
| `cb notebook` | regenerate `notebooks/runner.ipynb` |

MCP: `colab-blender-mcp` (stdio) exposes `validate_job`, `submit_job`, `get_job_status`,
`wait_for_job`, `get_job_logs`, `list_jobs`, `cancel_job`, `new_job`, `doctor`, `presets`.

## Result JSON (`cb run --json`, `cb status --json`, MCP)

```json
{
  "job_id": "wooden-chair-20261231-203156-29ed",
  "state": "succeeded",            // submitting|launching|starting|running|succeeded|failed|cancelled
  "backend": "colab",
  "out_dir": "/abs/out/wooden-chair-…",
  "passed": true,                  // QA verdict (a job can succeed and still fail QA)
  "summary": {"triangles": 1744, "dimensions_m": [0.44, 0.42, 0.87], "failed_checks": [], "warnings": []},
  "files": {"glb": ["…/model/x.glb", "…/model/x_LOD1.glb"], "fbx": [...], "textures": [...]},
  "previews": {"beauty": "…/previews/beauty.png", "view_front": "…", "wireframe": "…", "turntable": "…"},
  "checks": [{"id": "over_budget", "status": "pass", "detail": "1744 tris (budget 55000)"}, ...],
  "report": "…/report.json", "report_md": "…/report.md", "log": "…/logs/worker.log",
  "error": null                    // or {"code": "...", "message": "...", "hint": "..."}
}
```

## Exit codes

| code | meaning |
|---|---|
| 0 | job succeeded (check `passed` for QA) |
| 1 | job failed: pipeline error (e.g. exception in the build script) or a fatal QA check |
| 2 | invalid job/config input |
| 3 | infrastructure: no GPU, Colab usage limit, not signed in, GCS, browser… |
| 4 | timeout |
| 130 | cancelled |

## Error codes

| code | what to do |
|---|---|
| `INVALID_JOB` | fix job.yaml or the paths in it |
| `CONFIG` / `STORAGE` | run `cb doctor` and fix `.env` / bucket permissions |
| `NOT_SIGNED_IN` | ask the human to run `cb login` (needs a person) |
| `BROWSER` | close the Chrome window left open by `cb login`; check `CHROME_DEBUG_PORT` |
| `NO_GPU` | free-tier T4 unavailable right now: retry later, or `runtime.gpu: none` (CPU, slow) |
| `USAGE_LIMIT` | free Colab quota used up: wait (usually resets within a day). Don't switch accounts to get around it: Colab prohibits that |
| `CAPTCHA` | a human must complete the check in the Chrome window |
| `STARTUP_TIMEOUT` / `COLAB_UI` | look at `logs/colab.png`; Colab may have shown an unexpected dialog |
| `RUNTIME_LOST` | runtime reclaimed or disconnected: rerun |
| `PIPELINE_ERROR` | read `cb logs ID`; usually a bug in the build script |
| `BLENDER_DOWNLOAD` | check `BLENDER_VERSION` / `runtime.blender_version` |
| `TIMEOUT` | raise `runtime.timeout_minutes` or lighten previews/bakes |

## How the Colab part works (and its limits)

Free Colab has no API, so colab-blender drives **your own Chrome** (a dedicated profile you sign
in to once with `cb login`) through Playwright:

1. Inputs and the worker code are uploaded to your GCS bucket. A `manifest.json` lists **signed
   URLs only**: GET for inputs, PUT for status/log/outputs. Colab never sees credentials.
2. Chrome opens `COLAB_NOTEBOOK_URL` (`notebooks/runner.ipynb`, whose metadata requests a T4),
   writes the manifest URL into the `MANIFEST_URL` cell, and clicks **Runtime → Run all**. It
   answers the "not authored by Google" prompt and detects GPU/quota/captcha dialogs.
3. The notebook checks `nvidia-smi`, installs Blender (latest patch of `BLENDER_VERSION`),
   runs the pipeline with Cycles on OptiX/CUDA, sends heartbeats every 15 s, uploads
   `outputs.tar.gz`, then **releases the runtime** (`runtime.unassign()`) so your free quota
   isn't spent on an idle VM.
4. The CLI polls `status.json`, downloads and unpacks the bundle into `out/<job_id>/`.

Limits to know:
- Free-tier T4s are **not guaranteed**. Availability and daily quota vary, so expect occasional `NO_GPU` / `USAGE_LIMIT`.
- Sessions top out at a few hours and can be reclaimed. Keep jobs under ~1 hour.
- Colab's free tier is meant for interactive use. This tool runs one job per session and
  releases the runtime straight away, but heavy unattended use may still be restricted by
  Google. Use your judgement.
- Run one Colab job at a time, on one Google account.

### Colab terms

Checked 2027-01-01 against the [Colab FAQ](https://research.google.com/colaboratory/faq.html) and
[Colab terms](https://research.google.com/colaboratory/tos_v5.html). This is not legal advice.

- Neither page mentions browser automation or batch rendering, so neither clearly allows this tool.
- The free tier disallows "bypassing the notebook UI to interact primarily via a web UI" and remote
  control such as SSH shells and remote desktops. Google may read these as covering this tool, and
  can terminate such runtimes without warning.
- All tiers disallow "using multiple accounts to work around access or resource usage restrictions".
- The FAQ says a paid plan with a positive compute unit balance removes the free-tier restrictions.
