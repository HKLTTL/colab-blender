# colab-blender

**Headless Blender on a free Google Colab T4 GPU → production-ready 3D assets. Built for coding agents.**

```bash
cb run examples/wooden_chair/job.yaml --json
```

One command uploads the job, drives your signed-in Chrome to open the runner notebook on a
**free-tier T4**, runs Blender with Cycles on OptiX/CUDA, and returns:

- `model/`: **GLB** (+ LOD chain), **FBX** (with `_LODn` groups), **USDZ**, OBJ/STL/PLY, editable **.blend**
- `textures/`: GPU-baked PBR set: base colour, roughness, metallic, normal, AO, packed ORM
- `previews/`: Cycles beauty render, orthographic views, wireframe, turntable MP4
- `report.json` / `report.md`: triangle budgets, manifold/UV/scale checks, GLB re-import round-trip

Three ways to make the geometry, one pipeline:

| source | example |
|---|---|
| **script**: agent-written bpy | [`examples/wooden_chair`](examples/wooden_chair) |
| **import**: clean up and convert existing models | [`examples/import_model`](examples/import_model) |
| **generate**: text/image → 3D (TripoSR / Hunyuan3D-2mini) | [`examples/generate_lantern`](examples/generate_lantern) |

## GPU Bridge: speech and other GPU jobs

This repository is growing into a general GPU job service. `gpu-bridge` adds an authenticated REST API and MCP tools
on the same backends, with **GPT-SoVITS** English and Cantonese speech as the first non-Blender workload. See
**[docs/GPU_BRIDGE.md](docs/GPU_BRIDGE.md)**.

## Status: experimental

- **Local Blender backend:** works (tested on Windows with Blender 4.5).
- **Colab T4 backend:** built, but **not yet run end to end on real Colab**.
- **AI generation** (TripoSR / Hunyuan3D): built, untested.
- **GPU Bridge**: speech works on CPU through the REST API; **not yet run on a real GPU**.

Colab's free tier restricts some uses. Read [Colab terms](docs/WORKFLOW.md#colab-terms) before using that backend.

## Quick start

```bash
pip install -e ".[mcp]"
cb init            # .env + secrets/ (fill in bucket + service-account key: docs/SETUP.md)
cb login           # one time: sign the dedicated Chrome profile in to Google
cb doctor --colab
cb run examples/wooden_chair/job.yaml
```

No Colab yet? `cb run examples/wooden_chair/job.yaml --backend local` runs the same pipeline on a
local Blender.

## For agents

- Contract (commands, result JSON, exit and error codes): **[docs/WORKFLOW.md](docs/WORKFLOW.md)**
- Writing build scripts: [docs/AUTHORING.md](docs/AUTHORING.md) · job fields and presets: [docs/JOB_SPEC.md](docs/JOB_SPEC.md)
- MCP server `colab-blender-mcp` plus config for Claude Code, Codex, Antigravity and Cursor: [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md)
- Entry files: [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), [`GEMINI.md`](GEMINI.md), [`.claude/skills/colab-blender`](.claude/skills/colab-blender/SKILL.md)

## How it works

```
cb run job.yaml
  ├─ validate + apply preset ───────────────► job.json
  ├─ upload inputs + worker code ───────────► gs://bucket/colab-blender/jobs/<id>/   (signed URLs only)
  ├─ Chrome (your profile) → Colab runner.ipynb (T4) → fill MANIFEST_URL → Runtime ▸ Run all
  │      notebook: nvidia-smi → install Blender → [AI generate] → bpy pipeline → upload → release VM
  ├─ poll status.json heartbeats (15 s) ─── detect GPU/quota/captcha dialogs
  └─ download outputs.tar.gz → out/<id>/
```

Free Colab has no API, so the browser step uses Playwright attached to a dedicated Chrome
profile that you sign in to once. Colab never receives credentials, only short-lived signed
URLs. See [docs/WORKFLOW.md](docs/WORKFLOW.md#how-the-colab-part-works-and-its-limits) for the
limits: free T4s aren't guaranteed, and quotas apply.

## Licences

colab-blender: [MIT](LICENSE), © Life Time Technology Limited. Blender: GPL (downloaded at runtime). TripoSR: MIT. Hunyuan3D-2: Tencent
Hunyuan **non-commercial** licence. Only use `generator: hunyuan3d-mini` where that licence
allows. SDXL-Turbo: Stability AI community licence. GPT-SoVITS and its
pretrained models: MIT.
