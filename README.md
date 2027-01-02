# GPU Bridge

**Runs GPU jobs on whatever GPU you have, behind one job queue. Built for coding agents and applications.**

```text
command line   MCP server   REST API
        \          |          /
         one job queue (SQLite + files)
                   |
   workload:  Blender | GPT-SoVITS        what runs
                   |
   backend:   local   | Google Colab      where it runs
```

| workload | what you get |
|---|---|
| **Blender** ([docs](docs/BLENDER.md)) | production-ready 3D assets (GLB, FBX, USDZ, .blend, baked PBR textures, LODs, previews, QA report) from a Python build script, an existing model, or a text or image prompt |
| **GPT-SoVITS** ([docs](docs/GPT_SOVITS.md)) | English and Cantonese speech in a voice you have the rights to |

## Status: experimental

| | local backend | Colab backend |
|---|---|---|
| Blender: scripts and model conversion | works (Windows, Blender 4.5, CPU) | built, **never run on real Colab** |
| Blender: AI generation | not offered | built, never run |
| GPT-SoVITS | works on CPU; never run on a GPU | built, never run |

Colab's terms restrict some uses. Read [Colab terms](docs/COLAB.md#terms) before using that backend.

## Quick start

Needs Python 3.10+.

```bash
pip install -e ".[mcp,server]"
gpu-bridge init                   # creates .env; every setting is optional
gpu-bridge doctor                 # what works here, and what is missing
gpu-bridge run examples/wooden_chair/job-local.yaml      # needs Blender 4.5; no GPU required
```

- Colab GPUs: [docs/COLAB.md](docs/COLAB.md), then run `examples/wooden_chair/job.yaml`.
- Speech: `gpu-bridge setup gpt-sovits`, then [docs/GPT_SOVITS.md](docs/GPT_SOVITS.md).
- REST API: `gpu-bridge client add my-app`, then `gpu-bridge serve`.

## Documentation

| | |
|---|---|
| [WORKFLOW.md](docs/WORKFLOW.md) | job files, commands, MCP tools, results, exit codes: the contract for agents |
| [GPU_BRIDGE.md](docs/GPU_BRIDGE.md) | REST API, errors, security, architecture, adding workloads and backends, roadmap |
| [BLENDER.md](docs/BLENDER.md), [BLENDER_SCRIPTS.md](docs/BLENDER_SCRIPTS.md) | 3D job fields and presets; writing build scripts |
| [GPT_SOVITS.md](docs/GPT_SOVITS.md) | speech input, voice profiles, test results |
| [COLAB.md](docs/COLAB.md) | one-time setup, accounts, how it works, limits and terms |
| [AGENT_SETUP.md](docs/AGENT_SETUP.md), [CLIENT_GUIDE.md](docs/CLIENT_GUIDE.md) | connecting coding agents; integrating an application |

## Licences

GPU Bridge: [MIT](LICENSE), © Life Time Technology Limited. Blender: GPL (downloaded at runtime). TripoSR: MIT.
Hunyuan3D-2: Tencent Hunyuan **non-commercial** licence; only use `generator: hunyuan3d-mini` where that licence allows.
SDXL-Turbo: Stability AI community licence. GPT-SoVITS and its pretrained models: MIT.
