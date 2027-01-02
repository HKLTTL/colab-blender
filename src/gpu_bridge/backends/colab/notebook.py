"""Generates notebooks/runner*.ipynb, the thin Colab bootstrap, one per GPU type.

The notebook never changes per job: the bridge types the job's signed manifest URL into the MANIFEST_URL cell,
then runs all cells. The runner and the workload's code travel with each job (worker.tar.gz), so the published
notebooks don't need updating when that code changes.
"""

from __future__ import annotations

from pathlib import Path

import nbformat

from ...remote.run_job import GPU_NAMES

GPU_TYPES = tuple(GPU_NAMES)  # all but T4 need a paid Colab plan
PARAM_MARKER = 'MANIFEST_URL = ""'

INTRO = """# GPU Bridge runner

This notebook is driven by [GPU Bridge](https://github.com/philip-tsoi-hklttl/colab-blender).
It runs one job on this runtime's {gpu} GPU and uploads the results through short-lived signed URLs.
It never receives any credentials."""

PARAM_CELL = """#@title Job manifest (filled in automatically)
MANIFEST_URL = "" #@param {type:"string"}"""

RUN_CELL = """#@title Run job
import io, json, shutil, sys, tarfile, urllib.request
assert MANIFEST_URL, "Set MANIFEST_URL (GPU Bridge fills it in automatically)"
_manifest = json.load(urllib.request.urlopen(MANIFEST_URL))
shutil.rmtree("/content/gpu_bridge", ignore_errors=True)
with urllib.request.urlopen(_manifest["worker_bundle"]) as _r:
    tarfile.open(fileobj=io.BytesIO(_r.read())).extractall("/content/gpu_bridge")
sys.path.insert(0, "/content/gpu_bridge")
for _k in [k for k in sys.modules if k == "worker" or k.startswith("worker.")]:
    del sys.modules[_k]
from worker import run_job
run_job.main_colab(MANIFEST_URL)"""


def notebook_name(gpu: str = "T4") -> str:
    return "runner.ipynb" if gpu == "T4" else f"runner-{gpu.lower()}.ipynb"


def build_notebook(gpu: str = "T4") -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_markdown_cell(INTRO.replace("{gpu}", gpu), id="intro"),
        nbformat.v4.new_code_cell(PARAM_CELL, id="manifest"),
        nbformat.v4.new_code_cell(RUN_CELL, id="run"),
    ]
    # Colab reads these to pre-select the runtime's GPU when the notebook opens.
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"gpuType": gpu, "provenance": [], "name": notebook_name(gpu)},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    return nb


def param_cell_text(manifest_url: str) -> str:
    return PARAM_CELL.replace(PARAM_MARKER, f'MANIFEST_URL = "{manifest_url}"')


def write_notebook(path: Path, gpu: str = "T4") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(build_notebook(gpu), f)


def write_notebooks(directory: Path) -> list[Path]:
    paths = [directory / notebook_name(gpu) for gpu in GPU_TYPES]
    for path, gpu in zip(paths, GPU_TYPES, strict=True):
        write_notebook(path, gpu)
    return paths
