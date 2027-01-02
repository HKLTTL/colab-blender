"""Generates notebooks/runner*.ipynb (one per GPU type), the thin Colab bootstrap, and packs the worker bundle.

The notebook never changes per job: colab-blender types the job's signed manifest URL
into the MANIFEST_URL cell, then runs all cells. Worker code travels with each job
(worker.tar.gz), so the notebook on GitHub doesn't need updating when the worker changes.
"""

from __future__ import annotations

import io
import os
import tarfile

import nbformat

from .jobspec import GPU_TYPES

WORKER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker")
PARAM_MARKER = 'MANIFEST_URL = ""'

INTRO = """# colab-blender runner

This notebook is driven by [colab-blender](https://github.com/philip-tsoi-hklttl/colab-blender).
It runs headless **Blender on this runtime's {gpu} GPU** and uploads the results through short-lived
signed URLs. It never receives any credentials.

*To run it by hand:* run `cb run job.yaml --print-manifest` locally, paste the URL below, then pick
**Runtime → Run all**."""

PARAM_CELL = """#@title Job manifest (filled in automatically)
MANIFEST_URL = "" #@param {type:"string"}"""

RUN_CELL = """#@title Run job
import io, json, shutil, sys, tarfile, urllib.request
assert MANIFEST_URL, "Set MANIFEST_URL (colab-blender fills it in automatically)"
_manifest = json.load(urllib.request.urlopen(MANIFEST_URL))
shutil.rmtree("/content/cb", ignore_errors=True)
with urllib.request.urlopen(_manifest["worker_bundle"]) as _r:
    tarfile.open(fileobj=io.BytesIO(_r.read())).extractall("/content/cb")
sys.path.insert(0, "/content/cb")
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


def write_notebook(path: str, gpu: str = "T4") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        nbformat.write(build_notebook(gpu), f)


def write_notebooks(directory: str) -> list[str]:
    paths = []
    for gpu in GPU_TYPES:
        paths.append(os.path.join(directory, notebook_name(gpu)))
        write_notebook(paths[-1], gpu)
    return paths


def worker_bundle() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(WORKER_DIR, arcname="worker",
                filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    return buf.getvalue()
