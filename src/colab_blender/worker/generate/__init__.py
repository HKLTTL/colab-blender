"""AI mesh generation on the GPU host (text -> image -> mesh, or image -> mesh).

Generators (pick with source.generator):
  triposr        MIT licence, ~6 GB VRAM, coloured mesh (vertex colours). Default.
  hunyuan3d-mini Tencent Hunyuan Non-Commercial licence, ~6 GB VRAM for shape, sharper
                 geometry but untextured (gets a neutral material, or source.material).

Text prompts are first turned into a reference image with SDXL-Turbo (diffusers).
The pipeline then cleans, retopologises, bakes and exports the result like any import.
"""

from __future__ import annotations

import os
import subprocess
import sys


def pip(log, *pkgs: str) -> None:
    log(f"pip install {' '.join(pkgs)}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def generate_mesh(src: dict, in_dir: str, work_dir: str, log) -> str:
    os.makedirs(work_dir, exist_ok=True)
    image_path = os.path.join(in_dir, src["image"]) if src.get("image") else None
    if image_path is None:
        if not src.get("prompt"):
            raise ValueError("generate source needs `prompt` or `image`")
        from .text2image import text_to_image

        image_path = text_to_image(src["prompt"], os.path.join(work_dir, "reference.png"), log,
                                   model=src.get("text2image_model", "stabilityai/sdxl-turbo"),
                                   seed=src.get("seed"))
        free_gpu()

    gen = src.get("generator", "triposr")
    if gen == "triposr":
        from .triposr import image_to_mesh
    elif gen == "hunyuan3d-mini":
        from .hunyuan import image_to_mesh
    else:
        raise ValueError(f"unknown generator {gen}")
    out = image_to_mesh(image_path, work_dir, log, src)
    free_gpu()
    # The pipeline resolves source paths relative to in_dir.
    dest = os.path.join(in_dir, "generated" + os.path.splitext(out)[1])
    os.replace(out, dest)
    return dest
