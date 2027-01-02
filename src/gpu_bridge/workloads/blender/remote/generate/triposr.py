"""Image -> coloured mesh with TripoSR (VAST-AI-Research/TripoSR, MIT)."""

from __future__ import annotations

import os
import subprocess
import sys

from . import pip

REPO = "https://github.com/VAST-AI-Research/TripoSR.git"
ROOT = "/content/TripoSR"


def _install(log) -> None:
    if not os.path.isdir(ROOT):
        subprocess.run(["git", "clone", "--depth", "1", REPO, ROOT], check=True)
    try:
        import torchmcubes  # noqa: F401
    except ImportError:
        # Compiles a CUDA extension (a few minutes on first use per runtime).
        pip(log, "git+https://github.com/tatsy/torchmcubes.git")
    # Unpinned on purpose: TripoSR's pins (transformers 4.35, Pillow 10.1) clash with Colab's stack.
    pip(log, "omegaconf", "einops", "trimesh", "rembg[gpu]", "huggingface-hub", "xatlas", "onnxruntime-gpu")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)


def image_to_mesh(image_path: str, work_dir: str, log, src: dict) -> str:
    _install(log)
    import numpy as np
    import rembg
    import torch
    from PIL import Image
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground

    log("TripoSR: loading model")
    model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(int(src.get("chunk_size", 8192)))
    model.to("cuda")

    session = rembg.new_session()
    image = remove_background(Image.open(image_path), session)
    image = resize_foreground(image, float(src.get("foreground_ratio", 0.85)))
    arr = np.array(image).astype(np.float32) / 255.0
    arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
    image = Image.fromarray((arr * 255.0).astype(np.uint8))
    image.save(os.path.join(work_dir, "input_preprocessed.png"))

    log("TripoSR: inference")
    with torch.no_grad():
        scene_codes = model([image], device="cuda")
    meshes = model.extract_mesh(scene_codes, True, resolution=int(src.get("mc_resolution", 256)))
    out = os.path.join(work_dir, "triposr.ply")  # PLY keeps vertex colours through Blender's importer
    meshes[0].export(out)
    del model
    log(f"TripoSR: mesh with {len(meshes[0].faces)} faces")
    return out
