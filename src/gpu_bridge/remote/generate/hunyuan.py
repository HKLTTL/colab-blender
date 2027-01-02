"""Image -> untextured mesh with Hunyuan3D-2mini (shape only).

LICENCE: Tencent Hunyuan 3D Non-Commercial Licence. Do not use for commercial work.
"""

from __future__ import annotations

import os

from . import pip


def image_to_mesh(image_path: str, work_dir: str, log, src: dict) -> str:
    try:
        import hy3dgen  # noqa: F401
    except ImportError:
        pip(log, "git+https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git")
    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from PIL import Image

    log("Hunyuan3D-2mini: loading model (non-commercial licence)")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini", subfolder=src.get("hunyuan_subfolder", "hunyuan3d-dit-v2-mini"))
    image = Image.open(image_path).convert("RGBA")
    if image.getextrema()[3][0] == 255:  # no transparency -> remove background
        image = BackgroundRemover()(image)
    mesh = pipe(image=image)[0]
    out = os.path.join(work_dir, "hunyuan.glb")
    mesh.export(out)
    del pipe
    log(f"Hunyuan3D: mesh with {len(mesh.faces)} faces")
    return out
