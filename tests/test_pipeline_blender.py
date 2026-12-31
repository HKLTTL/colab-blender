"""End-to-end pipeline test with a local Blender (skipped when none is found)."""

import json
import pathlib
import shutil

import pytest

from colab_blender.backends.local import find_blender
from colab_blender.config import Config
from colab_blender.jobs import CBError

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(scope="module")
def blender():
    try:
        return find_blender(Config.load())
    except CBError:
        pytest.skip("no local Blender")


def test_chair_local(blender, tmp_path):
    from colab_blender.cli import main

    shutil.copy(ROOT / "examples" / "wooden_chair" / "chair.py", tmp_path / "chair.py")
    (tmp_path / "job.yaml").write_text("""
name: chair_test
preset: game
source: {type: script, script: ./chair.py}
pipeline: {texture_size: 512}
exports: [glb, fbx, usdz, obj]
previews: {resolution: 256, samples: 4, views: false, wireframe: false, turntable_frames: 0}
runtime: {backend: local}
""")
    code = main(["run", str(tmp_path / "job.yaml"), "--out", str(tmp_path / "out")])
    assert code == 0
    out = next((tmp_path / "out").iterdir())
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["passed"]
    assert report["lod0"]["triangles"] > 1000
    assert len(report["lods"]) == 4
    assert report["bake"]["maps"]["basecolor"] == "texture"
    for f in ("model/chair_test.glb", "model/chair_test_LOD3.glb", "model/chair_test.fbx",
              "model/chair_test.usdz", "textures/chair_test_normal.png", "previews/beauty.png"):
        assert (out / f).is_file(), f
