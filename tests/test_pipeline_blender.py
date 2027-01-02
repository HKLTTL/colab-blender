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


def test_convert_through_gpu_bridge(blender, tmp_path, monkeypatch):
    """A real Blender run through the bridge's job queue (a cube as binary STL in, GLB + preview out)."""
    import struct
    import time

    from gpu_bridge.bridge import Bridge
    from gpu_bridge.clients import OPERATOR
    from gpu_bridge.settings import Settings
    from gpu_bridge.worker import Worker

    (tmp_path / ".env").write_text(f"LOCAL_BLENDER_PATH={pathlib.Path(blender).as_posix()}\n")
    monkeypatch.setenv("COLAB_BLENDER_ENV", str(tmp_path / ".env"))
    v = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    stl = bytes(80) + struct.pack("<I", len(tris)) + b"".join(
        struct.pack("<12fH", 0, 0, 0, *v[a], *v[b], *v[c], 0) for a, b, c in tris)
    (tmp_path / "cube").write_bytes(stl)

    bridge = Bridge(Settings.load())
    source = bridge.artifacts.add_upload(tmp_path / "cube", "operator")
    worker = Worker(bridge)
    assert worker.start()
    try:
        job, _ = bridge.submit(OPERATOR, {
            "workload": "blender", "operation": "convert", "idempotencyKey": "k",
            "input": {"artifactId": source["id"], "textureSize": 512, "preview": False}})
        while (job := bridge.store.job(job["id"]))["state"] in ("queued", "running"):
            time.sleep(0.5)
    finally:
        worker.stop()
    assert job["state"] == "succeeded", job["error"]
    assert job["metrics"]["triangles"] == 12
    names = {o["filename"]: o["artifactId"] for o in job["outputs"]}
    assert set(names) == {"asset.glb", "report.json"}
    assert bridge.artifact_file(OPERATOR, names["asset.glb"])[1].read_bytes()[:4] == b"glTF"
