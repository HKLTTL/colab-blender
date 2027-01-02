"""Real Blender runs through the job queue on the local backend (skipped when no Blender is found)."""

import json
import pathlib
import shutil
import struct

import pytest
from conftest import wait

from gpu_bridge import cli, local_client
from gpu_bridge.bridge import Bridge
from gpu_bridge.clients import Client
from gpu_bridge.settings import Settings
from gpu_bridge.worker import Worker
from gpu_bridge.workloads.blender import find_blender

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture
def real(env, monkeypatch):
    blender = find_blender(Settings({}, ROOT))
    if not blender:
        pytest.skip("no local Blender")
    env.write_text(env.read_text() + f"GPU_BRIDGE_BLENDER_PATH={pathlib.Path(blender).as_posix()}\n")
    bridge = Bridge(Settings.load())
    worker = Worker(bridge)
    assert worker.start()
    monkeypatch.setattr(local_client, "Bridge", lambda settings: bridge)
    yield bridge
    worker.stop()


def test_build_script(real, tmp_path, capsys):
    shutil.copy(ROOT / "examples" / "wooden_chair" / "chair.py", tmp_path / "chair.py")
    (tmp_path / "job.yaml").write_text("""
workload: blender
operation: build
input:
  name: chair_test
  preset: game
  source: {type: script, script: ./chair.py}
  pipeline: {texture_size: 512}
  exports: [glb, fbx, usdz, obj]
  previews: {resolution: 256, samples: 4, views: false, wireframe: false, turntable_frames: 0}
""")
    code = cli.main(["run", str(tmp_path / "job.yaml"), "--out", str(tmp_path / "out"), "--json"])
    job = json.loads(capsys.readouterr().out)
    assert code == 0, job
    assert job["metrics"]["qualityChecksPassed"] is True
    out = tmp_path / "out"
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["lod0"]["triangles"] > 1000
    assert len(report["lods"]) == 4
    assert report["bake"]["maps"]["basecolor"] == "texture"
    for f in ("model/chair_test.glb", "model/chair_test_LOD3.glb", "model/chair_test.fbx", "model/chair_test.usdz",
              "textures/chair_test_normal.png", "previews/beauty.png", "job.json"):
        assert (out / f).is_file(), f


def test_script_error_is_reported_with_its_traceback(real, tmp_path, capsys):
    (tmp_path / "bad.py").write_text("raise RuntimeError('no legs')")
    (tmp_path / "job.yaml").write_text(
        "workload: blender\noperation: build\ninput: {name: bad, source: {type: script, script: bad.py}}")
    assert cli.main(["run", str(tmp_path / "job.yaml"), "--json"]) == 1
    job = json.loads(capsys.readouterr().out)
    assert job["error"]["code"] == "PIPELINE_ERROR" and "no legs" in job["error"]["message"]
    cli.main(["log", job["id"]])
    assert "Traceback" in capsys.readouterr().out


def test_convert_for_an_api_client(real, tmp_path):
    """A cube as binary STL in, GLB out."""
    v = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    (tmp_path / "cube").write_bytes(bytes(80) + struct.pack("<I", len(tris)) + b"".join(
        struct.pack("<12fH", 0, 0, 0, *v[a], *v[b], *v[c], 0) for a, b, c in tris))
    client = Client("app", workloads=("blender",))
    source = real.artifacts.add_upload(tmp_path / "cube", client.id)
    job, _ = real.submit(client, {
        "workload": "blender", "operation": "convert", "idempotencyKey": "k",
        "input": {"artifactId": source["id"], "textureSize": 512, "preview": False}})
    for _ in range(6):
        try:
            job = wait(real, job["id"])
            break
        except AssertionError:
            pass
    assert job["state"] == "succeeded", job["error"]
    assert job["metrics"]["triangles"] == 12
    names = {o["filename"]: o["artifactId"] for o in job["outputs"]}
    assert set(names) == {"asset.glb", "report.json"}
    assert real.artifact_file(client, names["asset.glb"])[1].read_bytes()[:4] == b"glTF"
