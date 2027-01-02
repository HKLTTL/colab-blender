"""Real GPT-SoVITS synthesis through the REST API. Skipped unless you provide an installation and a voice:

    GPU_BRIDGE_TEST_SOVITS_HOME   directory made by `gpu-bridge setup gpt-sovits`
    GPU_BRIDGE_TEST_VOICES        voices directory with a profile that supports en and yue
    GPU_BRIDGE_TEST_VOICE         its id
    GPU_BRIDGE_TEST_DEVICE        cuda (default) or cpu; on cpu this is no evidence about GPUs
    GPU_BRIDGE_TEST_OUT           optional: keep the MP3 files and metrics here
"""

import json
import os
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from gpu_bridge import audio
from gpu_bridge.api import create_app
from gpu_bridge.bridge import Bridge
from gpu_bridge.clients import Client, ClientRegistry
from gpu_bridge.settings import Settings
from gpu_bridge.worker import Worker

HOME, VOICES, VOICE = (os.environ.get(f"GPU_BRIDGE_TEST_{k}") for k in ("SOVITS_HOME", "VOICES", "VOICE"))
pytestmark = pytest.mark.skipif(not (HOME and VOICES and VOICE), reason="no GPT-SoVITS installation configured")

LINES = {
    "en": ("en", "Welcome back, traveller. The harbour is quiet tonight."),
    "yue": ("yue", "今日試吓新嘅語音系統。"),
    "mixed": ("yue", "我哋今晚開 meeting 傾下個 project 先啦。"),
}


def test_real_lines(tmp_path, monkeypatch):
    device = os.environ.get("GPU_BRIDGE_TEST_DEVICE", "cuda")
    (tmp_path / ".env").write_text(f"GPT_SOVITS_HOME={Path(HOME).as_posix()}\nGPT_SOVITS_DEVICE={device}\n"
                                   f"GPU_BRIDGE_VOICES_DIR={Path(VOICES).as_posix()}\n")
    monkeypatch.setenv("COLAB_BLENDER_ENV", str(tmp_path / ".env"))
    bridge = Bridge(Settings.load())
    auth = {"Authorization": "Bearer " + ClientRegistry(bridge.settings.clients_file).add(Client("test"))}
    out = Path(os.environ.get("GPU_BRIDGE_TEST_OUT", tmp_path))
    metrics = {}
    with TestClient(create_app(bridge, Worker(bridge)), headers=auth) as http:
        for name, (language, text) in LINES.items():
            r = http.post("/v1/jobs", json={
                "workload": "gpt-sovits", "operation": "synthesize", "backend": "local", "idempotencyKey": name,
                "input": {"voiceProfileId": VOICE, "text": text, "language": language, "outputFormat": "mp3", "seed": 7,
                          "bitrateKbps": 64, "limits": {"maxDurationSeconds": 15, "maxBytes": 500_000}}})
            assert r.status_code == 202, r.text
            deadline = time.monotonic() + 300
            while (job := http.get(r.headers["location"]).json())["state"] in ("queued", "running"):
                assert time.monotonic() < deadline, job
                time.sleep(0.5)
            assert job["state"] == "succeeded", job["error"]
            mp3 = out / f"{name}.mp3"
            mp3.write_bytes(http.get(f"/v1/artifacts/{job['outputs'][0]['artifactId']}").content)
            assert 1 < audio.duration(mp3) < 15 and mp3.stat().st_size < 500_000
            assert job["metrics"]["device"] == device
            metrics[name] = {"gpu": job["gpu"], "sizeBytes": mp3.stat().st_size, **job["metrics"]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), "utf-8")
    assert "traveller" not in "".join(p.read_text("utf-8") for p in (bridge.settings.state_dir / "logs").iterdir())
