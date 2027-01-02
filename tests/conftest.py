"""Fixtures. GPU work is replaced by fakes here; test_blender_real.py and test_gpt_sovits_real.py use the real thing."""

import math
import os
import struct
import threading
import time
import wave
from pathlib import Path

import pytest

from gpu_bridge.backends import local
from gpu_bridge.bridge import Bridge
from gpu_bridge.errors import BridgeError
from gpu_bridge.settings import Settings
from gpu_bridge.worker import Worker

PROFILE = """reference_audio: ref.wav
reference_text: A test sentence.
reference_language: en
languages: [en, yue]
rights: {basis: original, holder: Tester, evidence: synthetic tone, approved_by: tester, approved_on: 2027-01-02}
"""


def write_wav(path, seconds=1.0, rate=32000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(i / 20))) for i in range(int(seconds * rate))))


def speech(key="k1", backend="local", runtime=None, **inp):
    return {"workload": "gpt-sovits", "operation": "synthesize", "backend": backend, "idempotencyKey": key,
            "runtime": runtime or {},
            "input": {"voiceProfileId": "demo", "text": "今日試吓新嘅語音系統。", "language": "yue", "outputFormat": "wav", **inp}}


def wait(bridge, job_id, states=("succeeded", "failed", "cancelled")):
    for _ in range(500):
        job = bridge.store.job(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(job)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """An isolated configuration: never the developer's own ~/.gpu-bridge."""
    for k in list(os.environ):
        if k.startswith("GPU_BRIDGE_") and not k.startswith("GPU_BRIDGE_TEST_"):
            monkeypatch.delenv(k)
    path = tmp_path / ".env"
    path.write_text(f"GPU_BRIDGE_GPT_SOVITS_HOME={(tmp_path / 'sovits').as_posix()}\n"
                    f"GPU_BRIDGE_CHROME_PROFILE_DIR={(tmp_path / 'chrome').as_posix()}\n")
    monkeypatch.setenv("GPU_BRIDGE_ENV", str(path))
    return path


@pytest.fixture
def settings(tmp_path):
    voice = tmp_path / "voices" / "demo"
    voice.mkdir(parents=True)
    (voice / "profile.yaml").write_text(PROFILE)
    write_wav(voice / "ref.wav", 4)
    return Settings.load()


@pytest.fixture
def bridge(settings, monkeypatch):
    """A bridge whose speech workload writes a tone. Clear `hold` to keep a job running."""
    b = Bridge(settings)
    b.calls = []
    b.hold = threading.Event()
    b.hold.set()
    b.seconds = 1.0

    def run_local(plan, work, ctx):
        b.calls.append(plan)
        while not b.hold.is_set():
            if ctx.cancel.wait(0.02):
                raise BridgeError("CANCELLED", "stopped")
        write_wav(Path(work) / "out" / "speech.wav", b.seconds)
        return {"model_version": "fake", "generation_seconds": 0.1}

    w = b.workloads["gpt-sovits"]
    monkeypatch.setattr(w, "run_local", run_local)
    monkeypatch.setattr(w, "problem", lambda backend: None)
    monkeypatch.setattr(local, "gpu_info", lambda: {"name": "Tesla T4", "memory": "15360 MiB", "driver": "1"})
    return b


@pytest.fixture
def worker(bridge):
    w = Worker(bridge, poll_seconds=0.02)
    assert w.start()
    yield w
    bridge.hold.set()
    w.stop()
