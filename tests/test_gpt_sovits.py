"""The GPT-SoVITS workload, with the model replaced by a fake inference process."""

import shutil
import sys
import threading
import time

import pytest
from conftest import speech, wait

from gpu_bridge.clients import OPERATOR, Client
from gpu_bridge.errors import BridgeError
from gpu_bridge.workloads import gpt_sovits

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")


def code(exc):
    return exc.value.code


@pytest.mark.parametrize("inp, expected", [
    ({"text": "..."}, "INVALID_INPUT"), ({"text": "x" * 301}, "TEXT_TOO_LONG"), ({"language": "fr"}, "INVALID_INPUT"),
    ({"voiceProfileId": "../demo"}, "NOT_FOUND"), ({"voiceProfileId": "nope"}, "NOT_FOUND"),
    ({"outputFormat": "exe"}, "INVALID_INPUT"), ({"command": "rm"}, "INVALID_INPUT"),
])
def test_bad_speech_input(bridge, inp, expected):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech(**inp))
    assert code(e) == expected
    assert "x" * 50 not in e.value.message


@needs_ffmpeg
def test_mp3_limits_fail_without_truncating(bridge, worker):
    bridge.seconds = 3.0
    ok = wait(bridge, bridge.submit(OPERATOR, speech(
        "a", outputFormat="mp3", bitrateKbps=64, limits={"maxDurationSeconds": 15, "maxBytes": 500_000}))[0]["id"])
    assert ok["state"] == "succeeded", ok["error"]
    out = ok["outputs"][0]
    assert out["mediaType"] == "audio/mpeg" and 20_000 < out["sizeBytes"] < 30_000
    assert 3.0 <= ok["metrics"]["durationSeconds"] < 3.2
    for key, limits, expected in (("b", {"maxDurationSeconds": 2}, "OUTPUT_TOO_LONG"), ("c", {"maxBytes": 999}, "OUTPUT_TOO_LARGE")):
        job = wait(bridge, bridge.submit(OPERATOR, speech(key, outputFormat="mp3", limits=limits))[0]["id"])
        assert job["error"]["code"] == expected and job["outputs"] is None


@pytest.mark.parametrize("old, new", [
    ("rights: {basis: original, holder: Tester,", "rights: {basis: original, holder: '',"),
    ("reference_audio: ref.wav", "reference_audio: ../../.env"),
    ("languages: [en, yue]", "languages: []"),
])
def test_bad_voice_profiles_are_refused(bridge, old, new):
    p = bridge.workloads["gpt-sovits"].voices.root / "demo" / "profile.yaml"
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech())
    assert code(e) == "VOICE_PROFILE_INVALID"


def test_voice_profile_can_be_limited_to_clients(bridge):
    p = bridge.workloads["gpt-sovits"].voices.root / "demo" / "profile.yaml"
    p.write_text(p.read_text() + "clients: [game]\n")
    bridge.submit(Client("game", workloads=("gpt-sovits",)), speech())
    with pytest.raises(BridgeError) as e:
        bridge.submit(Client("other", workloads=("gpt-sovits",)), speech())
    assert code(e) == "NOT_FOUND"


# ----------------------------------------------------------------------------- warm inference process

FAKE_INFER = """
import json, os, sys, time
print(json.dumps({"ready": True, "device": "cpu", "load_seconds": 0, "pid": os.getpid()}), flush=True)
for line in sys.stdin:
    t = json.loads(line)["text"]
    if t == "die": os._exit(3)
    if t == "hang": time.sleep(60)
    if t == "oom": print(json.dumps({"ok": False, "code": "OUT_OF_MEMORY", "message": "full"}), flush=True); continue
    print(json.dumps({"ok": True}), flush=True)
"""


@pytest.fixture
def engine(tmp_path, monkeypatch):
    (tmp_path / "infer.py").write_text(FAKE_INFER)
    monkeypatch.setattr(gpt_sovits, "INFER", tmp_path / "infer.py")
    monkeypatch.setattr(gpt_sovits.setup, "venv_python", lambda home: sys.executable)
    e = gpt_sovits.WarmEngine(tmp_path, "cpu", tmp_path / "e.log")
    yield e
    e.close()


def test_warm_engine_reuses_process_and_recovers(engine):
    cancel, stages = threading.Event(), []

    def say(text):
        return engine.synthesize({"text": text}, cancel, stages.append)

    pid = say("a")["runtime"]["pid"]
    assert say("b")["runtime"]["pid"] == pid
    assert stages == ["load_models", "synthesize", "synthesize"]
    for text, expected in (("die", "RUNTIME_LOST"), ("oom", "OUT_OF_MEMORY")):
        with pytest.raises(BridgeError) as e:
            say(text)
        assert code(e) == expected
        assert say("again")["runtime"]["pid"] != pid
    threading.Timer(0.5, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(BridgeError) as e:
        say("hang")
    assert code(e) == "CANCELLED" and time.monotonic() - t0 < 10 and engine.proc is None
