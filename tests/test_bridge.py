"""GPU Bridge tests with the GPU work replaced by fakes (no model, no Colab). Real runs: test_gpt_sovits_real.py."""

import json
import math
import shutil
import struct
import sys
import threading
import time
import wave
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from gpu_bridge import backends, mcp_tools
from gpu_bridge.api import create_app
from gpu_bridge.backends import colab
from gpu_bridge.bridge import Bridge
from gpu_bridge.clients import OPERATOR, Client, ClientRegistry
from gpu_bridge.errors import BridgeError
from gpu_bridge.jobs import CBError
from gpu_bridge.remote import run_job
from gpu_bridge.settings import Settings
from gpu_bridge.worker import Worker
from gpu_bridge.workloads import gpt_sovits

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
FINAL = ("succeeded", "failed", "cancelled")


def write_wav(path, seconds=1.0, rate=32000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(i / 20))) for i in range(int(seconds * rate))))


PROFILE = """reference_audio: ref.wav
reference_text: A test sentence.
reference_language: en
languages: [en, yue]
rights: {basis: original, holder: Tester, evidence: synthetic tone, approved_by: tester, approved_on: 2027-01-02}
"""


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for k in ("GCS_BUCKET", "GPU_BRIDGE_PAID_GPUS", "GPT_SOVITS_DEVICE", "COLAB_BLENDER_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / ".env").write_text(f"GPT_SOVITS_HOME={(tmp_path / 'sovits').as_posix()}\n")
    monkeypatch.setenv("COLAB_BLENDER_ENV", str(tmp_path / ".env"))
    voice = tmp_path / "voices" / "demo"
    voice.mkdir(parents=True)
    (voice / "profile.yaml").write_text(PROFILE)
    write_wav(voice / "ref.wav", 4)
    return Settings.load()


@pytest.fixture
def bridge(settings, monkeypatch):
    b = Bridge(settings)
    b.calls = []
    b.hold = threading.Event()
    b.hold.set()
    b.seconds = 1.0

    def run_local(plan, rec, ctx):
        b.calls.append(plan)
        while not b.hold.is_set():
            if ctx.cancel.wait(0.02):
                raise BridgeError("CANCELLED", "stopped")
        write_wav(Path(rec.data["out_dir"]) / "speech.wav", b.seconds)
        rec.update(state="succeeded", summary={"model_version": "fake", "generation_seconds": 0.1})

    w = b.workloads["gpt-sovits"]
    monkeypatch.setattr(w, "run_local", run_local)
    monkeypatch.setattr(w, "setup_problem", lambda backend: None)
    monkeypatch.setattr(backends, "gpu_info", lambda: {"name": "Tesla T4", "memory": "15360 MiB", "driver": "1"})
    return b


@pytest.fixture
def worker(bridge):
    w = Worker(bridge, poll_seconds=0.02)
    assert w.start()
    yield w
    bridge.hold.set()
    w.stop()


def request(key="k1", backend="local", runtime=None, **inp):
    return {"workload": "gpt-sovits", "operation": "synthesize", "backend": backend, "idempotencyKey": key,
            "runtime": runtime or {},
            "input": {"voiceProfileId": "demo", "text": "今日試吓新嘅語音系統。", "language": "yue", "outputFormat": "wav", **inp}}


def wait(bridge, job_id, states=FINAL):
    for _ in range(500):
        job = bridge.store.job(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(job)


def code(exc):
    return exc.value.code


# ----------------------------------------------------------------------------- jobs

def test_job_runs_and_reports_hardware_and_output(bridge, worker):
    job, created = bridge.submit(OPERATOR, request())
    assert created and job["state"] == "queued"
    job = wait(bridge, job["id"])
    assert job["state"] == "succeeded", job["error"]
    assert job["gpu"] == {"name": "Tesla T4", "vramMb": 15360, "driver": "1", "cudaAvailable": True}
    assert job["metrics"]["durationSeconds"] == 1.0
    assert job["request"] is None  # the spoken text is not kept
    row, path = bridge.artifact_file(OPERATOR, job["outputs"][0]["artifactId"])
    assert path.stat().st_size == row["size"]
    tts = bridge.calls[0].job["tts"]
    assert (tts["text_lang"], tts["prompt_lang"]) == ("yue", "en")
    assert not (bridge.settings.state_dir / "work" / job["id"]).exists()


def test_duplicates_do_not_create_work(bridge, worker):
    results = []
    threads = [threading.Thread(target=lambda: results.append(bridge.submit(OPERATOR, request()))) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(created for _, created in results) == 1
    assert len({job["id"] for job, _ in results}) == 1
    wait(bridge, results[0][0]["id"])
    assert bridge.submit(OPERATOR, request())[1] is False
    assert len(bridge.calls) == 1
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, request(text="Other"))
    assert code(e) == "IDEMPOTENCY_CONFLICT"
    assert bridge.submit(Client("other"), request())[1] is True  # keys are per client


def test_cancel_queued_and_running_one_at_a_time(bridge, worker):
    bridge.hold.clear()
    first = bridge.submit(OPERATOR, request("a"))[0]["id"]
    wait(bridge, first, ("running",))
    second = bridge.submit(OPERATOR, request("b"))[0]["id"]
    time.sleep(0.2)
    assert bridge.store.job(second)["state"] == "queued"
    assert bridge.cancel(OPERATOR, second)["state"] == "cancelled"
    bridge.cancel(OPERATOR, first)
    assert wait(bridge, first)["state"] == "cancelled"
    assert len(bridge.calls) == 1


def test_timeout_is_distinct_from_cancellation(bridge, worker):
    bridge.hold.clear()
    bridge.settings.max_job_minutes = 0.005
    job = wait(bridge, bridge.submit(OPERATOR, request())[0]["id"])
    assert (job["state"], job["error"]["code"], job["error"]["retryable"]) == ("failed", "TIMEOUT", False)


def test_interrupted_jobs_fail_as_lost_and_queued_ones_survive(bridge, monkeypatch):
    lost = bridge.submit(OPERATOR, request("a"))[0]["id"]
    queued = bridge.submit(OPERATOR, request("b"))[0]["id"]
    assert bridge.store.claim("local")["id"] == lost
    released = []
    monkeypatch.setattr(bridge.backends["local"], "release_lost", released.append)
    w = Worker(bridge, 0.02)
    w.start()
    try:
        job = bridge.store.job(lost)
        assert (job["state"], job["error"]["code"], job["error"]["retryable"]) == ("failed", "RUNTIME_LOST", True)
        assert released == [lost]
        assert wait(bridge, queued)["state"] == "succeeded"
    finally:
        w.stop()


def test_shutdown_marks_running_job_lost_and_only_one_worker_runs(bridge):
    w = Worker(bridge, 0.02)
    assert w.start() and bridge.worker_lock.held()
    other = Bridge(bridge.settings)
    assert not Worker(other).start()
    bridge.hold.clear()
    job_id = bridge.submit(OPERATOR, request())[0]["id"]
    wait(bridge, job_id, ("running",))
    w.stop()
    assert bridge.store.job(job_id)["error"]["code"] == "RUNTIME_LOST"
    assert not other.worker_lock.held()


def test_queue_limit(bridge):
    bridge.settings.max_queued_per_client = 2
    bridge.submit(OPERATOR, request("a"))
    bridge.submit(OPERATOR, request("b"))
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, request("c"))
    assert code(e) == "QUEUE_FULL"
    assert bridge.submit(OPERATOR, request("a"))[1] is False  # a retry still works


@pytest.mark.parametrize("change, expected", [
    ({"workload": "shell"}, "UNSUPPORTED_WORKLOAD"),
    ({"operation": "train"}, "UNSUPPORTED_OPERATION"),
    ({"backend": "gcp"}, "UNSUPPORTED_BACKEND"),
    ({"runtime": {"gpu": "A100"}}, "INVALID_INPUT"),
    ({"runtime": {"timeoutMinutes": 999}}, "INVALID_INPUT"),
    ({"idempotencyKey": ""}, "INVALID_INPUT"),
])
def test_bad_requests(bridge, change, expected):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, {**request(), **change})
    assert code(e) == expected


@pytest.mark.parametrize("inp, expected", [
    ({"text": "..."}, "INVALID_INPUT"), ({"text": "x" * 301}, "TEXT_TOO_LONG"), ({"language": "fr"}, "INVALID_INPUT"),
    ({"voiceProfileId": "../demo"}, "NOT_FOUND"), ({"voiceProfileId": "nope"}, "NOT_FOUND"),
    ({"outputFormat": "exe"}, "INVALID_INPUT"), ({"command": "rm"}, "INVALID_INPUT"),
])
def test_bad_speech_input(bridge, inp, expected):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, request(**inp))
    assert code(e) == expected
    assert "x" * 50 not in e.value.message


@needs_ffmpeg
def test_mp3_limits_fail_without_truncating(bridge, worker):
    bridge.seconds = 3.0
    ok = wait(bridge, bridge.submit(OPERATOR, request(
        "a", outputFormat="mp3", bitrateKbps=64, limits={"maxDurationSeconds": 15, "maxBytes": 500_000}))[0]["id"])
    assert ok["state"] == "succeeded", ok["error"]
    out = ok["outputs"][0]
    assert out["mediaType"] == "audio/mpeg" and 20_000 < out["sizeBytes"] < 30_000
    assert 3.0 <= ok["metrics"]["durationSeconds"] < 3.2
    for key, limits, expected in (("b", {"maxDurationSeconds": 2}, "OUTPUT_TOO_LONG"), ("c", {"maxBytes": 999}, "OUTPUT_TOO_LARGE")):
        job = wait(bridge, bridge.submit(OPERATOR, request(key, outputFormat="mp3", limits=limits))[0]["id"])
        assert job["error"]["code"] == expected and job["outputs"] is None


# ----------------------------------------------------------------------------- voices

@pytest.mark.parametrize("old, new", [
    ("rights: {basis: original, holder: Tester,", "rights: {basis: original, holder: '',"),
    ("reference_audio: ref.wav", "reference_audio: ../../.env"),
    ("languages: [en, yue]", "languages: []"),
])
def test_bad_voice_profiles_are_refused(bridge, old, new):
    p = bridge.settings.voices_dir / "demo" / "profile.yaml"
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, request())
    assert code(e) == "VOICE_PROFILE_INVALID"


def test_voice_profile_can_be_limited_to_clients(bridge):
    p = bridge.settings.voices_dir / "demo" / "profile.yaml"
    p.write_text(p.read_text() + "clients: [game]\n")
    bridge.submit(Client("game"), request())
    with pytest.raises(BridgeError) as e:
        bridge.submit(Client("other"), request())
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
    (tmp_path / "gpt_sovits").mkdir()
    (tmp_path / "gpt_sovits" / "infer.py").write_text(FAKE_INFER)
    monkeypatch.setattr(gpt_sovits, "WORKER_DIR", str(tmp_path))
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


# ----------------------------------------------------------------------------- colab

@pytest.fixture
def fake_colab(bridge, monkeypatch):
    seen = {"deleted": []}

    def run(cfg, job, inputs, rec, log, cancel):
        seen.update(job=job, inputs=inputs)
        write_wav(Path(rec.data["out_dir"]) / "speech.wav")
        rec.update(state=seen.get("state", "succeeded"), error=seen.get("error"), summary={},
                   gpu={"name": "NVIDIA L4", "memory": "23034 MiB", "driver": "2"})

    class FakeStorage:
        def __init__(self, cfg): ...

        def delete_job(self, job_id):
            seen["deleted"].append(job_id)

    monkeypatch.setattr(backends.colab, "run", run)
    monkeypatch.setattr(backends, "Storage", FakeStorage)
    monkeypatch.setattr(bridge.backends["colab"], "problem", lambda: None)
    return seen


def test_colab_job_reports_allocated_gpu_and_cleans_the_bucket(bridge, worker, fake_colab):
    job = wait(bridge, bridge.submit(OPERATOR, request(backend="colab"))[0]["id"])
    assert job["state"] == "succeeded", job["error"]
    assert job["gpu"]["name"] == "NVIDIA L4" and job["gpu"]["vramMb"] == 23034
    assert fake_colab["job"]["runtime"] == {"gpu": "T4", "timeout_minutes": 30}
    assert fake_colab["job"]["workload"] == "gpt-sovits" and "reference.wav" in fake_colab["inputs"]
    assert fake_colab["deleted"] == [job["id"]]


def test_colab_worker_errors_keep_their_code(bridge, worker, fake_colab):
    fake_colab.update(state="failed", error={"code": "OUT_OF_MEMORY", "message": "full", "hint": ""})
    job = wait(bridge, bridge.submit(OPERATOR, request(backend="colab"))[0]["id"])
    assert (job["state"], job["error"]["code"]) == ("failed", "OUT_OF_MEMORY")


def test_paid_gpu_needs_operator_approval(bridge, fake_colab):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, request(backend="colab", runtime={"gpu": "L4"}))
    assert code(e) == "PAID_GPU_NOT_APPROVED"
    bridge.settings.paid_gpus = frozenset({"L4"})
    bridge.submit(OPERATOR, request(backend="colab", runtime={"gpu": "L4"}))


def test_api_clients_cannot_use_colab_by_default(bridge, fake_colab):
    with pytest.raises(BridgeError) as e:
        bridge.submit(Client("game"), request(backend="colab"))
    assert code(e) == "FORBIDDEN"


def test_colab_wait_sends_cancel_and_gives_up_on_a_silent_worker(monkeypatch):
    sent = []

    class St:
        def read_json(self, *a):
            return None

        def upload_bytes(self, job_id, rel, data, ctype):
            sent.append((rel, json.loads(data)))

    class Cs:
        def handle_dialogs(self, allow_cpu): ...

    monkeypatch.setattr(colab, "CANCEL_GRACE_S", 0)
    monkeypatch.setattr(colab.time, "sleep", lambda s: None)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CBError) as e:
        colab._wait(Cs(), St(), "j", None, lambda *a, **k: None, False, 999, cancel)
    assert code(e) == "CANCELLED" and sent == [("control.json", {"cancel": True})]


def test_worker_runs_gpt_sovits_on_colab_side(tmp_path, monkeypatch):
    """run_job.execute_gpt_sovits with the installer and the inference command faked."""
    import gpu_bridge.remote

    monkeypatch.setitem(sys.modules, "worker", gpu_bridge.remote)  # Colab imports it as `worker`
    from worker.gpt_sovits import setup

    monkeypatch.setattr(setup, "install", lambda *a: None)
    rep = run_job.Reporter("j", None, str(tmp_path / "worker.log"))
    result = {"ok": True, "generation_seconds": 1}

    def run_cmd(cmd, rep, check=True):
        req = json.loads(Path(cmd[cmd.index("--request") + 1]).read_text("utf-8"))
        assert req["ref_audio"] == str(tmp_path / "reference.wav") and req["text"] == "hi"
        Path(cmd[cmd.index("--result") + 1]).write_text(json.dumps(result))

    monkeypatch.setattr(run_job, "run_cmd", run_cmd)
    job = {"tts": {"text": "hi", "ref_audio": "reference.wav"}}
    assert run_job.execute_gpt_sovits(job, str(tmp_path), str(tmp_path), rep) == {"generation_seconds": 1}
    result = {"ok": False, "code": "OUT_OF_MEMORY", "message": "full"}
    with pytest.raises(run_job.JobError) as e:
        run_job.execute_gpt_sovits(job, str(tmp_path), str(tmp_path), rep)
    assert code(e) == "OUT_OF_MEMORY"
    rep.close()


def test_cancel_kills_a_silent_command(tmp_path):
    rep = run_job.Reporter("j", None, str(tmp_path / "worker.log"))

    def cancel():
        rep.cancelled.set()
        rep.proc.kill()

    threading.Timer(1, cancel).start()
    with pytest.raises(run_job.JobError) as e:
        run_job.run_cmd([sys.executable, "-c", "import time; time.sleep(60)"], rep)
    assert code(e) == "CANCELLED"
    rep.close()


# ----------------------------------------------------------------------------- REST

@pytest.fixture
def api(bridge):
    registry = ClientRegistry(bridge.settings.clients_file)
    tokens = {n: registry.add(Client(n)) for n in ("game", "other")}
    assert tokens["game"] not in bridge.settings.clients_file.read_text()
    with TestClient(create_app(bridge, Worker(bridge, 0.02))) as http:
        http.as_ = {n: {"Authorization": f"Bearer {t}"} for n, t in tokens.items()}
        yield http
        bridge.hold.set()


def test_rest_submit_poll_download(api, bridge):
    r = api.post("/v1/jobs", json=request(), headers=api.as_["game"])
    assert r.status_code == 202 and r.json()["state"] == "queued"
    url = r.headers["location"]
    assert api.post("/v1/jobs", json=request(), headers=api.as_["game"]).status_code == 200
    wait(bridge, r.json()["id"])
    job = api.get(url, headers=api.as_["game"]).json()
    out = job["outputs"][0]
    r = api.get(f"/v1/artifacts/{out['artifactId']}", headers=api.as_["game"])
    import hashlib
    assert hashlib.sha256(r.content).hexdigest() == out["sha256"] == r.headers["x-checksum-sha256"]
    for path in (url, f"/v1/artifacts/{out['artifactId']}"):  # other clients can't tell that it exists
        assert api.get(path, headers=api.as_["other"]).status_code == 404
    assert api.post(url + "/cancel", headers=api.as_["other"]).status_code == 404


@pytest.mark.parametrize("auth", [None, "Bearer wrong", "Basic abc", "Bearer "])
@pytest.mark.parametrize("method, path", [("GET", "/v1/health"), ("GET", "/v1/capabilities"), ("POST", "/v1/jobs"),
                                          ("POST", "/v1/artifacts"), ("GET", "/v1/jobs/x"), ("GET", "/v1/artifacts/x"),
                                          ("POST", "/v1/jobs/x/cancel")])
def test_rest_requires_a_token(api, method, path, auth):
    r = api.request(method, path, headers={"Authorization": auth} if auth else {})
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"


def test_revoked_client_is_locked_out(api, bridge):
    assert api.get("/v1/health", headers=api.as_["game"]).json()["workerRunning"] is True
    ClientRegistry(bridge.settings.clients_file).remove("game")
    assert api.get("/v1/health", headers=api.as_["game"]).status_code == 401


def test_rest_limits_and_bad_bodies(api, bridge):
    h = api.as_["game"]
    assert api.post("/v1/jobs", content=b"{", headers=h).status_code == 400
    assert api.post("/v1/jobs", content=b"[1]", headers=h).status_code == 400
    assert api.post("/v1/jobs", content=b"x" * 300_000, headers=h).status_code == 413
    bridge.settings.max_upload_bytes = 1000
    assert api.post("/v1/artifacts", content=b"x" * 2000, headers=h).status_code == 413
    assert not list(bridge.artifacts.root.iterdir())
    for _ in range(200):
        r = api.get("/v1/jobs/x", headers=h)
    assert r.status_code == 429 and r.headers["retry-after"]
    assert api.get("/v1/jobs/x", headers=api.as_["other"]).status_code == 404


def glb(doc):
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body), len(body), b"JSON") + body


def test_uploads_are_typed_by_content(api):
    h = api.as_["game"]
    ok = api.post("/v1/artifacts", content=glb({"buffers": [{"byteLength": 0}]}), headers=h)
    assert ok.status_code == 201 and ok.json()["filename"] == "upload.glb"
    for bad in (b"#!/bin/sh\n", b"BLENDER-v405", b"", b"glTF",
                glb({"images": [{"uri": "file:///etc/passwd"}]}), glb({"buffers": [{"uri": "../../x.bin"}]}), glb([1])):
        assert api.post("/v1/artifacts", content=bad, headers=h).status_code == 415


def test_artifacts_expire(bridge, tmp_path):
    (tmp_path / "a").write_bytes(b"\x89PNG\r\n\x1a\n")
    bridge.artifacts.retention_days = -1
    row = bridge.artifacts.add_upload(tmp_path / "a", "operator")
    with pytest.raises(BridgeError):
        bridge.artifact_file(OPERATOR, row["id"])
    bridge.artifacts.purge()
    assert not list(bridge.artifacts.root.iterdir())


def test_capabilities_hide_what_a_client_may_not_use(bridge):
    caps = bridge.capabilities(Client("speech-only", workloads=("gpt-sovits",)))
    assert [w["id"] for w in caps["workloads"]] == ["gpt-sovits"]
    assert caps["workloads"][0]["voiceProfiles"] == [
        {"id": "demo", "version": 1, "modelVersion": "v2ProPlus", "languages": ["en", "yue"]}]
    by_id = {b["id"]: b for b in caps["backends"]}
    assert by_id["local"]["gpu"]["name"] == "Tesla T4" and by_id["gcp"]["supported"] is False
    assert not by_id["colab"]["allowed"]


def test_blender_never_accepts_scripts(bridge):
    for inp in ({"script": "import os"}, {"artifactId": "x", "source": {"type": "script"}}):
        with pytest.raises(BridgeError) as e:
            bridge.submit(OPERATOR, {**request(), "workload": "blender", "operation": "convert", "input": inp})
        assert code(e) == "INVALID_INPUT"


# ----------------------------------------------------------------------------- MCP

ORIGINAL_TOOLS = {  # name -> argument names; changing these breaks existing users
    "validate_job": {"job_file"}, "submit_job": {"job_file", "backend", "gpu", "profile"}, "get_job_status": {"job_id"},
    "wait_for_job": {"job_id", "max_wait_seconds"}, "get_job_logs": {"job_id", "tail_chars"}, "list_jobs": {"limit"},
    "cancel_job": {"job_id"}, "new_job": {"name", "source_type", "directory"}, "list_profiles": set(),
    "doctor": {"check_colab", "profile"}, "presets": set()}


def mcp_call(name, args):
    import asyncio

    from gpu_bridge.mcp_server import mcp

    res = asyncio.run(mcp.call_tool(name, args))
    return json.loads(res.content[0].text)


def test_mcp_keeps_original_tools():
    import asyncio

    from gpu_bridge.mcp_server import mcp

    tools = {t.name: set(t.input_schema.get("properties", {})) for t in asyncio.run(mcp.list_tools())}
    assert {k: tools[k] for k in ORIGINAL_TOOLS} == ORIGINAL_TOOLS
    assert {n for n in tools if n not in ORIGINAL_TOOLS} == {
        "bridge_capabilities", "bridge_submit", "bridge_job", "bridge_cancel", "bridge_upload", "bridge_save_artifact"}


def test_mcp_uses_the_same_queue(bridge, worker, monkeypatch, tmp_path):
    monkeypatch.setattr(mcp_tools, "Bridge", lambda settings: bridge)
    req = request()
    job = mcp_call("bridge_submit", {"workload": req["workload"], "operation": req["operation"], "input": req["input"]})
    assert job["created"], job
    wait(bridge, job["id"])
    job = mcp_call("bridge_job", {"job_id": job["id"]})
    dest = tmp_path / "x" / "line.wav"
    args = {"artifact_id": job["outputs"][0]["artifactId"], "path": str(dest)}
    assert mcp_call("bridge_save_artifact", args)["sizeBytes"] == dest.stat().st_size
    assert mcp_call("bridge_save_artifact", args)["error"]["code"] == "INVALID_INPUT"
    assert mcp_call("bridge_job", {"job_id": "nope"})["error"]["code"] == "NOT_FOUND"
