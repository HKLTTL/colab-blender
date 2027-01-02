"""The job queue: lifecycle, idempotency, cancellation, recovery, limits."""

import threading
import time

import pytest
from conftest import speech, wait

from gpu_bridge.bridge import Bridge
from gpu_bridge.clients import OPERATOR, Client
from gpu_bridge.errors import BridgeError
from gpu_bridge.worker import Worker


def code(exc):
    return exc.value.code


def test_job_runs_and_reports_hardware_and_output(bridge, worker):
    job, created = bridge.submit(OPERATOR, speech())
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
    threads = [threading.Thread(target=lambda: results.append(bridge.submit(OPERATOR, speech()))) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(created for _, created in results) == 1
    assert len({job["id"] for job, _ in results}) == 1
    wait(bridge, results[0][0]["id"])
    assert bridge.submit(OPERATOR, speech())[1] is False
    assert len(bridge.calls) == 1
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech(text="Other"))
    assert code(e) == "IDEMPOTENCY_CONFLICT"
    assert bridge.submit(Client("other", workloads=("gpt-sovits",)), speech())[1] is True  # keys are per client


def test_cancel_queued_and_running_one_at_a_time(bridge, worker):
    bridge.hold.clear()
    first = bridge.submit(OPERATOR, speech("a"))[0]["id"]
    wait(bridge, first, ("running",))
    second = bridge.submit(OPERATOR, speech("b"))[0]["id"]
    time.sleep(0.2)
    assert bridge.store.job(second)["state"] == "queued"
    assert bridge.cancel(OPERATOR, second)["state"] == "cancelled"
    bridge.cancel(OPERATOR, first)
    assert wait(bridge, first)["state"] == "cancelled"
    assert len(bridge.calls) == 1


def test_timeout_is_distinct_from_cancellation(bridge, worker):
    bridge.hold.clear()
    bridge.settings.max_job_minutes = 0.005
    job = wait(bridge, bridge.submit(OPERATOR, speech())[0]["id"])
    assert (job["state"], job["error"]["code"], job["error"]["retryable"]) == ("failed", "TIMEOUT", False)


def test_interrupted_jobs_fail_as_lost_and_queued_ones_survive(bridge, monkeypatch):
    lost = bridge.submit(OPERATOR, speech("a"))[0]["id"]
    queued = bridge.submit(OPERATOR, speech("b"))[0]["id"]
    assert bridge.store.claim("local")["id"] == lost
    released = []
    monkeypatch.setattr(bridge.backends["local"], "release_lost", released.append)
    w = Worker(bridge, 0.02)
    w.start()
    try:
        job = bridge.store.job(lost)
        assert (job["state"], job["error"]["code"], job["error"]["retryable"]) == ("failed", "RUNTIME_LOST", True)
        assert [j["id"] for j in released] == [lost]
        assert wait(bridge, queued)["state"] == "succeeded"
    finally:
        w.stop()


def test_shutdown_marks_running_job_lost_and_only_one_worker_runs(bridge):
    w = Worker(bridge, 0.02)
    assert w.start() and bridge.worker_lock.held()
    other = Bridge(bridge.settings)
    assert not Worker(other).start()
    bridge.hold.clear()
    job_id = bridge.submit(OPERATOR, speech())[0]["id"]
    wait(bridge, job_id, ("running",))
    w.stop()
    assert bridge.store.job(job_id)["error"]["code"] == "RUNTIME_LOST"
    assert not other.worker_lock.held()


def test_queue_limit(bridge):
    bridge.settings.max_queued_per_client = 2
    bridge.submit(OPERATOR, speech("a"))
    bridge.submit(OPERATOR, speech("b"))
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech("c"))
    assert code(e) == "QUEUE_FULL"
    assert bridge.submit(OPERATOR, speech("a"))[1] is False  # a retry still works


@pytest.mark.parametrize("change, expected", [
    ({"workload": "shell"}, "UNSUPPORTED_WORKLOAD"),
    ({"operation": "train"}, "UNSUPPORTED_OPERATION"),
    ({"backend": "moon"}, "UNSUPPORTED_BACKEND"),
    ({"runtime": {"gpu": "A100"}}, "INVALID_INPUT"),
    ({"runtime": {"timeoutMinutes": 999}}, "INVALID_INPUT"),
    ({"idempotencyKey": ""}, "INVALID_INPUT"),
])
def test_bad_requests(bridge, change, expected):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, {**speech(), **change})
    assert code(e) == expected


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
    assert by_id["local"]["gpu"]["name"] == "Tesla T4"
    assert not by_id["colab"]["allowed"]
