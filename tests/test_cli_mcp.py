"""The command line and the MCP server: two thin views of the same queue."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml
from conftest import speech, wait

from gpu_bridge import cli, local_client, mcp_server
from gpu_bridge.clients import Client
from gpu_bridge.local_client import LocalClient
from gpu_bridge.settings import Settings

ROOT = Path(__file__).parents[1]


@pytest.fixture
def queue(bridge, worker, monkeypatch):
    """CLI and MCP calls use the test's bridge, whose worker already runs."""
    monkeypatch.setattr(local_client, "Bridge", lambda settings: bridge)
    return bridge


@pytest.fixture
def job_file(tmp_path):
    body = speech()
    del body["idempotencyKey"]
    path = tmp_path / "line" / "job.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(body, allow_unicode=True), "utf-8")
    return str(path)


def call(name, **args):
    return json.loads(asyncio.run(mcp_server.mcp.call_tool(name, args)).content[0].text)


def run(capsys, *argv):
    code = cli.main([*argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


# ----------------------------------------------------------------------------- CLI

def test_run_saves_outputs_in_the_output_folder(queue, job_file, capsys):
    code, job = run(capsys, "run", job_file)
    assert code == 0 and job["state"] == "succeeded"
    out = Path(job["outputs"][0]["path"])
    assert out == queue.settings.output_dir.resolve() / job["id"] / "speech.wav" and out.stat().st_size > 1000
    assert cli.main(["list"]) == 0 and job["id"] in capsys.readouterr().out


def test_detached_job_can_be_followed_cancelled_and_logged(queue, job_file, capsys):
    queue.hold.clear()
    code, job = run(capsys, "run", job_file, "--detach")
    assert code == 0 and job["state"] == "queued"
    wait(queue, job["id"], ("running",))
    assert cli.main(["cancel", job["id"]]) == 0
    capsys.readouterr()
    code, job = run(capsys, "job", job["id"], "--wait")
    assert (code, job["state"]) == (130, "cancelled")
    assert cli.main(["log", job["id"]]) == 0 and "CANCELLED" in capsys.readouterr().out


@pytest.mark.parametrize("argv, expected, code", [
    (["run", "missing.yaml"], 2, "INVALID_INPUT"),
    (["job", "nope"], 2, "NOT_FOUND"),
    (["run", "FILE", "--backend", "colab"], 3, "BACKEND_NOT_READY"),
    (["run", "FILE", "--backend", "colab", "--gpu", "H100"], 3, "PAID_GPU_NOT_APPROVED"),
    (["run", "FILE", "--gpu", "T4"], 2, "INVALID_INPUT"),
])
def test_exit_codes(queue, job_file, capsys, argv, expected, code):
    got, res = run(capsys, *(job_file if a == "FILE" else a for a in argv))
    assert (got, res["error"]["code"]) == (expected, code)


def test_changing_the_backend_drops_its_gpu_choice(settings, tmp_path):
    f = tmp_path / "job.yaml"
    f.write_text("workload: w\nbackend: colab\nruntime: {gpu: T4, timeoutMinutes: 5}\n")
    c = LocalClient(settings)
    assert c.request(str(f))["runtime"] == {"gpu": "T4", "timeoutMinutes": 5}
    assert c.request(str(f), backend="local")["runtime"] == {"timeoutMinutes": 5}
    assert c.request(str(f), backend="colab", gpu="L4")["runtime"]["gpu"] == "L4"


def test_new_init_and_client(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").unlink()
    assert cli.main(["init"]) == 0 and Settings.load().get("BLENDER_VERSION") == "4.5"
    for template in cli.TEMPLATES:
        assert cli.main(["new", "thing", template, "--dir", template.replace("/", "-")]) == 0
    assert cli.main(["new", "thing", "blender/script", "--dir", "blender-script"]) == 2  # never overwrites
    capsys.readouterr()
    assert cli.main(["client", "add", "app"]) == 0
    assert capsys.readouterr().out.startswith("gb_")
    assert cli.main(["client", "list"]) == 0
    assert "blender,gpt-sovits" in capsys.readouterr().out


def test_doctor_checks_voices(queue, settings, capsys):
    code, res = run(capsys, "doctor", "gpt-sovits")
    assert {c["check"]: c["ok"] for c in res["checks"]}["voice demo"]
    (settings.base / "voices" / "demo" / "profile.yaml").write_text("version: 1\n")
    code, res = run(capsys, "doctor", "gpt-sovits")
    assert code == 3 and not {c["check"]: c["ok"] for c in res["checks"]}["voice demo"]


def test_worker_is_started_once_with_the_same_configuration(settings, monkeypatch):
    spawned = []
    monkeypatch.setattr(local_client, "spawn_detached", lambda cmd, log, env: spawned.append((cmd, env)))
    LocalClient(settings).ensure_worker()
    LocalClient(settings).ensure_worker()  # every MCP call makes a new client
    assert len(spawned) == 1
    assert spawned[0][0][1:4] == ["-m", "gpu_bridge", "worker"] and spawned[0][1] == {"GPU_BRIDGE_ENV": str(settings.source)}


def test_env_example_matches_the_packaged_template():
    assert (ROOT / ".env.example").read_text("utf-8") == \
        (ROOT / "src" / "gpu_bridge" / "templates" / "env.example").read_text("utf-8")


# ----------------------------------------------------------------------------- MCP

def test_mcp_tool_set():
    tools = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert tools == {"capabilities", "validate_job", "submit_job", "get_job", "get_job_log", "list_jobs", "cancel_job",
                     "upload_artifact", "save_outputs"}


def test_mcp_round_trip(queue, job_file, tmp_path):
    job = call("submit_job", job_file=job_file, idempotency_key="k")
    assert job["created"], job
    assert call("submit_job", job_file=job_file, idempotency_key="k")["created"] is False
    job = call("get_job", job_id=job["id"], wait_seconds=10)
    assert job["state"] == "succeeded"
    args = {"job_id": job["id"], "directory": str(tmp_path / "x")}
    assert Path(call("save_outputs", **args)["outputs"][0]["path"]).is_file()
    assert call("save_outputs", **args)["error"]["code"] == "INVALID_INPUT"  # never overwrites
    assert call("list_jobs")["jobs"][0]["id"] == job["id"]
    assert call("get_job", job_id="nope")["error"]["code"] == "NOT_FOUND"


def test_mcp_submits_without_a_file_and_sees_every_client(queue):
    req = speech()
    job = call("submit_job", workload=req["workload"], operation=req["operation"], input=req["input"])
    assert call("get_job", job_id=job["id"], wait_seconds=10)["state"] == "succeeded"
    other = queue.submit(Client("app", workloads=("gpt-sovits",)), speech())[0]
    assert call("get_job", job_id=other["id"], wait_seconds=10)["state"] == "succeeded"
    assert {j["client"] for j in call("list_jobs")["jobs"]} == {"operator", "app"}


def test_same_build_file_twice_is_the_same_request(queue, tmp_path, monkeypatch):
    """Inputs are snapshotted: a retry finds its job, and an edited script is a different request."""
    monkeypatch.setattr(queue.workloads["blender"], "problem", lambda backend: None)
    monkeypatch.setattr(queue.workloads["blender"], "run_local", lambda *a: {})
    (tmp_path / "b.py").write_text("one")
    (tmp_path / "job.yaml").write_text(
        "workload: blender\noperation: build\ninput: {name: b, source: {type: script, script: b.py}}")
    args = {"job_file": str(tmp_path / "job.yaml"), "idempotency_key": "k"}
    assert call("submit_job", **args)["created"] is True
    assert call("submit_job", **args)["created"] is False
    (tmp_path / "b.py").write_text("two")
    assert call("submit_job", **args)["error"]["code"] == "IDEMPOTENCY_CONFLICT"
