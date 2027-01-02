"""The remote runner, without Colab: a local HTTP server stands in for the bucket's signed URLs."""

import http.server
import io
import json
import re
import subprocess
import sys
import tarfile
import threading

import pytest

from gpu_bridge import context, processes
from gpu_bridge.backends.base import runner_bundle
from gpu_bridge.backends.colab import notebook
from gpu_bridge.errors import BridgeError
from gpu_bridge.remote import run_job
from gpu_bridge.workloads import ALL
from gpu_bridge.workloads.gpt_sovits.remote import handler as sovits

HANDLER = """
import os
from . import helper

def run(task):
    task.stage("work")
    with open(os.path.join(task.in_dir, "sub", "a.txt")) as f:
        text = f.read()
    if text == "fail":
        raise task.error("PIPELINE_ERROR", "bad input", "fix it")
    task.run([__import__("sys").executable, "-c", "print('from a command')"])
    with open(os.path.join(task.out_dir, "b.txt"), "w") as f:
        f.write(helper.shout(text))
    return {"length": len(text)}
"""


@pytest.fixture
def remote_dir(tmp_path):
    d = tmp_path / "workload_src" / "remote"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "helper.py").write_text("def shout(s):\n    return s.upper()\n")
    (d / "handler.py").write_text(HANDLER)
    return d


@pytest.fixture
def bucket():
    """{path: bytes} over HTTP, with GET and PUT."""
    files = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path in files else 404)
            self.end_headers()
            self.wfile.write(files.get(self.path, b""))

        def do_PUT(self):
            files[self.path] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a): ...

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    files["url"] = f"http://127.0.0.1:{server.server_port}"
    yield files
    server.shutdown()


@pytest.mark.parametrize("text, state", [("hello", "succeeded"), ("fail", "failed")])
def test_the_notebook_cell_runs_a_bundled_workload(tmp_path, remote_dir, bucket, text, state):
    """Executes the runner notebook's own code against a real bundle, in a clean interpreter."""
    url = bucket["url"]
    bucket.update({"/a": text.encode(), "/worker": runner_bundle(remote_dir), "/manifest": json.dumps({
        "job": {"job_id": "j", "runtime": {"gpu": "none"}}, "inputs": {"sub/a.txt": url + "/a"},
        "worker_bundle": url + "/worker", "control": url + "/control",
        "outputs": {k: f"{url}/out/{k}" for k in ("status", "log", "bundle")}}).encode()})
    root = tmp_path.as_posix() + "/content"
    cell = notebook.RUN_CELL.replace("/content", root)
    cell = cell.replace("run_job.main_colab", f"run_job.COLAB_ROOT = {root!r}\nrun_job.main_colab")
    script = tmp_path / "cell.py"
    script.write_text(f'MANIFEST_URL = "{url}/manifest"\n{cell}', "utf-8")
    proc = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    status = json.loads(bucket["/out/status"])
    assert status["state"] == state, status
    with tarfile.open(fileobj=io.BytesIO(bucket["/out/bundle"])) as tar:
        names = set(tar.getnames())
        if state == "succeeded":
            assert tar.extractfile("./b.txt").read() == b"HELLO" and status["summary"] == {"length": 5}
        else:
            assert status["error"] == {"code": "PIPELINE_ERROR", "message": "bad input", "hint": "fix it"}
    assert "./logs/worker.log" in names
    assert b"=== work" in bucket["/out/log"]


@pytest.mark.parametrize("text", ["hello", "fail"])
def test_same_handler_runs_on_this_host(tmp_path, remote_dir, text):
    (tmp_path / "a").write_text(text)
    stages = []
    ctx = context.RunContext(lambda m: None, lambda stage=None, **k: stages.append(stage))
    plan = context.Plan({"job_id": "j"}, {"sub/a.txt": str(tmp_path / "a")})
    (tmp_path / "work" / "out").mkdir(parents=True)
    if text == "fail":
        with pytest.raises(BridgeError) as e:
            processes.run_here(remote_dir, plan, tmp_path / "work", ctx)
        assert e.value.code == "PIPELINE_ERROR"
    else:
        assert processes.run_here(remote_dir, plan, tmp_path / "work", ctx) == {"length": 5}
        assert (tmp_path / "work" / "out" / "b.txt").read_text() == "HELLO" and stages == ["work"]


@pytest.mark.parametrize("workload", ALL, ids=lambda w: w.id)
def test_bundle_is_self_contained(workload, settings):
    """Only the runner and this workload travel, and no shipped file imports the bridge."""
    with tarfile.open(fileobj=io.BytesIO(runner_bundle(workload(settings).remote_dir))) as tar:
        names = tar.getnames()
        assert {"worker/__init__.py", "worker/run_job.py", "worker/workload/handler.py"} <= set(names)
        assert not any("__pycache__" in n for n in names)
        for n in names:
            if n.endswith(".py"):
                assert not re.search(rb"^\s*(from|import) gpu_bridge", tar.extractfile(n).read(), re.M), n


def test_cancel_kills_a_silent_command(tmp_path):
    rep = run_job.Reporter("j", None, str(tmp_path / "worker.log"))
    task = run_job.Task({}, "", "", None, rep, "")

    def cancel():
        rep.cancelled.set()
        rep.proc.kill()

    threading.Timer(1, cancel).start()
    with pytest.raises(run_job.JobError) as e:
        task.run([sys.executable, "-c", "import time; time.sleep(60)"])
    assert e.value.code == "CANCELLED"
    rep.close()


def test_gpt_sovits_handler(tmp_path, monkeypatch):
    """With the installer and the inference command faked."""
    monkeypatch.setattr(sovits.setup, "install", lambda *a: None)
    rep = run_job.Reporter("j", None, str(tmp_path / "worker.log"))
    task = run_job.Task({"tts": {"text": "hi", "ref_audio": "reference.wav"}}, str(tmp_path), str(tmp_path), None, rep, "")
    result = {"ok": True, "generation_seconds": 1}

    def run(cmd, check=True):
        with open(cmd[cmd.index("--request") + 1], encoding="utf-8") as f:
            req = json.load(f)
        assert req["ref_audio"] == str(tmp_path / "reference.wav") and req["text"] == "hi"
        with open(cmd[cmd.index("--result") + 1], "w") as f:
            json.dump(result, f)

    task.run = run
    assert sovits.run(task) == {"generation_seconds": 1}
    result = {"ok": False, "code": "OUT_OF_MEMORY", "message": "full"}
    with pytest.raises(run_job.JobError) as e:
        sovits.run(task)
    assert e.value.code == "OUT_OF_MEMORY"
    rep.close()


NAMES = {"T4": "Tesla T4", "L4": "NVIDIA L4", "A100": "NVIDIA A100-SXM4-40GB", "H100": "NVIDIA H100 80GB HBM3",
         "G4": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}


@pytest.mark.parametrize("want", run_job.GPU_NAMES)
@pytest.mark.parametrize("got", run_job.GPU_NAMES)
def test_gpu_check(want, got):
    gpu = {"name": NAMES[got]}
    if want == got:
        run_job.check_gpu(want, gpu)
    else:
        with pytest.raises(run_job.JobError) as e:
            run_job.check_gpu(want, gpu)
        assert e.value.code == "GPU_MISMATCH"


def test_no_gpu():
    run_job.check_gpu("none", None)
    with pytest.raises(run_job.JobError) as e:
        run_job.check_gpu("T4", None)
    assert e.value.code == "NO_GPU"
