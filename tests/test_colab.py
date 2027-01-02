"""The Colab backend: profiles, GPU choice, notebooks, and the session loop with the browser and bucket faked."""

import json
import threading
from pathlib import Path

import pytest
from conftest import speech, wait, write_wav

from gpu_bridge.backends import colab
from gpu_bridge.backends.colab import browser, commands, notebook, session
from gpu_bridge.backends.colab.config import ColabConfig, add_profile, list_profiles
from gpu_bridge.clients import OPERATOR, Client
from gpu_bridge.context import RunContext
from gpu_bridge.errors import BridgeError
from gpu_bridge.settings import Settings

URL = "https://colab.research.google.com/github/o/r/blob/main/notebooks/runner.ipynb"


def code(exc):
    return exc.value.code


# ----------------------------------------------------------------------------- jobs

@pytest.fixture
def fake_colab(bridge, monkeypatch):
    seen = {"deleted": [], "cancelled": [], "buckets": [], "status": {"state": "succeeded", "summary": {}}}

    def run(cfg, remote_dir, plan, out_dir, ctx):
        seen.update(job=plan.job, inputs=plan.inputs, profile=cfg.profile)
        assert (remote_dir / "handler.py").is_file()
        write_wav(out_dir / "speech.wav")
        ctx.progress(gpu={"name": "NVIDIA L4", "memory": "23034 MiB", "driver": "2"})
        return seen["status"]

    class FakeStorage:
        def __init__(self, settings):
            seen["buckets"].append(settings.get("GCS_BUCKET"))

        def delete_job(self, job_id):
            seen["deleted"].append(job_id)

        def request_cancel(self, job_id):
            seen["cancelled"].append(job_id)

    monkeypatch.setattr(session, "run", run)
    monkeypatch.setattr(colab, "Storage", FakeStorage)
    monkeypatch.setattr(bridge.backends["colab"], "problem", lambda runtime=None: None)
    return seen


def test_job_reports_allocated_gpu_and_cleans_the_bucket(bridge, worker, fake_colab):
    job = wait(bridge, bridge.submit(OPERATOR, speech(backend="colab"))[0]["id"])
    assert job["state"] == "succeeded", job["error"]
    assert job["gpu"]["name"] == "NVIDIA L4" and job["gpu"]["vramMb"] == 23034
    assert fake_colab["job"]["runtime"] == {"gpu": "T4", "profile": "default"}
    assert "reference.wav" in fake_colab["inputs"]
    assert fake_colab["deleted"] == [job["id"]]


def test_runner_errors_keep_their_code(bridge, worker, fake_colab):
    fake_colab["status"] = {"state": "failed", "error": {"code": "OUT_OF_MEMORY", "message": "full", "hint": ""}}
    job = wait(bridge, bridge.submit(OPERATOR, speech(backend="colab"))[0]["id"])
    assert (job["state"], job["error"]["code"]) == ("failed", "OUT_OF_MEMORY")
    assert fake_colab["deleted"] == [job["id"]]


def test_paid_gpu_needs_operator_approval(bridge, fake_colab):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech(backend="colab", runtime={"gpu": "L4"}))
    assert code(e) == "PAID_GPU_NOT_APPROVED"
    bridge.backends["colab"].paid_gpus = {"L4"}
    bridge.submit(OPERATOR, speech(backend="colab", runtime={"gpu": "L4"}))


def test_api_clients_cannot_use_colab_by_default(bridge, fake_colab):
    with pytest.raises(BridgeError) as e:
        bridge.submit(Client("game", workloads=("gpt-sovits",)), speech(backend="colab"))
    assert code(e) == "FORBIDDEN"


def test_job_runs_on_the_account_it_was_submitted_with(bridge, worker, fake_colab, env, monkeypatch):
    path = add_profile(bridge.settings, "work")
    path.write_text(path.read_text() + "GPU_BRIDGE_GCS_BUCKET=work-bucket\n")
    job = bridge.submit(OPERATOR, speech(backend="colab", runtime={"profile": "work"}))[0]
    assert wait(bridge, job["id"])["state"] == "succeeded"
    assert fake_colab["profile"] == "work" and fake_colab["buckets"] == ["work-bucket"]
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech("k2", backend="colab", runtime={"profile": "nope"}))
    assert code(e) == "CONFIG"


def test_lost_job_is_cancelled_in_its_own_bucket(bridge, fake_colab):
    path = add_profile(bridge.settings, "work")
    path.write_text(path.read_text() + "GPU_BRIDGE_GCS_BUCKET=work-bucket\n")
    bridge.submit(OPERATOR, speech(backend="colab", runtime={"profile": "work"}))
    job = bridge.store.claim("colab")
    bridge.backends["colab"].release_lost(job)
    assert fake_colab["cancelled"] == [job["id"]] and fake_colab["buckets"] == ["work-bucket"]


def test_backend_explains_what_is_missing(bridge, tmp_path):
    with pytest.raises(BridgeError) as e:
        bridge.submit(OPERATOR, speech(backend="colab"))
    assert code(e) == "BACKEND_NOT_READY" and "GPU_BRIDGE_GCS_BUCKET" in e.value.message
    checks = {c.name: c.ok for c in commands.checks(ColabConfig.load(bridge.settings))}
    assert checks == {"Colab configuration": False, "Chrome profile": False}


# ----------------------------------------------------------------------------- session

class FakeBucket:
    """Plays the remote runner: `statuses` are returned one per poll."""

    def __init__(self, *statuses):
        self.statuses, self.sent = list(statuses), []

    def read_json(self, *a):
        return self.statuses.pop(0) if self.statuses else None

    def read_text(self, *a):
        return "remote log"

    def request_cancel(self, job_id):
        self.sent.append(job_id)


class FakeTab:
    def handle_dialogs(self, allow_cpu): ...


@pytest.fixture
def ctx(monkeypatch):
    monkeypatch.setattr(session.time, "sleep", lambda s: None)
    c = RunContext(lambda m: None, lambda **k: c.stages.append(k.get("stage")))
    c.stages = []
    c.cancel = threading.Event()
    c.cancel.wait = lambda s: c.cancel.is_set()
    return c


def test_wait_follows_stages_and_mirrors_the_log(ctx, tmp_path):
    beat = session.dt.datetime.now(session.dt.timezone.utc).isoformat()
    st = FakeBucket({"state": "starting", "stage": "boot", "heartbeat": beat}, {"state": "succeeded", "stage": "upload"})
    assert session._wait(FakeTab(), st, "j", tmp_path, ctx, False)["state"] == "succeeded"
    assert ctx.stages == ["boot", "upload"]
    assert (tmp_path / "logs" / "worker.log").read_text() == "remote log"


def test_wait_detects_a_lost_runtime(ctx, tmp_path):
    st = FakeBucket({"state": "starting", "stage": "boot", "heartbeat": "2020-01-01T00:00:00+00:00"})
    with pytest.raises(BridgeError) as e:
        session._wait(FakeTab(), st, "j", tmp_path, ctx, False)
    assert code(e) == "RUNTIME_LOST"


def test_wait_sends_cancel_and_gives_up_on_a_silent_runner(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "CANCEL_GRACE_S", -1)
    ctx.stop("CANCELLED")
    st = FakeBucket()
    with pytest.raises(BridgeError) as e:
        session._wait(FakeTab(), st, "j", tmp_path, ctx, False)
    assert code(e) == "CANCELLED" and st.sent == ["j"]


# ----------------------------------------------------------------------------- account profiles

@pytest.fixture
def account(env):
    env.write_text(env.read_text() + f"GPU_BRIDGE_GCS_BUCKET=shared\nGPU_BRIDGE_COLAB_NOTEBOOK_URL={URL}\n")
    return Settings.load


def test_profiles_isolate_the_account_and_inherit_the_rest(account):
    s = account()
    add_profile(s, "work")
    add_profile(s, "other")
    configs = [ColabConfig.load(s, p) for p in (None, "work", "other")]
    assert configs[1].settings.get("GCS_BUCKET") == "shared" and configs[1].notebook == URL
    assert len({c.chrome_profile_dir for c in configs}) == len({c.chrome_debug_port for c in configs}) == 3
    assert list_profiles(s) == ["other", "work"]


def test_profile_beats_environment_and_env_var_selects_it(account, monkeypatch):
    p = add_profile(account(), "work")
    p.write_text(p.read_text() + "GPU_BRIDGE_GCS_BUCKET=work-bucket\n")
    monkeypatch.setenv("GPU_BRIDGE_GCS_BUCKET", "from-shell")
    monkeypatch.setenv("GPU_BRIDGE_CHROME_DEBUG_PORT", "1234")
    work = ColabConfig.load(account(), "work")
    assert (work.settings.get("GCS_BUCKET"), work.chrome_debug_port) == ("work-bucket", 9334)
    monkeypatch.setenv("GPU_BRIDGE_PROFILE", "work")
    assert ColabConfig.load(account()).profile == "work"
    assert ColabConfig.load(account(), "default").settings.get("GCS_BUCKET") == "from-shell"


@pytest.mark.parametrize("name", ["../x", "default", "example", "Work", ""])
def test_bad_profile_names(account, name):
    with pytest.raises(BridgeError):
        add_profile(account(), name)


def test_incomplete_profile_is_an_error(account, env):
    (env.parent / ".env.half").write_text("GPU_BRIDGE_CHROME_DEBUG_PORT=9400\n")
    with pytest.raises(BridgeError, match="GPU_BRIDGE_CHROME_PROFILE_DIR"):
        ColabConfig.load(account(), "half")


def test_port_owned_by_another_browser_is_refused(account, monkeypatch):
    monkeypatch.setattr(browser, "cdp_alive", lambda cfg: True)
    with pytest.raises(BridgeError, match="belongs to a browser"):
        browser.ensure_chrome(ColabConfig.load(account()))


# ----------------------------------------------------------------------------- notebooks

def test_notebook_url_per_gpu(account):
    cfg = ColabConfig(account(), notebook=URL)
    assert cfg.notebook_url("T4") == cfg.notebook_url("none") == URL
    assert cfg.notebook_url("G4").endswith("/notebooks/runner-g4.ipynb")
    drive = "https://colab.research.google.com/drive/abc"
    assert ColabConfig(account(), notebook=drive).notebook_url("G4") == drive


def test_notebook_has_param_cell():
    nb = notebook.build_notebook()
    assert nb.metadata["accelerator"] == "GPU"
    assert any(notebook.PARAM_MARKER in c.source for c in nb.cells)
    assert 'MANIFEST_URL = "https://x/y?a=1&b=2"' in notebook.param_cell_text("https://x/y?a=1&b=2")


@pytest.mark.parametrize("gpu", notebook.GPU_TYPES)
def test_committed_notebook_is_current(tmp_path, gpu):
    name = notebook.notebook_name(gpu)
    notebook.write_notebook(tmp_path / name, gpu)
    data = json.loads((tmp_path / name).read_text("utf-8"))
    assert data["metadata"]["colab"]["gpuType"] == gpu
    committed = Path(__file__).parents[1] / "notebooks" / name
    assert json.loads(committed.read_text("utf-8")) == data, "run `gpu-bridge colab notebooks`"
