import json
import typing

import pytest

from gpu_bridge import browser, config, jobspec
from gpu_bridge import job_cli as cli
from gpu_bridge.config import Config
from gpu_bridge.jobs import CBError, JobRecord
from gpu_bridge.remote import run_job

URL = "https://colab.research.google.com/github/o/r/blob/main/notebooks/runner.ipynb"


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("CHROME_PROFILE_DIR", "CHROME_DEBUG_PORT", "GCS_BUCKET", "COLAB_NOTEBOOK_URL", "COLAB_BLENDER_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    path = tmp_path / ".env"
    path.write_text(f"GCS_BUCKET=shared\nCOLAB_NOTEBOOK_URL={URL}\n"
                    f"CHROME_PROFILE_DIR={(tmp_path / 'chrome').as_posix()}\nCHROME_DEBUG_PORT=9333\n")
    monkeypatch.setenv("COLAB_BLENDER_ENV", str(path))
    return tmp_path


def test_profiles_isolate_the_account_and_inherit_the_rest(env):
    config.add_profile("work")
    config.add_profile("other")
    base, work, other = Config.load(), Config.load("work"), Config.load("other")
    assert work.gcs_bucket == "shared" and work.state_dir == base.state_dir
    assert len({c.chrome_profile_dir for c in (base, work, other)}) == 3
    assert len({c.chrome_debug_port for c in (base, work, other)}) == 3
    assert config.list_profiles() == ["other", "work"]


def test_profile_beats_environment_and_env_var_selects_it(env, monkeypatch):
    p = config.add_profile("work")
    p.write_text(p.read_text() + "GCS_BUCKET=work-bucket\n")
    monkeypatch.setenv("GCS_BUCKET", "from-shell")
    monkeypatch.setenv("CHROME_DEBUG_PORT", "1234")
    assert Config.load("work").gcs_bucket == "work-bucket"
    assert Config.load("work").chrome_debug_port == 9334
    monkeypatch.setenv("COLAB_BLENDER_PROFILE", "work")
    assert Config.load().profile == "work"
    assert Config.load("default").gcs_bucket == "from-shell"


@pytest.mark.parametrize("name", ["../x", "default", "example", "Work", ""])
def test_bad_profile_names(env, name):
    with pytest.raises(CBError):
        config.add_profile(name)


def test_unknown_or_incomplete_profile_is_an_error(env):
    with pytest.raises(CBError):
        Config.load("nope")
    (env / ".env.half").write_text("CHROME_DEBUG_PORT=9400\n")
    with pytest.raises(CBError, match="CHROME_PROFILE_DIR"):
        Config.load("half")


def test_existing_job_uses_the_profile_that_ran_it(env):
    config.add_profile("work")
    cfg = Config.load("work")
    JobRecord.create(cfg.state_dir, {"job_id": "j1", "name": "j", "runtime": {"gpu": "G4"}}, "colab", "o", "f", "work")
    parse = cli.build_parser().parse_args
    assert cli._config_for(parse(["status", "j1"])).profile == "work"
    assert cli._config_for(parse(["status", "j1", "--profile", "default"])).profile == "default"
    assert cli._config_for(parse(["list"])).profile == "default"


def test_clean_uses_each_jobs_own_profile(env, monkeypatch):
    config.add_profile("work")
    state = Config.load().state_dir
    for jid, prof in (("a", "default"), ("b", "work")):
        JobRecord.create(state, {"job_id": jid, "name": jid, "runtime": {}}, "colab", "o", "f", prof).update(state="failed")
    seen = []

    class FakeStorage:
        def __init__(self, cfg):
            self.cfg = cfg

        def delete_job(self, jid):
            seen.append((self.cfg.profile, jid))
            return 1

    monkeypatch.setattr("gpu_bridge.storage.Storage", FakeStorage)
    assert cli.main(["clean"]) == 0
    assert sorted(seen) == [("default", "a"), ("work", "b")]


def test_detached_run_forwards_gpu_and_profile(env, monkeypatch, capsys):
    config.add_profile("work")
    job = env / "job.yaml"
    job.write_text("name: g\nsource: {type: generate, prompt: a lamp}\n")
    cmds = []
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd, **kw: cmds.append(cmd))
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    assert cli.main(["run", str(job), "--detach", "--json", "--gpu", "L4", "--profile", "work"]) == 0
    assert "submitted" in json.loads(capsys.readouterr().out)["state"]
    a = cli.build_parser().parse_args(cmds[0][3:])
    assert (a.gpu, a.profile) == ("L4", "work")


def test_port_owned_by_another_browser_is_refused(env, monkeypatch):
    monkeypatch.setattr(browser, "cdp_alive", lambda cfg: True)
    with pytest.raises(CBError, match="belongs to a browser"):
        browser.ensure_chrome(Config.load())


def test_notebook_url_per_gpu():
    cfg = Config(colab_notebook_url=URL)
    assert cfg.notebook_url("T4") == cfg.notebook_url("any") == URL
    assert cfg.notebook_url("G4").endswith("/notebooks/runner-g4.ipynb")
    drive = "https://colab.research.google.com/drive/abc"
    assert Config(colab_notebook_url=drive).notebook_url("G4") == drive


def test_gpu_lists_agree():
    assert typing.get_args(jobspec.Runtime.model_fields["gpu"].annotation) == jobspec.GPU_CHOICES
    assert set(run_job.GPU_NAMES) == set(jobspec.GPU_TYPES)


NAMES = {"T4": "Tesla T4", "L4": "NVIDIA L4", "A100": "NVIDIA A100-SXM4-40GB", "H100": "NVIDIA H100 80GB HBM3",
         "G4": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}


@pytest.mark.parametrize("want", jobspec.GPU_TYPES)
@pytest.mark.parametrize("got", jobspec.GPU_TYPES)
def test_gpu_check(want, got):
    gpu = {"name": NAMES[got]}
    run_job.check_gpu("any", gpu)
    if want == got:
        run_job.check_gpu(want, gpu)
    else:
        with pytest.raises(run_job.JobError) as e:
            run_job.check_gpu(want, gpu)
        assert e.value.code == "GPU_MISMATCH"


def test_no_gpu():
    run_job.check_gpu("none", None, require_gpu=False)
    with pytest.raises(run_job.JobError) as e:
        run_job.check_gpu("T4", None)
    assert e.value.code == "NO_GPU"
