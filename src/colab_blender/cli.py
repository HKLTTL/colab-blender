"""`cb` — colab-blender command line.

Human-readable progress goes to stderr; with --json the final machine-readable result is
the only thing printed to stdout (stable shape, see docs/WORKFLOW.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import jobspec
from .config import DEFAULT_PROFILE, Config, add_profile, list_profiles
from .jobs import EXIT_INFRA, EXIT_INVALID, EXIT_OK, CBError, JobRecord, build_result, exit_code_for

REPO_ROOT = Path(__file__).resolve().parents[2]


def _logger(verbose: bool):
    def log(msg: str, verbose: bool = False):
        """verbose=True marks noisy lines that only show with -v."""
        if verbose and not verbose_flag:
            return
        print(msg, file=sys.stderr, flush=True)

    verbose_flag = verbose
    return log


def _emit(obj: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
        return
    state = obj.get("state")
    print(f"\n{obj.get('job_id')}: {state}", file=sys.stderr)
    if obj.get("error"):
        e = obj["error"]
        print(f"  error [{e.get('code')}]: {e.get('message')}", file=sys.stderr)
        if e.get("hint"):
            print(f"  hint: {e['hint']}", file=sys.stderr)
    if obj.get("out_dir"):
        print(f"  outputs: {obj['out_dir']}", file=sys.stderr)
    if obj.get("report_md"):
        print(f"  report:  {obj['report_md']}", file=sys.stderr)
    for c in obj.get("checks") or []:
        if c["status"] != "pass":
            print(f"  {c['status']:4}  {c['id']}: {c['detail']}", file=sys.stderr)


# ----------------------------------------------------------------------------- commands

def cmd_init(a, cfg):
    env = Path.cwd() / ".env"
    if env.exists():
        print(".env already exists", file=sys.stderr)
    else:
        src = REPO_ROOT / ".env.example"
        if src.exists():
            shutil.copy(src, env)
        else:
            from importlib.resources import files
            env.write_text(files("colab_blender").joinpath("templates/env.example").read_text("utf-8"), "utf-8")
        print(f"Wrote {env}", file=sys.stderr)
    (Path.cwd() / "secrets").mkdir(exist_ok=True)
    print("Next: fill in GCS_BUCKET / GOOGLE_APPLICATION_CREDENTIALS (docs/SETUP.md), then `cb login` and "
          "`cb doctor --colab`.", file=sys.stderr)
    return EXIT_OK


def cmd_doctor(a, cfg):
    checks = []

    def add(name, ok, detail="", hint=""):
        checks.append({"check": name, "ok": ok, "detail": detail, "hint": hint})

    add("config file", cfg.source is not None, cfg.source or "no .env found", "Run `cb init`.")
    add("profile", True, cfg.profile)
    add("GCS_BUCKET", bool(cfg.gcs_bucket), cfg.gcs_bucket)
    add("credentials file", bool(cfg.credentials) and os.path.isfile(cfg.credentials), cfg.credentials,
        "Create a service-account key (docs/SETUP.md).")
    if cfg.gcs_bucket and cfg.credentials and os.path.isfile(cfg.credentials):
        try:
            from .storage import Storage
            Storage(cfg).self_test()
            add("GCS read/write/sign", True, f"gs://{cfg.gcs_bucket}/{cfg.gcs_prefix}")
        except Exception as e:
            add("GCS read/write/sign", False, str(e)[:300],
                "The service account needs roles/storage.objectAdmin on the bucket.")
    add("Chrome/Edge", bool(cfg.chrome_path), cfg.chrome_path or "not found", "Set CHROME_PATH.")
    add("Colab notebook URL", bool(cfg.colab_notebook_url), cfg.colab_notebook_url)
    add("Chrome profile", Path(cfg.chrome_profile_dir).exists(), cfg.chrome_profile_dir, f"Run `{cfg.login_cmd}`.")
    try:
        from .backends.local import find_blender
        add("local Blender (optional)", True, find_blender(cfg))
    except CBError as e:
        add("local Blender (optional)", True, f"not found ({e.hint})")
    if a.colab:
        from .browser import ColabSession
        try:
            with ColabSession(cfg, lambda m, **k: None) as cs:
                cs.open_notebook(a.gpu)
                acc = cs.check_accelerator()
            add("Colab signed in + notebook loads", True, f"runtime metadata {acc}")
        except CBError as e:
            add("Colab signed in + notebook loads", False, e.message, e.hint)
    ok = all(c["ok"] for c in checks)
    if a.json:
        print(json.dumps({"ok": ok, "checks": checks}, indent=2))
    else:
        for c in checks:
            mark = "OK  " if c["ok"] else "FAIL"
            print(f"[{mark}] {c['check']}: {c['detail']}" + (f"\n       -> {c['hint']}" if not c["ok"] and c["hint"] else ""),
                  file=sys.stderr)
    return EXIT_OK if ok else EXIT_INFRA


def cmd_login(a, cfg):
    from .browser import login
    login(cfg)
    return EXIT_OK


def cmd_profile(a, cfg):
    if a.action == "add":
        if not a.name:
            raise CBError("CONFIG", "Profile name missing", "cb profile add NAME")
        path = add_profile(a.name)
        cfg = Config.load(a.name)
        if a.json:
            print(json.dumps({"profile": a.name, "file": str(path), "login": cfg.login_cmd}, indent=2))
        else:
            print(f"Wrote {path}\nNext: `{cfg.login_cmd}` to sign in to this profile's Google account.", file=sys.stderr)
        return EXIT_OK
    rows = []
    for name in (DEFAULT_PROFILE, *list_profiles()):
        try:
            c = Config.load(name)
            rows.append({"profile": name, "active": name == cfg.profile, "bucket": c.gcs_bucket,
                         "chrome_profile_dir": c.chrome_profile_dir, "port": c.chrome_debug_port,
                         "login_done": Path(c.chrome_profile_dir).exists()})
        except CBError as e:
            rows.append({"profile": name, "active": False, "error": e.message})
    if a.json:
        print(json.dumps({"profiles": rows}, indent=2))
    else:
        for r in rows:
            detail = r.get("error") or (f"port {r['port']}  {r['chrome_profile_dir']}"
                                        + ("" if r["login_done"] else "  (not signed in yet)"))
            print(f"{'*' if r['active'] else ' '} {r['profile']:16} {detail}")
    return EXIT_OK


def cmd_new(a, cfg):
    d = Path(a.dir or a.name)
    d.mkdir(parents=True, exist_ok=True)
    job = d / "job.yaml"
    if job.exists() and not a.force:
        raise CBError("INVALID_JOB", f"{job} exists", "Use --force to overwrite.")
    job.write_text(jobspec.scaffold(a.name, a.type), "utf-8")
    created = [str(job)]
    if a.type == "script":
        script = d / f"{a.name}.py"
        if not script.exists():
            script.write_text('"""Build script: create mesh objects in metres, Z up, floor at Z=0.\n'
                              'Globals: PARAMS, ASSET_NAME, cbkit. See docs/AUTHORING.md."""\n\n'
                              'mat = cbkit.pbr("body", color="#8899aa", roughness=0.4)\n'
                              'body = cbkit.box("body", size=(0.4, 0.4, 0.4), location=(0, 0, 0.2), material=mat)\n'
                              'cbkit.bevel(body, width=0.01)\n', "utf-8")
            created.append(str(script))
    print(json.dumps({"created": created}) if a.json else "\n".join(created))
    return EXIT_OK


def _load(path):
    try:
        spec, base = jobspec.load(path)
        return spec, base
    except FileNotFoundError as e:
        raise CBError("INVALID_JOB", str(e)) from e
    except Exception as e:
        raise CBError("INVALID_JOB", f"{path}: {e}", "Fix job.yaml (see docs/JOB_SPEC.md).") from e


def cmd_validate(a, cfg):
    spec, base = _load(a.job)
    try:
        job, inputs = jobspec.resolve(spec, base)
    except FileNotFoundError as e:
        raise CBError("INVALID_JOB", str(e)) from e
    print(json.dumps({"valid": True, "job": job, "inputs": inputs}, indent=2))
    return EXIT_OK


def cmd_run(a, cfg):
    spec, base = _load(a.job)
    if a.backend:
        spec.runtime.backend = a.backend
    if a.gpu:
        spec.runtime.gpu = a.gpu
    if a.detach:
        return _detach(a, cfg)
    try:
        job, inputs = jobspec.resolve(spec, base, job_id=a.job_id)
    except FileNotFoundError as e:
        raise CBError("INVALID_JOB", str(e)) from e
    log = _logger(a.verbose)
    out_dir = os.path.abspath(os.path.join(a.out or cfg.output_dir, job["job_id"]))
    rec = JobRecord.create(cfg.state_dir, job, spec.runtime.backend, out_dir, os.path.abspath(a.job),
                           cfg.profile)
    log(f"Job {job['job_id']} ({spec.runtime.backend}, preset {spec.preset}, source {spec.source.type})")
    try:
        if a.print_manifest:
            from .backends.colab import prepare
            _, url = prepare(cfg, job, inputs, log)
            rec.update(state="manifest_only", manifest_url=url)
            print(url)
            return EXIT_OK
        if spec.runtime.backend == "local":
            from .backends import local
            local.run(cfg, job, inputs, rec, log)
        else:
            from .backends import colab
            colab.run(cfg, job, inputs, rec, log)
    except CBError as e:
        rec.update(state="failed", error=e.as_dict())
    except KeyboardInterrupt:
        rec.update(state="cancelled", error={"code": "CANCELLED", "message": "interrupted", "hint": ""})
    res = build_result(rec.data)
    _emit(res, a.json)
    return exit_code_for(res["state"], res.get("error"))


def _detach(a, cfg):
    """Re-launch `cb run` in the background; return the job id immediately (for agents/MCP)."""
    spec, base = _load(a.job)
    job_id = a.job_id or jobspec.new_job_id(spec.name)
    cmd = [sys.executable, "-m", "colab_blender.cli", "run", a.job, "--job-id", job_id, "--json",
           "--profile", cfg.profile]
    if a.backend:
        cmd += ["--backend", a.backend]
    if a.gpu:
        cmd += ["--gpu", a.gpu]
    if a.out:
        cmd += ["--out", a.out]
    log_dir = cfg.state_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    with open(log_dir / f"{job_id}.log", "w", encoding="utf-8") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL, cwd=os.getcwd(), **kw)
    # Wait until the child has written its record so `cb status` works right away.
    rec_path = cfg.state_dir / "jobs" / f"{job_id}.json"
    for _ in range(100):
        if rec_path.exists():
            break
        time.sleep(0.1)
    res = {"job_id": job_id, "state": "submitted", "detached": True, "cli_log": str(log_dir / f"{job_id}.log")}
    print(json.dumps(res, indent=2) if a.json else f"{job_id} submitted (follow with: cb status {job_id} --wait)")
    return EXIT_OK


def _refresh(cfg, rec: JobRecord):
    if rec.data.get("backend") == "colab" and rec.data.get("state") not in ("succeeded", "failed", "cancelled"):
        try:
            from .backends.colab import fetch
            status = fetch(cfg, rec, lambda m, **k: None)
            if status and rec.data.get("state") not in ("succeeded", "failed", "cancelled"):
                rec.data["worker"] = {k: status.get(k) for k in ("state", "stage", "heartbeat", "gpu")}
        except Exception:
            pass


def cmd_status(a, cfg):
    rec = JobRecord(cfg.state_dir, a.job_id)
    if not rec.path.exists():
        raise CBError("INVALID_JOB", f"Unknown job {a.job_id}", "See `cb list`.")
    while True:
        rec = JobRecord(cfg.state_dir, a.job_id)
        _refresh(cfg, rec)
        res = build_result(rec.data)
        res["stage"] = rec.data.get("stage")
        res["worker"] = rec.data.get("worker")
        if not a.wait or res["state"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(10)
    _emit(res, a.json) if (a.json or res["state"] in ("succeeded", "failed", "cancelled")) else \
        print(f"{a.job_id}: {res['state']} (stage: {res.get('stage')})", file=sys.stderr)
    return exit_code_for(res["state"], res.get("error")) if res["state"] in ("succeeded", "failed", "cancelled") else EXIT_OK


def cmd_logs(a, cfg):
    rec = JobRecord(cfg.state_dir, a.job_id)
    local_log = os.path.join(rec.data.get("out_dir", ""), "logs", "worker.log")
    if os.path.exists(local_log):
        print(Path(local_log).read_text("utf-8", errors="replace")[-a.tail_chars:])
        return EXIT_OK
    if rec.data.get("backend") == "colab":
        from .storage import Storage
        text = Storage(cfg).read_text(a.job_id, "out/log.txt")
        print((text or "(no log uploaded yet)")[-a.tail_chars:])
        return EXIT_OK
    cli_log = cfg.state_dir / "logs" / f"{a.job_id}.log"
    print(cli_log.read_text("utf-8", errors="replace")[-a.tail_chars:] if cli_log.exists() else "(no log)")
    return EXIT_OK


def cmd_fetch(a, cfg):
    rec = JobRecord(cfg.state_dir, a.job_id)
    from .backends.colab import fetch
    fetch(cfg, rec, _logger(True))
    res = build_result(rec.data)
    _emit(res, a.json)
    return exit_code_for(res["state"], res.get("error"))


def cmd_list(a, cfg):
    rows = JobRecord.all(cfg.state_dir)[: a.limit]
    if a.json:
        print(json.dumps([{k: r.get(k) for k in ("job_id", "name", "backend", "profile", "gpu_requested", "state",
                                                "created_at", "out_dir")}
                          for r in rows], indent=2))
    else:
        for r in rows:
            print(f"{r.get('created_at', ''):25} {r.get('state', ''):10} {r.get('backend', ''):6} "
                  f"{r.get('profile', DEFAULT_PROFILE):10} {r['job_id']}")
    return EXIT_OK


def cmd_cancel(a, cfg):
    rec = JobRecord(cfg.state_dir, a.job_id)
    if rec.data.get("backend") == "colab":
        from .backends.colab import cancel
        cancel(cfg, a.job_id)
        print(f"Cancel requested for {a.job_id}; the worker stops within ~15 s.", file=sys.stderr)
    else:
        print("Local jobs: stop the `cb run` process (Ctrl+C).", file=sys.stderr)
    return EXIT_OK


def cmd_clean(a, cfg):
    from .storage import Storage
    if a.job_id:
        by_profile = {cfg.profile: [a.job_id]}
    else:  # each job's files live in the bucket of the profile that ran it
        by_profile = {}
        for r in JobRecord.all(cfg.state_dir):
            name = r.get("profile", DEFAULT_PROFILE)
            if r.get("backend") == "colab" and r.get("state") in ("succeeded", "failed", "cancelled") \
                    and a.profile in (None, name):
                by_profile.setdefault(name, []).append(r["job_id"])
    n = jobs = 0
    failed = False
    for name, ids in by_profile.items():
        try:
            st = Storage(cfg if name == cfg.profile else Config.load(name))
            n += sum(st.delete_job(j) for j in ids)
            jobs += len(ids)
        except Exception as e:
            failed = True
            print(f"Could not clean {len(ids)} job(s) of profile '{name}': {e}", file=sys.stderr)
    print(f"Deleted {n} GCS object(s) for {jobs} job(s)", file=sys.stderr)
    return EXIT_INFRA if failed else EXIT_OK


def cmd_notebook(a, cfg):
    from .notebook import write_notebook, write_notebooks
    if a.out:
        write_notebook(a.out, a.gpu)
        print(a.out)
    else:
        print("\n".join(write_notebooks(str(REPO_ROOT / "notebooks"))))
    return EXIT_OK


def cmd_presets(a, cfg):
    print(json.dumps(jobspec.PRESETS, indent=2))
    return EXIT_OK


# ----------------------------------------------------------------------------- parser

def build_parser():
    p = argparse.ArgumentParser(prog="cb", description="Headless Blender on Google Colab GPUs -> production 3D assets")
    sub = p.add_subparsers(dest="cmd", required=True)

    def sp(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        s.add_argument("--json", action="store_true", help="machine-readable output on stdout")
        s.add_argument("--profile", help="account profile (see `cb profile list`); default: the plain .env")
        return s

    sp("init", cmd_init, "create .env from the template")
    s = sp("doctor", cmd_doctor, "check configuration, GCS access, Chrome and (with --colab) Colab sign-in")
    s.add_argument("--colab", action="store_true", help="also open Colab and verify sign-in")
    s.add_argument("--gpu", choices=jobspec.GPU_TYPES, default="T4", help="with --colab: which GPU's notebook to open")
    s = sp("profile", cmd_profile, "list account profiles, or add one")
    s.add_argument("action", choices=["list", "add"], nargs="?", default="list")
    s.add_argument("name", nargs="?")
    sp("login", cmd_login, "open Chrome on the colab-blender profile to sign in to Google once")
    s = sp("new", cmd_new, "scaffold a job directory")
    s.add_argument("name")
    s.add_argument("--type", choices=["script", "import", "generate"], default="script")
    s.add_argument("--dir")
    s.add_argument("--force", action="store_true")
    s = sp("validate", cmd_validate, "validate job.yaml and print the resolved job")
    s.add_argument("job")
    s = sp("run", cmd_run, "run a job and download the results")
    s.add_argument("job")
    s.add_argument("--backend", choices=["colab", "local"])
    s.add_argument("--gpu", choices=jobspec.GPU_CHOICES, help="override runtime.gpu (all but T4 need a paid Colab plan)")
    s.add_argument("--out", help="output root (default OUTPUT_DIR)")
    s.add_argument("--detach", action="store_true", help="run in the background, return the job id")
    s.add_argument("--job-id", help=argparse.SUPPRESS)
    s.add_argument("--print-manifest", action="store_true", help="upload inputs and print the manifest URL only")
    s.add_argument("-v", "--verbose", action="store_true", help="stream full worker output")
    s = sp("status", cmd_status, "show job state (syncs from Colab)")
    s.add_argument("job_id")
    s.add_argument("--wait", action="store_true", help="block until the job finishes")
    s = sp("logs", cmd_logs, "print the worker log")
    s.add_argument("job_id")
    s.add_argument("--tail-chars", type=int, default=20000)
    s = sp("fetch", cmd_fetch, "download outputs of a finished Colab job")
    s.add_argument("job_id")
    s = sp("list", cmd_list, "list recent jobs")
    s.add_argument("--limit", type=int, default=20)
    s = sp("cancel", cmd_cancel, "cancel a running Colab job")
    s.add_argument("job_id")
    s = sp("clean", cmd_clean, "delete finished jobs' files from GCS")
    s.add_argument("job_id", nargs="?")
    s = sp("notebook", cmd_notebook, "regenerate the runner notebooks (one per GPU type)")
    s.add_argument("--out", help="write a single notebook here instead")
    s.add_argument("--gpu", choices=jobspec.GPU_TYPES, default="T4", help="GPU type for --out")
    sp("presets", cmd_presets, "print the quality presets")
    return p


def _config_for(a) -> Config:
    """Commands on an existing job use the profile that ran it, unless --profile says otherwise."""
    if a.fn is cmd_profile:
        return Config.load(a.profile or DEFAULT_PROFILE if a.action == "add" else a.profile)
    cfg = Config.load(a.profile)
    if a.profile is None and a.fn in (cmd_status, cmd_logs, cmd_fetch, cmd_cancel, cmd_clean) and a.job_id:
        rec = JobRecord(cfg.state_dir, a.job_id)
        if rec.path.exists() and rec.data.get("profile", DEFAULT_PROFILE) != cfg.profile:
            cfg = Config.load(rec.data.get("profile", DEFAULT_PROFILE))
    return cfg


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a, _config_for(a))
    except CBError as e:
        if getattr(a, "json", False):
            print(json.dumps({"error": e.as_dict()}, indent=2))
        else:
            print(f"error [{e.code}]: {e.message}" + (f"\nhint: {e.hint}" if e.hint else ""), file=sys.stderr)
        return EXIT_INVALID if e.code == "INVALID_JOB" else EXIT_INFRA


if __name__ == "__main__":
    sys.exit(main())
