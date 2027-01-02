"""`gpu-bridge`: submit jobs, run the service, and manage it.

Progress goes to stderr; with --json the result is the only thing on stdout.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from importlib.resources import files
from pathlib import Path

from . import backends, workloads
from .bridge import Bridge
from .clients import OPERATOR, Client, ClientRegistry
from .errors import EXIT_INFRA, EXIT_OK, BridgeError, error_dict, exit_code
from .local_client import FINAL, LocalClient
from .settings import Settings
from .worker import Worker

EXIT_IDLE = 10  # lets a wrapper power off a VM only when it was really idle
TEMPLATES = {f"{w.id}/{name}": make for w in workloads.ALL for name, make in w.templates.items()}


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _show_job(job: dict, as_json: bool) -> int:
    """Print a job and return the exit code for its state."""
    if as_json:
        _print(job)
    else:
        _note(f"{job['id']}: {job['state']}" + (f" ({job['stage']})" if job["stage"] else ""))
        if job["error"]:
            _note(f"  error [{job['error']['code']}]: {job['error']['message']}")
            if job["error"]["hint"]:
                _note(f"  hint: {job['error']['hint']}")
        if job["state"] == "succeeded":
            for k, v in (job["metrics"] or {}).items():
                _note(f"  {k}: {v}")
        if job.get("outDir"):
            _note(f"  outputs: {job['outDir']}")
    return exit_code(job["error"]["code"]) if job["error"] else EXIT_OK


# ----------------------------------------------------------------------------- jobs

def _overrides(a) -> dict:
    return {"backend": a.backend, "gpu": a.gpu, "timeoutMinutes": a.timeout_minutes, "profile": a.profile}


def cmd_new(a) -> int:
    target = Path(a.dir or a.name)
    created = {target / name: text for name, text in TEMPLATES[a.template](a.name).items()}
    existing = [p for p in created if p.exists()]
    if existing:
        raise BridgeError("INVALID_INPUT", f"{existing[0]} already exists")
    target.mkdir(parents=True, exist_ok=True)
    for path, text in created.items():
        path.write_text(text, "utf-8")
        print(path)
    return EXIT_OK


def cmd_validate(a) -> int:
    client = LocalClient()
    _print(client.validate(client.request(a.job_file, **_overrides(a))))
    return EXIT_OK


def cmd_run(a) -> int:
    client = LocalClient()
    job = client.submit(client.request(a.job_file, **_overrides(a)))
    if a.detach:
        return _show_job(job, a.json)
    _note(f"{job['id']} queued on {job['backend']}")

    def on_change(j):
        if j["state"] == "running":
            _note(f"  {j['stage']}" + (f"  ({j['gpu']['name']})" if j["gpu"] else ""))

    try:
        job = client.job(job["id"], float("inf"), on_change)
    except KeyboardInterrupt:
        _note("Cancelling… (press Ctrl+C again to stop waiting)")
        client.cancel(job["id"])
        job = client.job(job["id"], 150)
    if job["state"] == "succeeded":
        job = client.save(job["id"], a.out)
    elif job["state"] == "failed":
        _note(f"Log: gpu-bridge log {job['id']}")
    return _show_job(job, a.json)


def cmd_job(a) -> int:
    job = LocalClient().job(a.job_id, float("inf") if a.wait else 0)
    return _show_job(job, a.json)


def cmd_log(a) -> int:
    print(LocalClient().log(a.job_id, a.tail_chars))
    return EXIT_OK


def cmd_list(a) -> int:
    jobs = LocalClient().jobs(a.limit)
    if a.json:
        _print(jobs)
    for j in [] if a.json else jobs:
        print(f"{j['createdAt'][:19]}  {j['state']:9}  {j['backend']:6}  {j['workload'] + '/' + j['operation']:22}  "
              f"{j['id']}  {j['client']}{'  ' + j['errorCode'] if j['errorCode'] else ''}")
    return EXIT_OK


def cmd_cancel(a) -> int:
    job = LocalClient().cancel(a.job_id)
    _note(f"{job['id']}: {job['state']}" + ("" if job["state"] in FINAL else ", cancellation requested"))
    return EXIT_OK


def cmd_save(a) -> int:
    return _show_job(LocalClient().save(a.job_id, a.out), a.json)


def cmd_upload(a) -> int:
    _print(LocalClient().upload(a.path))
    return EXIT_OK


# ----------------------------------------------------------------------------- service

def _watch_idle(worker: Worker, minutes: float, stop: threading.Event) -> bool:
    """Blocks until `stop` is set (False) or nothing ran for `minutes` (True)."""
    while not stop.wait(5):
        if minutes and worker.idle_seconds() > minutes * 60:
            return True
    return False


def cmd_serve(a) -> int:
    import uvicorn

    from .api import create_app

    settings = Settings.load()
    loopback = a.host in ("127.0.0.1", "::1", "localhost")
    if bool(a.tls_cert) != bool(a.tls_key):
        raise BridgeError("CONFIG", "--tls-cert and --tls-key go together")
    if not loopback and not a.tls_cert:
        raise BridgeError("CONFIG", f"Refusing to serve plain HTTP on {a.host}",
                          "Pass --tls-cert and --tls-key, or keep 127.0.0.1 behind a TLS proxy or tunnel.")
    if not ClientRegistry(settings.clients_file).list():
        raise BridgeError("CONFIG", "No API clients yet", "Create one: gpu-bridge client add NAME")
    worker = Worker(Bridge(settings))
    server = uvicorn.Server(uvicorn.Config(create_app(worker.bridge, worker), host=a.host, port=a.port,
                                           ssl_certfile=a.tls_cert, ssl_keyfile=a.tls_key, server_header=False))
    idle = threading.Event()
    stop = threading.Event()

    def watch():
        if _watch_idle(worker, a.idle_exit_minutes, stop):
            idle.set()
            server.should_exit = True

    threading.Thread(target=watch, daemon=True).start()
    server.run()
    stop.set()
    return EXIT_IDLE if idle.is_set() else EXIT_OK


def cmd_worker(a) -> int:
    worker = Worker(Bridge(Settings.load()))
    if not worker.start(wait_seconds=5):
        _note("Another GPU Bridge process is already executing jobs.")
        return EXIT_OK
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    idle = _watch_idle(worker, a.idle_exit_minutes, stop)
    worker.stop()
    return EXIT_IDLE if idle else EXIT_OK


def cmd_mcp(a) -> int:
    from .mcp_server import main as serve_mcp

    serve_mcp()
    return EXIT_OK


# ----------------------------------------------------------------------------- management

def cmd_init(a) -> int:
    env = Path.cwd() / ".env"
    if env.exists():
        _note(f"{env} already exists")
    else:
        env.write_text(files("gpu_bridge").joinpath("templates/env.example").read_text("utf-8"), "utf-8")
        _note(f"Wrote {env}")
    (Path.cwd() / "secrets").mkdir(exist_ok=True)
    _note("Next: `gpu-bridge doctor`. For Colab, follow docs/COLAB.md.")
    return EXIT_OK


def cmd_doctor(a) -> int:
    settings = Settings.load()
    bridge = Bridge(settings)
    plugins = {**bridge.backends, **bridge.workloads}
    ids = a.ids or list(plugins)
    unknown = [i for i in ids if i not in plugins]
    if unknown:
        raise BridgeError("CONFIG", f"Unknown: {', '.join(unknown)}", f"Known: {', '.join(plugins)}.")
    rows = [(i, c) for i in ids for c in plugins[i].checks()]
    ok = all(c.ok for _, c in rows)
    if a.json:
        _print({"ok": ok, "config": str(settings.source or ""), "checks": [
            {"plugin": i, "check": c.name, "ok": c.ok, "detail": c.detail, "hint": c.hint} for i, c in rows]})
    else:
        _note(f"Config: {settings.source or 'no .env found; run `gpu-bridge init`'}")
        for i, c in rows:
            _note(f"[{'OK  ' if c.ok else 'FAIL'}] {i}: {c.name}: {c.detail}"
                  + (f"\n       -> {c.hint}" if c.hint and not c.ok else ""))
    return EXIT_OK if ok else EXIT_INFRA


def cmd_health(a) -> int:
    _print(Bridge(Settings.load()).health(OPERATOR))
    return EXIT_OK


def cmd_capabilities(a) -> int:
    _print(Bridge(Settings.load()).capabilities(OPERATOR))
    return EXIT_OK


def cmd_setup(a) -> int:
    Bridge(Settings.load()).workloads[a.workload].install()
    return EXIT_OK


def cmd_client(a) -> int:
    registry = ClientRegistry(Settings.load().clients_file)
    if a.action == "list":
        for c in registry.list():
            print(f"{c.id:24} backends={','.join(c.backends)}  workloads={','.join(c.workloads)}")
        return EXIT_OK
    if not a.name:
        raise BridgeError("CONFIG", "Client name missing")
    if a.action == "remove":
        registry.remove(a.name)
        return EXIT_OK
    token = registry.add(Client(a.name, tuple(a.backend or ["local"]), tuple(a.workload or workloads.IDS)))
    _note("Token (shown only once; give it to the client as its bearer token):")
    print(token)
    return EXIT_OK


# ----------------------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-bridge", description="Run GPU workloads on local or Colab GPUs")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    def sp(name, fn, help_, as_json=False):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        if as_json:
            s.add_argument("--json", action="store_true", help="machine-readable output on stdout")
        return s

    def job_file(s):
        s.add_argument("job_file", help="YAML job request (docs/WORKFLOW.md)")
        s.add_argument("--backend", choices=backends.IDS)
        s.add_argument("--gpu", help="GPU type, where the backend offers a choice (Colab: all but T4 cost money)")
        s.add_argument("--timeout-minutes", type=int)
        s.add_argument("--profile", help="Colab account profile")

    s = sp("new", cmd_new, "create a job file from a template")
    s.add_argument("name")
    s.add_argument("template", choices=TEMPLATES, metavar="template", help=", ".join(TEMPLATES))
    s.add_argument("--dir", help="folder (default: ./NAME)")
    s = sp("validate", cmd_validate, "check a job file and print the resolved input")
    job_file(s)
    s = sp("run", cmd_run, "run a job file and save the outputs", as_json=True)
    job_file(s)
    s.add_argument("--out", help="folder for the outputs (default: GPU_BRIDGE_OUTPUT_DIR/<job id>)")
    s.add_argument("--detach", action="store_true", help="only queue the job; follow it with `gpu-bridge job ID --wait`")
    s = sp("job", cmd_job, "show a job", as_json=True)
    s.add_argument("job_id")
    s.add_argument("--wait", action="store_true", help="block until the job ends")
    s = sp("log", cmd_log, "print a job's log")
    s.add_argument("job_id")
    s.add_argument("--tail-chars", type=int, default=20000)
    s = sp("list", cmd_list, "list recent jobs", as_json=True)
    s.add_argument("--limit", type=int, default=20)
    s = sp("cancel", cmd_cancel, "cancel a job")
    s.add_argument("job_id")
    s = sp("save", cmd_save, "copy a job's outputs to a folder", as_json=True)
    s.add_argument("job_id")
    s.add_argument("--out", help="default: GPU_BRIDGE_OUTPUT_DIR/<job id>")
    s = sp("upload", cmd_upload, "register a file for an input that takes an artifactId")
    s.add_argument("path")

    s = sp("serve", cmd_serve, "serve the REST API and execute jobs")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8750)
    s.add_argument("--tls-cert")
    s.add_argument("--tls-key")
    s.add_argument("--idle-exit-minutes", type=float, default=0, help=f"exit with code {EXIT_IDLE} when idle this long")
    s = sp("worker", cmd_worker, "execute jobs without the REST API (`run` and MCP start this by themselves)")
    s.add_argument("--idle-exit-minutes", type=float, default=0)
    sp("mcp", cmd_mcp, "serve MCP over stdio, for coding agents")

    sp("init", cmd_init, "create .env from the template")
    s = sp("doctor", cmd_doctor, "check backends and workloads, including voice profiles", as_json=True)
    s.add_argument("ids", nargs="*", metavar="ID", help=f"only these: {', '.join((*backends.IDS, *workloads.IDS))}")
    sp("health", cmd_health, "what is ready, and why not")
    sp("capabilities", cmd_capabilities, "backends, workloads and input schemas")
    s = sp("setup", cmd_setup, "install a workload on this host")
    s.add_argument("workload", choices=workloads.IDS)
    s = sp("client", cmd_client, "manage API clients")
    s.add_argument("action", choices=["add", "list", "remove"])
    s.add_argument("name", nargs="?")
    s.add_argument("--backend", action="append", choices=backends.IDS, help="repeatable; default: local")
    s.add_argument("--workload", action="append", choices=workloads.IDS, help="repeatable; default: all")

    for b in backends.ALL:
        if b.add_commands:
            group = sub.add_parser(b.id, help=f"commands of the {b.id} backend")
            b.add_commands(group.add_subparsers(dest="subcommand", required=True, metavar="COMMAND"))
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except BridgeError as e:
        if getattr(a, "json", False):
            _print({"error": error_dict(e.code, e.message, e.hint)})
        else:
            _note(f"error [{e.code}]: {e.message}" + (f"\nhint: {e.hint}" if e.hint else ""))
        return exit_code(e.code)
