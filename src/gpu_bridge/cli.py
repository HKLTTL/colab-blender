"""`gpu-bridge` command line: run the service and manage its clients and voices."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading

from colab_blender.jobs import CBError
from colab_blender.worker.gpt_sovits import setup

from .bridge import Bridge
from .clients import BACKENDS, OPERATOR, WORKLOADS, Client, ClientRegistry
from .errors import BridgeError
from .settings import Settings
from .voices import Voices
from .worker import Worker

EXIT_IDLE = 10  # lets a wrapper power off a VM only when it was really idle


def _watch_idle(worker: Worker, minutes: float, stop: threading.Event) -> bool:
    """Blocks until `stop` is set (False) or nothing ran for `minutes` (True)."""
    while not stop.wait(5):
        if minutes and worker.idle_seconds() > minutes * 60:
            return True
    return False


def cmd_serve(a, settings: Settings) -> int:
    import uvicorn

    from .api import create_app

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
    return EXIT_IDLE if idle.is_set() else 0


def cmd_worker(a, settings: Settings) -> int:
    worker = Worker(Bridge(settings))
    if not worker.start(wait_seconds=5):
        print("Another GPU Bridge process is already executing jobs.", file=sys.stderr)
        return 0
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    idle = _watch_idle(worker, a.idle_exit_minutes, stop)
    worker.stop()
    return EXIT_IDLE if idle else 0


def cmd_health(a, settings: Settings) -> int:
    print(json.dumps(Bridge(settings).health(OPERATOR), indent=2))
    return 0


def cmd_capabilities(a, settings: Settings) -> int:
    print(json.dumps(Bridge(settings).capabilities(OPERATOR), indent=2))
    return 0


def cmd_client(a, settings: Settings) -> int:
    registry = ClientRegistry(settings.clients_file)
    if a.action == "list":
        for c in registry.list():
            print(f"{c.id:24} backends={','.join(c.backends)}  workloads={','.join(c.workloads)}")
        return 0
    if not a.name:
        raise BridgeError("CONFIG", "Client name missing")
    if a.action == "remove":
        registry.remove(a.name)
        return 0
    token = registry.add(Client(a.name, tuple(a.backend or ["local"]), tuple(a.workload or WORKLOADS)))
    print("Token (shown only once; give it to the client as its bearer token):", file=sys.stderr)
    print(token)
    return 0


def cmd_voice(a, settings: Settings) -> int:
    voices, failed = Voices(settings.voices_dir), False
    ids = [a.name] if a.name else voices.ids()
    if not ids:
        print(f"No voice profiles in {settings.voices_dir} (see docs/GPU_BRIDGE.md#voice-profiles)", file=sys.stderr)
    for voice_id in ids:
        try:
            p, _ = voices.load(voice_id)
            print(f"[OK  ] {voice_id}: {', '.join(p.languages)}; {p.rights.basis}, {p.rights.holder}")
        except BridgeError as e:
            failed = True
            print(f"[FAIL] {e.message}")
    return 1 if failed else 0


def cmd_setup(a, settings: Settings) -> int:
    try:
        setup.install(str(settings.sovits_home), settings.sovits_device)
    except setup.SetupError as e:
        raise BridgeError("CONFIG", str(e)) from e
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu-bridge", description="Run GPU workloads on local or Colab GPUs")
    sub = p.add_subparsers(dest="cmd", required=True)

    def sp(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        s.add_argument("--profile", help="colab-blender account profile")
        return s

    s = sp("serve", cmd_serve, "serve the REST API and execute jobs")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8750)
    s.add_argument("--tls-cert")
    s.add_argument("--tls-key")
    s.add_argument("--idle-exit-minutes", type=float, default=0, help=f"exit with code {EXIT_IDLE} when idle this long")
    s = sp("worker", cmd_worker, "execute jobs without the REST API (MCP starts this by itself)")
    s.add_argument("--idle-exit-minutes", type=float, default=0)
    sp("health", cmd_health, "what is ready, and why not")
    sp("capabilities", cmd_capabilities, "backends, workloads and input schemas")
    s = sp("client", cmd_client, "manage API clients")
    s.add_argument("action", choices=["add", "list", "remove"])
    s.add_argument("name", nargs="?")
    s.add_argument("--backend", action="append", choices=BACKENDS, help="repeatable; default: local")
    s.add_argument("--workload", action="append", choices=WORKLOADS, help="repeatable; default: all")
    s = sp("voice", cmd_voice, "check voice profiles")
    s.add_argument("action", choices=["check"])
    s.add_argument("name", nargs="?")
    s = sp("setup", cmd_setup, "install a workload on this host")
    s.add_argument("workload", choices=["gpt-sovits"])
    return p


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a, Settings.load(a.profile))
    except CBError as e:
        print(f"error [{e.code}]: {e.message}" + (f"\nhint: {e.hint}" if e.hint else ""), file=sys.stderr)
        return 3
