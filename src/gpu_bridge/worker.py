"""Executes queued jobs: one at a time per backend, in the single process that holds the worker lock."""

from __future__ import annotations

import shutil
import threading
import time

from .artifacts import public
from .backends.base import public_gpu
from .bridge import Bridge
from .context import RunContext
from .errors import BridgeError, error_dict

STOP_MESSAGES = {
    "CANCELLED": "Cancelled by the client",
    "TIMEOUT": "The job exceeded its time limit",
    "RUNTIME_LOST": "The bridge shut down while the job was running",
}


class Worker:
    def __init__(self, bridge: Bridge, poll_seconds: float = 0.5):
        self.bridge, self.poll = bridge, poll_seconds
        self.stopping = threading.Event()
        self.last_active = time.monotonic()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ lifecycle
    def start(self, wait_seconds: float = 0) -> bool:
        """Returns False when another process already executes jobs."""
        deadline = time.monotonic() + wait_seconds
        while not self.bridge.worker_lock.acquire():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.25)
        self._reconcile()
        for backend in self.bridge.backends.values():
            self._threads.append(threading.Thread(target=self._loop, args=(backend.id,), name=f"jobs-{backend.id}"))
        self._threads.append(threading.Thread(target=self._housekeeping, name="housekeeping"))
        for t in self._threads:
            t.start()
        return True

    def stop(self) -> None:
        """Stops running jobs (they end as RUNTIME_LOST; queued ones wait for the next worker)."""
        self.stopping.set()
        for t in self._threads:
            t.join()
        self._threads = []
        for w in self.bridge.workloads.values():
            w.close()
        self.bridge.worker_lock.release()

    def idle_seconds(self) -> float:
        if self.bridge.store.has_active():
            self.last_active = time.monotonic()
        return time.monotonic() - self.last_active

    def _reconcile(self) -> None:
        """We hold the lock, so jobs still marked running belong to a process that died."""
        for job in self.bridge.store.running():
            try:
                self.bridge.backends[job["backend"]].release_lost(job)
            except Exception as e:
                print(f"Could not stop the remote side of {job['id']}: {type(e).__name__}", flush=True)
            self.bridge.store.finish(job["id"], "failed", error=error_dict(
                "RUNTIME_LOST", "The bridge stopped while the job was running", "Submit it again with a new key."))
        shutil.rmtree(self.bridge.settings.state_dir / "work", ignore_errors=True)

    def _housekeeping(self) -> None:
        while True:
            try:
                self.bridge.artifacts.purge()
                oldest = time.time() - self.bridge.settings.retention_days * 86400
                for log in (self.bridge.settings.state_dir / "logs").glob("job-*"):
                    if log.stat().st_mtime < oldest:
                        log.unlink()
            except Exception as e:
                print(f"Clean-up failed: {e}", flush=True)
            if self.stopping.wait(600):
                return

    def _loop(self, backend_id: str) -> None:
        while not self.stopping.is_set():
            try:
                job = self.bridge.store.claim(backend_id)
                if job:
                    self._execute(job)
                    continue
            except Exception as e:
                print(f"Worker error on {backend_id}: {type(e).__name__}: {e}", flush=True)
            self.stopping.wait(self.poll)

    # ------------------------------------------------------------------ one job
    def _supervise(self, job: dict, ctx: RunContext, done: threading.Event) -> None:
        deadline = time.monotonic() + job["request"]["timeout_minutes"] * 60
        while not done.wait(self.poll):
            if self.stopping.is_set():
                ctx.stop("RUNTIME_LOST")
            elif time.monotonic() > deadline:
                ctx.stop("TIMEOUT")
            elif (self.bridge.store.job(job["id"]) or {}).get("cancel_requested"):
                ctx.stop("CANCELLED")

    def _execute(self, job: dict) -> None:
        store, job_id, request = self.bridge.store, job["id"], job["request"]
        work = self.bridge.settings.state_dir / "work" / job_id
        out_dir, in_dir = work / "out", work / "in"
        logs = self.bridge.settings.state_dir / "logs"
        for d in (out_dir, in_dir, logs):
            d.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        done = threading.Event()

        def progress(stage=None, gpu=None, runtime_id=None):
            store.progress(job_id, stage, public_gpu(gpu), runtime_id)

        def artifact(artifact_id):
            return self.bridge.artifacts.get(artifact_id, job["client"]), self.bridge.artifacts.path(artifact_id)

        with open(logs / f"{job_id}.log", "w", encoding="utf-8") as log_file:
            ctx = RunContext(lambda msg: print(msg, file=log_file, flush=True), progress)
            supervisor = threading.Thread(target=self._supervise, args=(job, ctx, done), daemon=True)
            supervisor.start()
            outputs, metrics, error, state = None, {}, None, "failed"
            try:
                workload = self.bridge.workloads[job["workload"]]
                operation, runtime = job["operation"], request["runtime"]
                data = workload.parse(operation, request["input"])
                plan = workload.prepare(operation, data, job["client"], artifact)
                plan.job.update(job_id=job_id, runtime=runtime)
                summary = self.bridge.backends[job["backend"]].execute(workload, plan, work, runtime, ctx)
                progress(stage="finalize")
                files, metrics = workload.collect(operation, data, out_dir, summary)
                outputs = [public(self.bridge.artifacts.add(f.path, job["client"], f.filename, job_id)) for f in files]
                state = "succeeded"
            except BridgeError as e:
                code = ctx.reason or e.code
                if code == "CANCELLED":
                    state = "cancelled"
                ctx.log(f"ERROR [{code}] {e.message}")
                error = error_dict(code, STOP_MESSAGES.get(ctx.reason, e.message) if ctx.reason else e.message, e.hint)
            except Exception as e:
                ctx.log(f"{type(e).__name__}: {e}")
                error = error_dict("INTERNAL", f"Unexpected {type(e).__name__}", "See the job log.")
            finally:
                done.set()
                supervisor.join()
            metrics = {**metrics, "runtimeSeconds": round(time.monotonic() - t0, 2)}
            store.finish(job_id, state, outputs=outputs, metrics=metrics, error=error)
        for name in ("worker.log", "colab.png"):  # for diagnosis; kept as long as artifacts
            if (out_dir / "logs" / name).is_file():
                shutil.move(out_dir / "logs" / name, logs / f"{job_id}.{name}")
        shutil.rmtree(work, ignore_errors=True)
        self.last_active = time.monotonic()
