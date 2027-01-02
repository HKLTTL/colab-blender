"""SQLite storage for job and artifact metadata, shared by the API, MCP and worker processes."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .errors import BridgeError

ACTIVE = ("queued", "running")
SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, client TEXT NOT NULL, idem_key TEXT, request_hash TEXT NOT NULL,
  workload TEXT NOT NULL, operation TEXT NOT NULL, backend TEXT NOT NULL,
  request TEXT,                     -- cleared when the job ends: it can contain private text
  state TEXT NOT NULL DEFAULT 'queued', stage TEXT, cancel_requested INTEGER NOT NULL DEFAULT 0,
  runtime_id TEXT, gpu TEXT, metrics TEXT, outputs TEXT, error TEXT,
  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
  UNIQUE (client, idem_key)
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (state, backend, created_at);
CREATE TABLE IF NOT EXISTS artifacts (
  id TEXT PRIMARY KEY, client TEXT NOT NULL, job_id TEXT, filename TEXT NOT NULL, media_type TEXT NOT NULL,
  size INTEGER NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL
);
"""
JSON_COLUMNS = ("request", "gpu", "metrics", "outputs", "error")


def now(offset_days: float = 0) -> str:
    t = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=offset_days)
    return t.isoformat(timespec="milliseconds")


def _job(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in JSON_COLUMNS:
        d[k] = json.loads(d[k]) if d[k] else None
    return d


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self, write: bool = False):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
        finally:
            db.close()

    # ------------------------------------------------------------------ jobs
    def find(self, client: str, idem_key: str, request_hash: str) -> dict | None:
        """The job already submitted with this key, or None. Raises when the payload differs."""
        with self._db() as db:
            return self._find(db, client, idem_key, request_hash)

    @staticmethod
    def _find(db, client, idem_key, request_hash) -> dict | None:
        row = db.execute("SELECT * FROM jobs WHERE client=? AND idem_key=?", (client, idem_key)).fetchone()
        if row and row["request_hash"] != request_hash:
            raise BridgeError("IDEMPOTENCY_CONFLICT", "This idempotencyKey was used with a different request",
                              "Use a new key for a new request.")
        return _job(row)

    def submit(self, job: dict, max_queued: int, max_per_client: int) -> tuple[dict, bool]:
        """Insert a queued job, or return the one with the same key. Returns (job, created)."""
        with self._db(write=True) as db:
            if job["idem_key"]:
                existing = self._find(db, job["client"], job["idem_key"], job["request_hash"])
                if existing:
                    return existing, False
            total, mine = db.execute("SELECT count(*), coalesce(sum(client=?), 0) FROM jobs WHERE state='queued'",
                                     (job["client"],)).fetchone()
            if total >= max_queued or mine >= max_per_client:
                raise BridgeError("QUEUE_FULL", "Too many queued jobs", "Wait for queued jobs to finish.")
            row = {**job, "request": json.dumps(job["request"]), "created_at": now()}
            db.execute(f"INSERT INTO jobs ({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
            return _job(db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()), True

    def job(self, job_id: str) -> dict | None:
        with self._db() as db:
            return _job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def jobs(self, limit: int) -> list[dict]:
        with self._db() as db:
            return [_job(r) for r in db.execute("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]

    def running(self) -> list[dict]:
        with self._db() as db:
            return [_job(r) for r in db.execute("SELECT * FROM jobs WHERE state='running'")]

    def has_active(self) -> bool:
        with self._db() as db:
            return db.execute("SELECT 1 FROM jobs WHERE state IN ('queued','running') LIMIT 1").fetchone() is not None

    def claim(self, backend: str) -> dict | None:
        with self._db(write=True) as db:
            row = db.execute("SELECT id FROM jobs WHERE state='queued' AND backend=? ORDER BY created_at, rowid LIMIT 1",
                             (backend,)).fetchone()
            if not row:
                return None
            db.execute("UPDATE jobs SET state='running', stage='starting', started_at=? WHERE id=?", (now(), row["id"]))
            return _job(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())

    def progress(self, job_id: str, stage: str | None = None, gpu: dict | None = None,
                 runtime_id: str | None = None) -> None:
        with self._db() as db:
            db.execute("UPDATE jobs SET stage=coalesce(?, stage), gpu=coalesce(?, gpu), "
                       "runtime_id=coalesce(?, runtime_id) WHERE id=? AND state='running'",
                       (stage, json.dumps(gpu) if gpu else None, runtime_id, job_id))

    def finish(self, job_id: str, state: str, *, outputs: list | None = None, metrics: dict | None = None,
               error: dict | None = None) -> bool:
        """End an active job. Final states never change afterwards."""
        with self._db() as db:
            return db.execute(
                "UPDATE jobs SET state=?, outputs=?, metrics=?, error=?, finished_at=?, request=NULL "
                "WHERE id=? AND state IN ('queued','running')",
                (state, *(json.dumps(v) if v is not None else None for v in (outputs, metrics, error)),
                 now(), job_id)).rowcount == 1

    def request_cancel(self, job_id: str, error: dict) -> None:
        """Queued jobs end at once; running ones are flagged for the worker."""
        with self._db(write=True) as db:
            db.execute("UPDATE jobs SET state='cancelled', error=?, finished_at=?, request=NULL "
                       "WHERE id=? AND state='queued'", (json.dumps(error), now(), job_id))
            db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=? AND state='running'", (job_id,))

    # ------------------------------------------------------------------ artifacts
    def add_artifact(self, row: dict) -> None:
        with self._db() as db:
            db.execute(f"INSERT INTO artifacts ({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                       tuple(row.values()))

    def artifact(self, artifact_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM artifacts WHERE id=? AND expires_at>?", (artifact_id, now())).fetchone()
            return dict(row) if row else None

    def reuse_artifact(self, client: str, filename: str, sha256: str, expires_at: str) -> dict | None:
        """An identical input that the client already has, with a new expiry date."""
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM artifacts WHERE client=? AND filename=? AND sha256=? AND job_id IS NULL "
                             "AND expires_at>?", (client, filename, sha256, now())).fetchone()
            if row:
                db.execute("UPDATE artifacts SET expires_at=max(expires_at, ?) WHERE id=?", (expires_at, row["id"]))
            return dict(row) if row else None

    def drop_expired(self) -> list[str]:
        with self._db(write=True) as db:
            ids = [r["id"] for r in db.execute("SELECT id FROM artifacts WHERE expires_at<=?", (now(),))]
            db.executemany("DELETE FROM artifacts WHERE id=?", [(i,) for i in ids])
            return ids
