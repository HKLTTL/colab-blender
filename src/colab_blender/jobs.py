"""Local job records (.colab-blender/jobs/<id>.json), errors and the result shape agents consume."""

from __future__ import annotations

import datetime as dt
import json
import os
import tarfile
from pathlib import Path

# Exit codes (documented in docs/WORKFLOW.md)
EXIT_OK, EXIT_JOB_FAILED, EXIT_INVALID, EXIT_INFRA, EXIT_TIMEOUT, EXIT_CANCELLED = 0, 1, 2, 3, 4, 130

INFRA_CODES = {"NO_GPU", "GPU_MISMATCH", "USAGE_LIMIT", "NOT_SIGNED_IN", "COLAB_UI", "BROWSER", "STARTUP_TIMEOUT",
               "RUNTIME_LOST", "CONFIG", "STORAGE", "BLENDER_DOWNLOAD", "UPLOAD_FAILED", "CAPTCHA"}


class CBError(Exception):
    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint

    def as_dict(self):
        return {"code": self.code, "message": self.message, "hint": self.hint}


def exit_code_for(state: str, error: dict | None) -> int:
    if state == "succeeded":
        return EXIT_OK
    if state == "cancelled":
        return EXIT_CANCELLED
    code = (error or {}).get("code", "")
    if code == "TIMEOUT":
        return EXIT_TIMEOUT
    if code in ("INVALID_JOB",):
        return EXIT_INVALID
    if code in INFRA_CODES:
        return EXIT_INFRA
    return EXIT_JOB_FAILED


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class JobRecord:
    def __init__(self, state_dir: Path, job_id: str):
        self.path = state_dir / "jobs" / f"{job_id}.json"
        self.data: dict = json.loads(self.path.read_text("utf-8")) if self.path.exists() else {"job_id": job_id}

    @classmethod
    def create(cls, state_dir: Path, job: dict, backend: str, out_dir: str, job_file: str,
               profile: str = "default") -> JobRecord:
        rec = cls(state_dir, job["job_id"])
        rec.data.update({"name": job["name"], "backend": backend, "state": "submitting", "created_at": now(),
                         "out_dir": out_dir, "job_file": job_file, "pid": os.getpid(),
                         "profile": profile, "gpu_requested": job["runtime"].get("gpu")})
        rec.save()
        return rec

    def update(self, **kw) -> None:
        self.data.update(kw)
        self.data["updated_at"] = now()
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), "utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def all(state_dir: Path) -> list[dict]:
        d = state_dir / "jobs"
        if not d.exists():
            return []
        recs = [json.loads(p.read_text("utf-8")) for p in d.glob("*.json")]
        return sorted(recs, key=lambda r: r.get("created_at", ""), reverse=True)


def extract_bundle(tar_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        try:
            tar.extractall(out_dir, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(out_dir)
    os.remove(tar_path)


def build_result(rec: dict) -> dict:
    """The stable JSON result agents read (`cb run --json`, MCP)."""
    out_dir = rec.get("out_dir")
    res = {
        "job_id": rec["job_id"],
        "name": rec.get("name"),
        "state": rec.get("state"),
        "backend": rec.get("backend"),
        "profile": rec.get("profile", "default"),
        "gpu_requested": rec.get("gpu_requested"),
        "gpu": rec.get("gpu"),
        "out_dir": out_dir,
        "error": rec.get("error"),
        "summary": rec.get("summary"),
    }
    report_path = os.path.join(out_dir, "report.json") if out_dir else None
    if report_path and os.path.exists(report_path):
        report = json.loads(Path(report_path).read_text("utf-8"))
        res["report"] = report_path
        res["report_md"] = os.path.join(out_dir, "report.md")
        res["files"] = {k: [os.path.normpath(os.path.join(out_dir, p)) for p in v] for k, v in report.get("files", {}).items()}
        res["previews"] = {k: os.path.normpath(os.path.join(out_dir, p)) for k, p in report.get("previews", {}).items()}
        res["checks"] = report.get("checks")
        res["passed"] = report.get("passed")
    log = os.path.join(out_dir, "logs", "worker.log") if out_dir else None
    if log and os.path.exists(log):
        res["log"] = log
    return res
