"""Google Cloud Storage hand-off: uploads, signed URLs for Colab, status polling, downloads.

Layout under gs://<bucket>/<prefix>/jobs/<job_id>/
    in/<inputs...>         inputs + worker.tar.gz
    manifest.json          what the notebook reads (signed URLs only, no credentials)
    control.json           written by `cb cancel`
    out/status.json        heartbeat/state written by the worker
    out/log.txt            worker log (refreshed every ~30 s)
    out/outputs.tar.gz     final bundle
"""

from __future__ import annotations

import datetime as dt
import json

from .config import Config

OCTET = "application/octet-stream"


class Storage:
    def __init__(self, cfg: Config):
        from google.cloud import storage
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(cfg.credentials)
        self.client = storage.Client(project=cfg.gcp_project_id or creds.project_id, credentials=creds)
        self.bucket = self.client.bucket(cfg.gcs_bucket)
        self.prefix = cfg.gcs_prefix
        self.ttl = dt.timedelta(hours=min(cfg.signed_url_hours, 7 * 24))

    def key(self, job_id: str, rel: str) -> str:
        return f"{self.prefix}/jobs/{job_id}/{rel}"

    def upload_file(self, job_id: str, rel: str, path: str) -> None:
        self.bucket.blob(self.key(job_id, rel)).upload_from_filename(path, content_type=OCTET)

    def upload_bytes(self, job_id: str, rel: str, data: bytes, content_type: str = OCTET) -> None:
        self.bucket.blob(self.key(job_id, rel)).upload_from_string(data, content_type=content_type)

    def sign(self, job_id: str, rel: str, method: str = "GET") -> str:
        kw = {"content_type": OCTET} if method == "PUT" else {}
        return self.bucket.blob(self.key(job_id, rel)).generate_signed_url(
            version="v4", expiration=self.ttl, method=method, **kw)

    def read_json(self, job_id: str, rel: str) -> dict | None:
        blob = self.bucket.blob(self.key(job_id, rel))
        try:
            return json.loads(blob.download_as_bytes())
        except Exception as e:
            if getattr(e, "code", None) == 404 or "404" in str(e):
                return None
            raise

    def read_text(self, job_id: str, rel: str) -> str | None:
        try:
            return self.bucket.blob(self.key(job_id, rel)).download_as_text()
        except Exception:
            return None

    def download(self, job_id: str, rel: str, dest: str) -> bool:
        blob = self.bucket.blob(self.key(job_id, rel))
        if not blob.exists():
            return False
        blob.download_to_filename(dest)
        return True

    def delete_job(self, job_id: str) -> int:
        blobs = list(self.client.list_blobs(self.bucket, prefix=self.key(job_id, "")))
        for b in blobs:
            b.delete()
        return len(blobs)

    def list_jobs(self) -> list[str]:
        it = self.client.list_blobs(self.bucket, prefix=f"{self.prefix}/jobs/", delimiter="/")
        list(it)  # populate prefixes
        return sorted(p.rstrip("/").rsplit("/", 1)[-1] for p in it.prefixes)

    def self_test(self) -> None:
        """Write, sign, read back and delete a probe object (used by `cb doctor`)."""
        import urllib.request

        self.upload_bytes("_doctor", "probe.txt", b"ok")
        url = self.sign("_doctor", "probe.txt")
        with urllib.request.urlopen(url, timeout=30) as r:
            assert r.read() == b"ok"
        put = self.sign("_doctor", "probe2.txt", "PUT")
        req = urllib.request.Request(put, data=b"ok2", method="PUT", headers={"Content-Type": OCTET})
        urllib.request.urlopen(req, timeout=30).close()
        self.delete_job("_doctor")
