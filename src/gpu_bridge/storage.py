"""Hand-off storage between the bridge and remote runtimes, on Google Cloud Storage: uploads, signed URLs, polling.

Runtimes only ever get signed URLs, so another object store needs nothing but this class.

Layout under gs://<bucket>/<prefix>/jobs/<job_id>/
    in/<inputs...>         inputs + worker.tar.gz
    manifest.json          what the notebook reads (signed URLs only, no credentials)
    control.json           written to cancel the job
    out/status.json        heartbeat/state written by the worker
    out/log.txt            worker log (refreshed every ~30 s)
    out/outputs.tar.gz     final bundle
"""

from __future__ import annotations

import datetime as dt
import json

from .errors import BridgeError
from .settings import Settings

OCTET = "application/octet-stream"


def missing(settings: Settings) -> list[str]:
    out = [] if settings.get("GCS_BUCKET") else ["GPU_BRIDGE_GCS_BUCKET"]
    if not settings.get("GCS_CREDENTIALS") or not settings.path("GCS_CREDENTIALS", "").is_file():
        out.append("GPU_BRIDGE_GCS_CREDENTIALS (service-account JSON key file)")
    return out


class Storage:
    def __init__(self, settings: Settings):
        from google.cloud import storage
        from google.oauth2 import service_account

        try:
            creds = service_account.Credentials.from_service_account_file(str(settings.path("GCS_CREDENTIALS", "")))
            self.client = storage.Client(project=settings.get("GCP_PROJECT_ID") or creds.project_id, credentials=creds)
        except Exception as e:
            raise BridgeError("CONFIG", f"Could not create the storage client: {e}",
                              "Check GPU_BRIDGE_GCS_CREDENTIALS.") from e
        bucket = settings.get("GCS_BUCKET").removeprefix("gs://").strip("/")
        self.bucket = self.client.bucket(bucket)
        self.prefix = settings.get("GCS_PREFIX", "gpu-bridge").strip("/")
        self.url = f"gs://{bucket}/{self.prefix}"
        self.ttl = dt.timedelta(hours=min(settings.number("SIGNED_URL_HOURS", 8), 7 * 24))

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

    def request_cancel(self, job_id: str) -> None:
        """The runner polls this object."""
        self.upload_bytes(job_id, "control.json", b'{"cancel": true}', "application/json")

    def self_test(self) -> None:
        """Write, sign, read back and delete a probe object (`gpu-bridge colab check`)."""
        import urllib.request

        self.upload_bytes("_doctor", "probe.txt", b"ok")
        url = self.sign("_doctor", "probe.txt")
        with urllib.request.urlopen(url, timeout=30) as r:
            assert r.read() == b"ok"
        put = self.sign("_doctor", "probe2.txt", "PUT")
        req = urllib.request.Request(put, data=b"ok2", method="PUT", headers={"Content-Type": OCTET})
        urllib.request.urlopen(req, timeout=30).close()
        self.delete_job("_doctor")
