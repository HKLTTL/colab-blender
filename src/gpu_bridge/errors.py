"""Stable error codes, with their HTTP status and whether repeating the same request can help."""

from __future__ import annotations

from colab_blender.jobs import CBError

# Codes for failed jobs that can succeed unchanged later. Clients retry with a new idempotencyKey.
RETRYABLE = {"NO_GPU", "RUNTIME_LOST", "STARTUP_TIMEOUT", "UPLOAD_FAILED", "STORAGE",
             "QUEUE_FULL", "RATE_LIMITED", "BACKEND_NOT_READY"}

HTTP_STATUS = {
    "UNAUTHORIZED": 401, "FORBIDDEN": 403, "PAID_GPU_NOT_APPROVED": 403, "NOT_FOUND": 404,
    "IDEMPOTENCY_CONFLICT": 409, "PAYLOAD_TOO_LARGE": 413, "UNSUPPORTED_MEDIA_TYPE": 415,
    "QUEUE_FULL": 429, "RATE_LIMITED": 429, "BACKEND_NOT_READY": 503,
}


class BridgeError(CBError):
    @property
    def status(self) -> int:
        return HTTP_STATUS.get(self.code, 400)


def error_dict(code: str, message: str, hint: str = "") -> dict:
    return {"code": code, "message": message, "hint": hint, "retryable": code in RETRYABLE}
