"""Stable error codes, with their HTTP status, CLI exit code and whether repeating the request can help."""

from __future__ import annotations

# Codes for failed jobs that can succeed unchanged later. Clients retry with a new idempotencyKey.
RETRYABLE = {"NO_GPU", "RUNTIME_LOST", "STARTUP_TIMEOUT", "UPLOAD_FAILED", "STORAGE",
             "QUEUE_FULL", "RATE_LIMITED", "BACKEND_NOT_READY"}

HTTP_STATUS = {
    "UNAUTHORIZED": 401, "FORBIDDEN": 403, "PAID_GPU_NOT_APPROVED": 403, "NOT_FOUND": 404,
    "IDEMPOTENCY_CONFLICT": 409, "PAYLOAD_TOO_LARGE": 413, "UNSUPPORTED_MEDIA_TYPE": 415,
    "QUEUE_FULL": 429, "RATE_LIMITED": 429, "BACKEND_NOT_READY": 503,
}

# CLI exit codes (docs/WORKFLOW.md)
EXIT_OK, EXIT_JOB_FAILED, EXIT_INVALID, EXIT_INFRA, EXIT_TIMEOUT, EXIT_CANCELLED = 0, 1, 2, 3, 4, 130

INVALID = {"INVALID_INPUT", "TEXT_TOO_LONG", "UNSUPPORTED_LANGUAGE", "UNSUPPORTED_WORKLOAD", "UNSUPPORTED_OPERATION",
           "UNSUPPORTED_BACKEND", "UNSUPPORTED_MEDIA_TYPE", "VOICE_PROFILE_INVALID", "IDEMPOTENCY_CONFLICT", "NOT_FOUND"}
JOB_FAILURES = {"PIPELINE_ERROR", "SYNTHESIS_FAILED", "ENCODING_FAILED", "OUT_OF_MEMORY", "OUTPUT_TOO_LONG",
                "OUTPUT_TOO_LARGE", "WORKER_CRASH", "COMMAND_FAILED", "INTERNAL"}


class BridgeError(Exception):
    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint

    @property
    def status(self) -> int:
        return HTTP_STATUS.get(self.code, 400)


def error_dict(code: str, message: str, hint: str = "") -> dict:
    return {"code": code, "message": message, "hint": hint, "retryable": code in RETRYABLE}


def exit_code(code: str) -> int:
    if code == "CANCELLED":
        return EXIT_CANCELLED
    if code == "TIMEOUT":
        return EXIT_TIMEOUT
    if code in INVALID:
        return EXIT_INVALID
    return EXIT_JOB_FAILED if code in JOB_FAILURES else EXIT_INFRA
