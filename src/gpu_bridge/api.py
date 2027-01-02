"""Authenticated REST API (/v1). Thin: every decision is made in Bridge."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from .bridge import Bridge, public, public_job
from .clients import Client, ClientRegistry
from .errors import BridgeError, error_dict
from .worker import Worker

MAX_JSON_BYTES = 256 * 1024


class RateLimiter:
    """Sliding one-minute window per client."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, client_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(client_id, deque())
            while hits and hits[0] <= now - 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                raise BridgeError("RATE_LIMITED", "Too many requests", "Slow down; poll jobs every few seconds.")
            hits.append(now)


def _error(e: BridgeError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if e.status == 401 else {"Retry-After": "10"} if e.status == 429 else {}
    return JSONResponse({"error": error_dict(e.code, e.message, e.hint)}, e.status, headers)


def _too_large(limit: int) -> BridgeError:
    return BridgeError("PAYLOAD_TOO_LARGE", f"The request body may have at most {limit} bytes")


def create_app(bridge: Bridge, worker: Worker | None = None) -> Starlette:
    clients = ClientRegistry(bridge.settings.clients_file)
    limiter = RateLimiter(bridge.settings.requests_per_minute)

    def endpoint(handler):
        async def wrapped(request: Request) -> Response:
            try:
                client = await run_in_threadpool(clients.authenticate, request.headers.get("authorization"))
                limiter.check(client.id)
                return await handler(request, client)
            except BridgeError as e:
                return _error(e)
        return wrapped

    async def body(request: Request, limit: int):
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise _too_large(limit)
            yield chunk

    async def capabilities(request: Request, client: Client) -> Response:
        return JSONResponse(await run_in_threadpool(bridge.capabilities, client))

    async def health(request: Request, client: Client) -> Response:
        return JSONResponse(await run_in_threadpool(bridge.health, client))

    async def upload(request: Request, client: Client) -> Response:
        tmp = bridge.artifacts.temp_path()
        try:
            with open(tmp, "wb") as f:
                async for chunk in body(request, bridge.settings.max_upload_bytes):
                    f.write(chunk)
            row = await run_in_threadpool(bridge.artifacts.add_upload, tmp, client.id)
        except ClientDisconnect:
            return Response(status_code=400)
        finally:
            tmp.unlink(missing_ok=True)
        return JSONResponse(public(row), 201)

    async def submit(request: Request, client: Client) -> Response:
        raw = b"".join([c async for c in body(request, MAX_JSON_BYTES)])
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as e:
            raise BridgeError("INVALID_INPUT", "The body is not valid JSON") from e
        job, created = await run_in_threadpool(bridge.submit, client, data)
        return JSONResponse(public_job(job), 202 if created else 200, {"Location": f"/v1/jobs/{job['id']}"})

    async def job(request: Request, client: Client) -> Response:
        return JSONResponse(public_job(await run_in_threadpool(bridge.job, client, request.path_params["id"])))

    async def cancel(request: Request, client: Client) -> Response:
        return JSONResponse(public_job(await run_in_threadpool(bridge.cancel, client, request.path_params["id"])), 202)

    async def download(request: Request, client: Client) -> Response:
        row, path = await run_in_threadpool(bridge.artifact_file, client, request.path_params["id"])
        return FileResponse(path, media_type=row["media_type"], filename=row["filename"], headers={
            "ETag": f'"{row["sha256"]}"', "X-Checksum-SHA256": row["sha256"], "Cache-Control": "private",
            "X-Content-Type-Options": "nosniff"})

    async def not_found(request: Request, exc: Exception) -> Response:
        return _error(BridgeError("NOT_FOUND", "No such endpoint"))

    async def crashed(request: Request, exc: Exception) -> Response:
        return JSONResponse({"error": error_dict("INTERNAL", "Internal error")}, 500)

    @asynccontextmanager
    async def lifespan(app):
        if worker and not await run_in_threadpool(worker.start, 5):
            print("Another GPU Bridge process is executing jobs; this one only serves the API.", flush=True)
        yield
        if worker:
            await run_in_threadpool(worker.stop)

    return Starlette(lifespan=lifespan, exception_handlers={404: not_found, 500: crashed}, routes=[
        Route("/v1/capabilities", endpoint(capabilities)),
        Route("/v1/health", endpoint(health)),
        Route("/v1/artifacts", endpoint(upload), methods=["POST"]),
        Route("/v1/artifacts/{id}", endpoint(download)),
        Route("/v1/jobs", endpoint(submit), methods=["POST"]),
        Route("/v1/jobs/{id}", endpoint(job)),
        Route("/v1/jobs/{id}/cancel", endpoint(cancel), methods=["POST"]),
    ])
