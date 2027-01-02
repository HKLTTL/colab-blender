"""API clients and their bearer tokens. Only SHA-256 digests of the (256-bit random) tokens are stored."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from .errors import BridgeError


@dataclass(frozen=True)
class Client:
    id: str
    backends: tuple[str, ...] = ("local",)
    workloads: tuple[str, ...] = ()
    trusted: bool = False  # may use everything, including operations that run code. Never set for API clients

    def may_use_backend(self, backend: str) -> bool:
        return self.trusted or backend in self.backends

    def may_use_workload(self, workload: str) -> bool:
        return self.trusted or workload in self.workloads


# MCP and CLI callers already run as the operator's own OS user.
OPERATOR = Client("operator", trusted=True)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ClientRegistry:
    def __init__(self, path: Path):
        self.path = path

    def _read(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text("utf-8"))["clients"]
        except FileNotFoundError:
            return []
        except (ValueError, KeyError, TypeError) as e:
            raise BridgeError("CONFIG", f"{self.path} is not a valid client file") from e

    def _write(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"clients": rows}, f, indent=2)
        os.replace(tmp, self.path)

    def list(self) -> list[Client]:
        return [Client(r["id"], tuple(r["backends"]), tuple(r["workloads"])) for r in self._read()]

    def add(self, client: Client) -> str:
        """Register a client and return its token, which cannot be shown again."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", client.id) or client.id == OPERATOR.id:
            raise BridgeError("CONFIG", f"Invalid client name {client.id!r}", "Use lowercase letters, digits, - and _.")
        rows = self._read()
        if any(r["id"] == client.id for r in rows):
            raise BridgeError("CONFIG", f"Client '{client.id}' already exists", "Remove it first to issue a new token.")
        token = "gb_" + secrets.token_urlsafe(32)
        self._write([*rows, {
            "id": client.id, "backends": client.backends, "workloads": client.workloads, "token_sha256": _digest(token)}])
        return token

    def remove(self, client_id: str) -> None:
        rows = self._read()
        keep = [r for r in rows if r["id"] != client_id]
        if len(keep) == len(rows):
            raise BridgeError("NOT_FOUND", f"No client '{client_id}'")
        self._write(keep)

    def authenticate(self, authorization: str | None) -> Client:
        scheme, _, token = (authorization or "").partition(" ")
        found = None
        if scheme.lower() == "bearer" and token:
            digest = _digest(token.strip())
            for r in self._read():
                if hmac.compare_digest(r["token_sha256"], digest):
                    found = Client(r["id"], tuple(r["backends"]), tuple(r["workloads"]))
        if not found:
            raise BridgeError("UNAUTHORIZED", "Missing or invalid bearer token")
        return found
