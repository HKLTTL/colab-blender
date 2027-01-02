"""Artifact files: opaque server-generated ids on disk, types detected from content, never from names."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import struct
from pathlib import Path

from .errors import BridgeError
from .store import Store, now

MEDIA_TYPES = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".glb": "model/gltf-binary", ".stl": "model/stl", ".ply": "model/ply",
    ".png": "image/png", ".jpg": "image/jpeg", ".usdz": "model/vnd.usdz+zip", ".json": "application/json",
}


def _check_glb(path: Path) -> None:
    """A GLB must be self-contained: buffer or image URIs would make Blender open other files on the host."""
    try:
        with open(path, "rb") as f:
            _, _, _, length, kind = struct.unpack("<4sIIII", f.read(20))
            doc = json.loads(f.read(length)) if kind == 0x4E4F534A else None
        uris = [x.get("uri") for key in ("buffers", "images") for x in doc.get(key, [])]
    except (struct.error, ValueError, AttributeError, TypeError) as e:
        raise BridgeError("UNSUPPORTED_MEDIA_TYPE", "The GLB file is damaged") from e
    if any(u is not None and not str(u).startswith("data:") for u in uris):
        raise BridgeError("UNSUPPORTED_MEDIA_TYPE", "The GLB file references external files", "Embed all resources.")


def detect(path: Path) -> str:
    """File extension for a supported upload, from its content."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(84)
    if head.startswith(b"glTF"):
        _check_glb(path)
        return ".glb"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if re.match(rb"ply\r?\n", head):
        return ".ply"
    if len(head) == 84 and size == 84 + 50 * struct.unpack("<I", head[80:84])[0]:
        return ".stl"
    raise BridgeError("UNSUPPORTED_MEDIA_TYPE", "Unsupported file type",
                      "Upload a self-contained .glb, binary .stl, .ply, .png or .jpg.")


class Artifacts:
    def __init__(self, root: Path, store: Store, retention_days: float):
        self.root, self.store, self.retention_days = root, store, retention_days
        root.mkdir(parents=True, exist_ok=True)

    def temp_path(self) -> Path:
        return self.root / f"upload-{secrets.token_hex(16)}.part"

    def path(self, artifact_id: str) -> Path:
        return self.root / artifact_id

    def add(self, source: Path, client: str, filename: str, job_id: str | None = None) -> dict:
        """Move `source` into the store."""
        digest = hashlib.sha256()
        with open(source, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        row = {"id": "art_" + secrets.token_hex(16), "client": client, "job_id": job_id, "filename": filename,
               "media_type": MEDIA_TYPES.get(os.path.splitext(filename)[1], "application/octet-stream"),
               "size": source.stat().st_size, "sha256": digest.hexdigest(), "created_at": now(),
               "expires_at": now(self.retention_days)}
        shutil.move(source, self.path(row["id"]))
        self.store.add_artifact(row)
        return row

    def add_upload(self, source: Path, client: str) -> dict:
        try:
            return self.add(source, client, "upload" + detect(source))
        finally:
            source.unlink(missing_ok=True)

    def get(self, artifact_id: str, client: str) -> dict:
        row = self.store.artifact(artifact_id)
        if not row or row["client"] != client or not self.path(artifact_id).is_file():
            raise BridgeError("NOT_FOUND", "No such artifact", "It may have expired.")
        return row

    def purge(self) -> None:
        for artifact_id in self.store.drop_expired():
            self.path(artifact_id).unlink(missing_ok=True)


def public(row: dict) -> dict:
    return {"artifactId": row["id"], "filename": row["filename"], "mediaType": row["media_type"],
            "sizeBytes": row["size"], "sha256": row["sha256"], "expiresAt": row["expires_at"]}
