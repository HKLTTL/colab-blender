"""The REST API: authentication, isolation between clients, uploads and limits."""

import hashlib
import json
import struct

import pytest
from conftest import speech, wait
from starlette.testclient import TestClient

from gpu_bridge.api import create_app
from gpu_bridge.clients import Client, ClientRegistry
from gpu_bridge.worker import Worker


@pytest.fixture
def api(bridge):
    registry = ClientRegistry(bridge.settings.clients_file)
    tokens = {n: registry.add(Client(n, workloads=("gpt-sovits", "blender"))) for n in ("game", "other")}
    assert tokens["game"] not in bridge.settings.clients_file.read_text()
    with TestClient(create_app(bridge, Worker(bridge, 0.02))) as http:
        http.as_ = {n: {"Authorization": f"Bearer {t}"} for n, t in tokens.items()}
        yield http
        bridge.hold.set()


def test_rest_submit_poll_download(api, bridge):
    r = api.post("/v1/jobs", json=speech(), headers=api.as_["game"])
    assert r.status_code == 202 and r.json()["state"] == "queued"
    url = r.headers["location"]
    assert api.post("/v1/jobs", json=speech(), headers=api.as_["game"]).status_code == 200
    wait(bridge, r.json()["id"])
    job = api.get(url, headers=api.as_["game"]).json()
    out = job["outputs"][0]
    r = api.get(f"/v1/artifacts/{out['artifactId']}", headers=api.as_["game"])
    assert hashlib.sha256(r.content).hexdigest() == out["sha256"] == r.headers["x-checksum-sha256"]
    for path in (url, f"/v1/artifacts/{out['artifactId']}"):  # other clients can't tell that it exists
        assert api.get(path, headers=api.as_["other"]).status_code == 404
    assert api.post(url + "/cancel", headers=api.as_["other"]).status_code == 404


@pytest.mark.parametrize("auth", [None, "Bearer wrong", "Basic abc", "Bearer "])
@pytest.mark.parametrize("method, path", [("GET", "/v1/health"), ("GET", "/v1/capabilities"), ("POST", "/v1/jobs"),
                                          ("POST", "/v1/artifacts"), ("GET", "/v1/jobs/x"), ("GET", "/v1/artifacts/x"),
                                          ("POST", "/v1/jobs/x/cancel")])
def test_rest_requires_a_token(api, method, path, auth):
    r = api.request(method, path, headers={"Authorization": auth} if auth else {})
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"


def test_revoked_client_is_locked_out(api, bridge):
    assert api.get("/v1/health", headers=api.as_["game"]).json()["workerRunning"] is True
    ClientRegistry(bridge.settings.clients_file).remove("game")
    assert api.get("/v1/health", headers=api.as_["game"]).status_code == 401


def test_rest_limits_and_bad_bodies(api, bridge):
    h = api.as_["game"]
    assert api.post("/v1/jobs", content=b"{", headers=h).status_code == 400
    assert api.post("/v1/jobs", content=b"[1]", headers=h).status_code == 400
    assert api.post("/v1/jobs", content=b"x" * 300_000, headers=h).status_code == 413
    bridge.settings.max_upload_bytes = 1000
    assert api.post("/v1/artifacts", content=b"x" * 2000, headers=h).status_code == 413
    assert not list(bridge.artifacts.root.iterdir())
    for _ in range(200):
        r = api.get("/v1/jobs/x", headers=h)
    assert r.status_code == 429 and r.headers["retry-after"]
    assert api.get("/v1/jobs/x", headers=api.as_["other"]).status_code == 404


def glb(doc):
    body = json.dumps(doc).encode()
    body += b" " * (-len(body) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 20 + len(body), len(body), b"JSON") + body


def test_uploads_are_typed_by_content(api):
    h = api.as_["game"]
    ok = api.post("/v1/artifacts", content=glb({"buffers": [{"byteLength": 0}]}), headers=h)
    assert ok.status_code == 201 and ok.json()["filename"] == "upload.glb"
    for bad in (b"#!/bin/sh\n", b"BLENDER-v405", b"", b"glTF",
                glb({"images": [{"uri": "file:///etc/passwd"}]}), glb({"buffers": [{"uri": "../../x.bin"}]}), glb([1])):
        assert api.post("/v1/artifacts", content=bad, headers=h).status_code == 415


def test_api_clients_can_never_run_code(api, bridge, tmp_path):
    """`build` accepts scripts. It is refused for every client, whatever its permissions, and not advertised."""
    h = api.as_["game"]
    (tmp_path / "x.py").write_text("import os")
    script = bridge.artifacts.add_local(tmp_path / "x.py", "game")["id"]
    body = {"workload": "blender", "operation": "build", "idempotencyKey": "k",
            "input": {"name": "x", "source": {"type": "script", "script": "x.py"}, "files": {"x.py": script}}}
    r = api.post("/v1/jobs", json=body, headers=h)
    assert r.status_code == 403 and r.json()["error"]["code"] == "FORBIDDEN"
    for inp in ({"artifactId": script}, {"script": "import os"}, {"artifactId": "x", "source": {"type": "script"}}):
        r = api.post("/v1/jobs", json={**body, "operation": "convert", "input": inp}, headers=h)
        assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_INPUT"
    caps = api.get("/v1/capabilities", headers=h).json()
    blender = next(w for w in caps["workloads"] if w["id"] == "blender")
    assert [o["id"] for o in blender["operations"]] == ["convert", "generate"]
    assert "build" not in r.text


def test_registry_never_grants_trust(api, bridge):
    path = bridge.settings.clients_file
    data = json.loads(path.read_text())
    for row in data["clients"]:
        row["trusted"] = True
    path.write_text(json.dumps(data))
    registry = ClientRegistry(path)
    assert not any(c.trusted for c in registry.list())
    assert not registry.authenticate(api.as_["game"]["Authorization"]).trusted


def test_api_clients_cannot_choose_an_account(api):
    r = api.post("/v1/jobs", json=speech(runtime={"profile": "work"}), headers=api.as_["game"])
    assert r.status_code == 403
