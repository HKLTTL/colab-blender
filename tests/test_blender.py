"""The Blender workload's input: presets, local files, and what the restricted operations may express."""

import pytest

from gpu_bridge.bridge import Bridge
from gpu_bridge.clients import OPERATOR
from gpu_bridge.errors import BridgeError
from gpu_bridge.local_client import LocalClient
from gpu_bridge.workloads.blender import jobspec


@pytest.fixture
def validate(tmp_path, settings):
    """Validate the `input` of a build job file next to the given files. Returns the resolved pipeline job."""
    client = LocalClient(settings)

    def run(text, files=()):
        for f in files:
            (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / f).write_text("x")
        path = tmp_path / "job.yaml"
        path.write_text("workload: blender\noperation: build\ninput: " + text)
        run.request = client.request(str(path), backend="colab")
        return client.validate(run.request)["resolvedInput"]
    return run


def test_preset_and_user_precedence(validate):
    job = validate("{name: thing, preset: print, source: {type: script, script: ./b.py}, pipeline: {texture_size: 1024}}",
                   ["b.py"])
    assert job["pipeline"]["bake"] == "never"          # from the preset, not the model default "auto"
    assert job["pipeline"]["texture_size"] == 1024     # the user wins
    assert job["exports"] == ["stl", "obj", "blend"]
    assert "non_manifold" in job["qa"]["fail_on"]
    assert job["qa"]["max_tris"] == 330_000
    assert job["source"]["script"] == "b.py"


def test_default_standard(validate):
    job = validate("{name: a, source: {type: script, script: a.py}}", ["a.py"])
    assert job["preset"] == "standard"
    assert job["exports"] == ["glb", "fbx", "usdz", "blend"]
    assert job["pipeline"]["lods"] == [1.0, 0.5, 0.25]


def test_import_extra_files_keep_layout(validate):
    validate('{name: imp, source: {type: import, file: ./m/model.obj, extra_files: ["m/*.mtl", "m/tex/*"]}}',
             ["m/model.obj", "m/model.mtl", "m/tex/a.png"])
    assert set(validate.request["input"]["files"]) == {"model.obj", "model.mtl", "tex/a.png"}


def test_generate_defaults(validate):
    job = validate("{name: g, source: {type: generate, prompt: a lamp}}")
    assert job["source"]["generator"] == "triposr"
    assert job["pipeline"]["shading"] == "auto"


@pytest.mark.parametrize("text", [
    "{name: x, source: {type: script}}",
    "{name: 'bad name', source: {type: generate, prompt: p}}",
    "{name: x, source: {type: generate}}",
    "{name: x, source: {type: script, script: a.py}, exports: [max]}",
    "{name: x, source: {type: script, script: a.py}, unknown: 1}",
    "{name: x, source: {type: script, script: nope.py}}",
    "{name: x, source: {type: import, file: a.py, extra_files: ['tex/*']}}",
    "{name: x}",
])
def test_invalid(validate, text):
    with pytest.raises(BridgeError) as e:
        validate(text, ["a.py"])
    assert e.value.code == "INVALID_INPUT"


@pytest.mark.parametrize("name", ["../x.py", "/x.py", "C:/x.py", "a\\..\\x.py"])
def test_runner_file_names_stay_inside_the_job(settings, tmp_path, name):
    bridge = Bridge(settings)
    (tmp_path / "x.py").write_text("x")
    aid = bridge.artifacts.add_local(tmp_path / "x.py", "operator")["id"]
    with pytest.raises(BridgeError, match="relative path"):
        bridge.submit(OPERATOR, {"workload": "blender", "operation": "build", "idempotencyKey": "k", "input": {
            "name": "x", "source": {"type": "script", "script": name}, "files": {name: aid}}})


def test_ai_generation_never_installs_into_the_local_python(settings):
    with pytest.raises(BridgeError) as e:
        Bridge(settings).submit(OPERATOR, {"workload": "blender", "operation": "build", "idempotencyKey": "k", "input": {
            "name": "x", "source": {"type": "generate", "prompt": "a lamp"}}})
    assert e.value.code == "UNSUPPORTED_BACKEND"


@pytest.mark.parametrize("operation, kind", [("convert", "import"), ("generate", "generate")])
def test_restricted_operations_describe_safe_builds(settings, operation, kind):
    w = Bridge(settings).workloads["blender"]
    data = w.parse(operation, {"artifactId": "art_1", "targetSizeMetres": 2})
    plan = w.prepare(operation, data, "game", lambda a: ({"filename": "upload.glb"}, f"/store/{a}"))
    assert plan.job["source"]["type"] == kind and plan.job["pipeline"]["target_size_m"] == 2
    assert plan.inputs == {"upload.glb": "/store/art_1"}


def test_templates_are_valid(tmp_path, settings):
    client = LocalClient(settings)
    for kind in ("script", "import", "generate"):
        d = tmp_path / kind
        (d / "textures").mkdir(parents=True)
        for extra in ("model.fbx", "textures/a.png"):
            (d / extra).write_text("x")
        for name, text in jobspec.scaffold(kind, "lamp").items():
            (d / name).write_text(text)
        assert client.validate(client.request(str(d / "job.yaml")))["resolvedInput"]["name"] == "lamp"
