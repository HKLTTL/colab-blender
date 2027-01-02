import json
import textwrap

import pytest

from colab_blender import jobspec, notebook


def write(tmp_path, body, files=()):
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x")
    p = tmp_path / "job.yaml"
    p.write_text(textwrap.dedent(body))
    return p


def test_preset_and_user_precedence(tmp_path):
    p = write(tmp_path, """
        name: thing
        preset: print
        source: {type: script, script: ./b.py}
        pipeline: {texture_size: 1024}
    """, ["b.py"])
    spec, base = jobspec.load(str(p))
    job, inputs = jobspec.resolve(spec, base)
    assert job["pipeline"]["bake"] == "never"          # from preset, not the model default "auto"
    assert job["pipeline"]["texture_size"] == 1024     # user wins
    assert job["exports"] == ["stl", "obj", "blend"]
    assert "non_manifold" in job["qa"]["fail_on"]
    assert job["qa"]["max_tris"] == 330_000
    assert inputs == {"b.py": str(tmp_path / "b.py")}
    assert job["source"]["script"] == "b.py"


def test_default_standard(tmp_path):
    p = write(tmp_path, "name: a\nsource: {type: script, script: ./a.py}\n", ["a.py"])
    job, _ = jobspec.resolve(*jobspec.load(str(p)))
    assert job["preset"] == "standard"
    assert job["exports"] == ["glb", "fbx", "usdz", "blend"]
    assert job["pipeline"]["lods"] == [1.0, 0.5, 0.25]
    assert job["runtime"]["backend"] == "colab"


def test_import_extra_files_keep_layout(tmp_path):
    p = write(tmp_path, """
        name: imp
        source: {type: import, file: ./m/model.obj, extra_files: ["m/*.mtl", "m/tex/*"]}
    """, ["m/model.obj", "m/model.mtl", "m/tex/a.png"])
    _, inputs = jobspec.resolve(*jobspec.load(str(p)))
    assert set(inputs) == {"model.obj", "model.mtl", "tex/a.png"}


def test_generate_defaults(tmp_path):
    p = write(tmp_path, "name: g\nsource: {type: generate, prompt: a lamp}\n")
    job, inputs = jobspec.resolve(*jobspec.load(str(p)))
    assert job["source"]["generator"] == "triposr"
    assert job["pipeline"]["shading"] == "auto"
    assert inputs == {}


@pytest.mark.parametrize("body", [
    "name: x\nsource: {type: script}\n",
    "name: 'bad name'\nsource: {type: generate, prompt: p}\n",
    "name: x\nsource: {type: generate}\n",
    "name: x\nsource: {type: script, script: a.py}\nexports: [max]\n",
    "name: x\nsource: {type: script, script: a.py}\nunknown: 1\n",
])
def test_invalid(tmp_path, body):
    p = write(tmp_path, body)
    with pytest.raises((ValueError, FileNotFoundError)):  # pydantic ValidationError is a ValueError
        jobspec.resolve(*jobspec.load(str(p)))


def test_missing_input_file(tmp_path):
    p = write(tmp_path, "name: x\nsource: {type: script, script: ./nope.py}\n")
    with pytest.raises(FileNotFoundError):
        jobspec.resolve(*jobspec.load(str(p)))


def test_notebook_requests_t4_and_has_param_cell(tmp_path):
    nb = notebook.build_notebook()
    assert nb.metadata["accelerator"] == "GPU"
    assert nb.metadata["colab"]["gpuType"] == "T4"
    assert any(notebook.PARAM_MARKER in c.source for c in nb.cells)
    text = notebook.param_cell_text("https://x/y?a=1&b=2")
    assert 'MANIFEST_URL = "https://x/y?a=1&b=2"' in text


@pytest.mark.parametrize("gpu", jobspec.GPU_TYPES)
def test_committed_notebook_is_current(tmp_path, gpu):
    import pathlib

    name = notebook.notebook_name(gpu)
    committed = pathlib.Path(__file__).parents[1] / "notebooks" / name
    fresh = tmp_path / name
    notebook.write_notebook(str(fresh), gpu)
    data = json.loads(fresh.read_text("utf-8"))
    assert data["metadata"]["colab"]["gpuType"] == gpu
    assert json.loads(committed.read_text("utf-8")) == data, "run `cb notebook` to regenerate the notebooks"


def test_worker_bundle_is_self_contained():
    import io
    import tarfile

    names = tarfile.open(fileobj=io.BytesIO(notebook.worker_bundle())).getnames()
    assert "worker/run_job.py" in names
    assert "worker/pipeline/main.py" in names
    assert not any("__pycache__" in n for n in names)
