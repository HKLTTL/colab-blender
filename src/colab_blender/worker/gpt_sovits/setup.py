"""Installs a pinned GPT-SoVITS runtime into its own directory and virtual environment.

Standard library only: runs under Colab's Python, or any host Python 3.10+. Everything is pinned:
upstream commit, model revision (with SHA-256 per file) and Python packages (requirements-*.txt).

    python setup.py --home DIR [--device cuda|cpu]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))

RELEASE = "20250606v2pro"
COMMIT = "d7c2210da8c013e81a94bfc7b811a477c99fd506"
MODEL_VERSION = "v2ProPlus"
PYTHON = "3.11"
UV = "uv==0.14.0"
SOURCE_URL = f"https://codeload.github.com/RVC-Boss/GPT-SoVITS/tar.gz/{COMMIT}"
MODEL_REPO = "XXXXRT/GPT-SoVITS-Pretrained"  # the repository upstream's own install.sh downloads from
MODEL_REVISION = "0c47645e02a7bc3688d7b263b0042c81e3cd82cd"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/"

# path in the model repository -> SHA-256
WEIGHTS = {
    "pretrained_models/chinese-hubert-base/config.json":
        "c3e5060a1277e0f078cc6be9da4528a605dba6ece93018981fe2c820e5c7b103",
    "pretrained_models/chinese-hubert-base/preprocessor_config.json":
        "dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b",
    "pretrained_models/chinese-hubert-base/pytorch_model.bin":
        "24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c",
    "pretrained_models/chinese-roberta-wwm-ext-large/config.json":
        "3d57de2fd7e80d0e5c8ff194f0bbb6baa10df7e43fc262a0cc71298a78b0a3e5",
    "pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin":
        "e53a693acc59ace251d143d068096ae0d7b79e4b1b503fa84c9dcf576448c1d8",
    "pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json":
        "173796956820ea27bd14f76bf28162607ff4254807e2948253eb5b46f5bb643b",
    "pretrained_models/fast_langdetect/lid.176.bin":
        "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e",
    "pretrained_models/s1v3.ckpt":
        "87133414860ea14ff6620c483a3db5ed07b44be42e2c3fcdad65523a729a745a",
    "pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt":
        "4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35",
    "pretrained_models/v2Pro/s2Gv2ProPlus.pth":
        "d42a22bbbf65fb2bbdd45ad6a66841156977db45c7aabe0a6992ff378d9c7d3b",
}
NLTK = ("nltk_data.zip", "eb3ec26ace3f9ccbb08a6d333e26f0941c47e230ece0717dc992bdb7e99808dd")


class SetupError(Exception):
    pass


def repo_dir(home: str) -> str:
    return os.path.join(home, f"GPT-SoVITS-{COMMIT}")


def venv_python(home: str) -> str:
    sub = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    return os.path.join(home, "venv", *sub)


def _stamp(lock: str) -> dict:
    with open(lock, "rb") as f:
        digest = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    return {"commit": COMMIT, "model_revision": MODEL_REVISION, "model_version": MODEL_VERSION,
            "requirements": os.path.basename(lock), "requirements_sha256": digest}


def installed(home: str) -> dict | None:
    """What is installed in `home`, or None when it is missing, incomplete or from another pin."""
    try:
        with open(os.path.join(home, "installed.json"), encoding="utf-8") as f:
            info = json.load(f)
        if info != _stamp(os.path.join(HERE, os.path.basename(info["requirements"]))):
            return None
    except (OSError, ValueError, KeyError):
        return None
    return info if os.path.isfile(venv_python(home)) and os.path.isdir(repo_dir(home)) else None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(rel: str, dest: str, sha256: str) -> None:
    if os.path.isfile(dest) and _sha256(dest) == sha256:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(MODEL_URL + rel, timeout=600) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if _sha256(tmp) != sha256:
        os.remove(tmp)
        raise SetupError(f"checksum mismatch for {rel}")
    os.replace(tmp, dest)


def _uv(home: str, run) -> str:
    found = shutil.which("uv")
    if found:
        return found
    boot = os.path.join(home, "uv")
    exe = os.path.join(boot, "Scripts" if sys.platform == "win32" else "bin",
                       "uv.exe" if sys.platform == "win32" else "uv")
    if not os.path.isfile(exe):
        run([sys.executable, "-m", "venv", boot])
        run([os.path.join(os.path.dirname(exe), "python"), "-m", "pip", "install", "-q", UV])
    return exe


def requirements_for(device: str) -> str:
    if sys.platform == "linux" and device == "cuda":
        return os.path.join(HERE, "requirements-linux-cu128.txt")
    if sys.platform == "win32" and device == "cpu":
        return os.path.join(HERE, "requirements-windows-cpu.txt")
    raise SetupError(f"No pinned package set for {sys.platform} + {device}. Supported: Linux x86-64 with an NVIDIA "
                     "GPU, and Windows on CPU (slow; for testing).")


def install(home: str, device: str = "cuda", log=print, run=None) -> None:
    run = run or (lambda cmd: subprocess.run(cmd, check=True))
    lock = requirements_for(device)
    info = installed(home)
    if info and info["requirements"] == os.path.basename(lock):
        log("GPT-SoVITS is already installed")
        return
    os.makedirs(home, exist_ok=True)
    stamp = os.path.join(home, "installed.json")
    if os.path.exists(stamp):
        os.remove(stamp)

    repo = repo_dir(home)
    if not os.path.isdir(repo):
        log(f"Downloading GPT-SoVITS {RELEASE} ({COMMIT[:12]})")
        tmp = os.path.join(home, "source.part")
        shutil.rmtree(tmp, ignore_errors=True)
        with urllib.request.urlopen(SOURCE_URL, timeout=300) as r:
            with tarfile.open(fileobj=io.BytesIO(r.read())) as tar:
                if hasattr(tarfile, "data_filter"):
                    tar.extractall(tmp, filter="data")
                else:
                    tar.extractall(tmp)
        os.replace(os.path.join(tmp, os.path.basename(repo)), repo)
        shutil.rmtree(tmp, ignore_errors=True)

    log(f"Downloading {MODEL_VERSION} weights (1.4 GB)")
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(_fetch, rel, os.path.join(repo, "GPT_SoVITS", rel), sha) for rel, sha in WEIGHTS.items()]
        jobs.append(pool.submit(_fetch, NLTK[0], os.path.join(home, NLTK[0]), NLTK[1]))
        for j in jobs:
            j.result()

    log("Creating the Python environment")
    uv = _uv(home, run)
    venv = os.path.join(home, "venv")
    if not os.path.isfile(venv_python(home)):
        run([uv, "venv", "-q", "--python", PYTHON, venv])
    run([uv, "pip", "install", "-q", "--python", venv_python(home), "--torch-backend",
         "cu128" if device == "cuda" else "cpu", "-r", lock])
    with zipfile.ZipFile(os.path.join(home, NLTK[0])) as z:
        z.extractall(venv)  # <venv>/nltk_data is on NLTK's default search path

    with open(stamp, "w", encoding="utf-8") as f:
        json.dump(_stamp(lock), f, indent=2)
    log("GPT-SoVITS installed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = ap.parse_args()
    try:
        install(a.home, a.device)
    except SetupError as e:
        sys.exit(f"error: {e}")
