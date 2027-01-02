"""Installs the pinned GPT-SoVITS runtime in its own venv and synthesises one line to speech.wav."""

from __future__ import annotations

import json
import os
import urllib.error

from . import setup

INFER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "infer.py")


def run(task) -> dict:
    home = os.path.join(task.install_dir, "gpt-sovits")
    task.stage("install_gpt_sovits")
    try:
        setup.install(home, "cuda", task.log, task.run)
    except (setup.SetupError, urllib.error.URLError, OSError) as e:
        raise task.error("SETUP_FAILED", f"GPT-SoVITS setup failed: {e}", "See the job log.") from e

    req = dict(task.job["tts"], out=os.path.join(task.out_dir, "speech.wav"))
    for key in ("ref_audio", "gpt_weights", "sovits_weights"):
        if req.get(key):
            req[key] = os.path.join(task.in_dir, req[key])
    req_path, res_path = os.path.join(task.in_dir, "_request.json"), os.path.join(task.in_dir, "_result.json")
    with open(req_path, "w", encoding="utf-8") as f:
        json.dump(req, f)
    task.stage("synthesize")
    task.run([setup.venv_python(home), INFER, "--repo", setup.repo_dir(home), "--device", "cuda",
              "--request", req_path, "--result", res_path], check=False)
    if not os.path.exists(res_path):
        raise task.error("SYNTHESIS_FAILED", "The inference process stopped without a result", "See the job log.")
    with open(res_path, encoding="utf-8") as f:
        res = json.load(f)
    if not res.pop("ok"):
        raise task.error(res["code"], res["message"])
    return res
