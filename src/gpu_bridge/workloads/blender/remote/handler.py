"""Installs Blender when the host has none, optionally generates a mesh, and runs the pipeline inside Blender.

Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

PIPELINE_MAIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline", "main.py")
NOISE = re.compile(r"^(Fra:\d+|\s*\| ?Sample|.*Remaining:|.*Synchronizing|.*Updating |.*Loading render kernels)")
DOWNLOADS = "https://download.blender.org/release"


def run(task) -> dict:
    task.reporter.noise = NOISE
    job = task.job
    blender = job.get("blender")
    if not blender:
        task.stage("install_blender")
        blender = install_blender(job["blender_version"], task)
    src = job["source"]
    if src["type"] == "generate":
        task.stage("generate")
        from .generate import generate_mesh  # heavy dependencies, imported lazily

        mesh = generate_mesh(src, task.in_dir, os.path.join(task.out_dir, "generation"), task.log)
        src["generated_mesh"] = os.path.relpath(mesh, task.in_dir)
    if not job.get("cycles_device") and task.gpu and sys.platform == "linux":
        job["cycles_device"] = "OPTIX" if optix_available() else "CUDA"

    os.makedirs(task.out_dir, exist_ok=True)
    job_path = os.path.join(task.out_dir, "job.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)
    task.stage("blender")
    code = task.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", PIPELINE_MAIN,
                     "--", "--job", job_path, "--in-dir", task.in_dir, "--out-dir", task.out_dir], check=False)
    report = {}
    report_path = os.path.join(task.out_dir, "report.json")
    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    if code != 0:
        raise task.error("PIPELINE_ERROR", report.get("error") or f"Blender exited with code {code}",
                         "The job log has the Blender traceback. For script sources, fix the build script.")
    lod0, checks = report.get("lod0", {}), report.get("checks", [])
    return {"passed": report.get("passed"), "triangles": lod0.get("triangles"), "dimensions_m": lod0.get("dimensions_m"),
            "failed_checks": [c["id"] for c in checks if c["status"] == "fail"],
            "warnings": [c["id"] for c in checks if c["status"] == "warn"]}


def optix_available() -> bool:
    try:
        return "libnvoptix.so" in subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_blender(series: str, task) -> str:
    """The latest patch release of `series`, for Linux x86-64."""
    index = task.http_get(f"{DOWNLOADS}/Blender{series}/").decode()
    found = set(re.findall(rf"blender-({re.escape(series)}\.\d+)-linux-x64\.tar\.xz", index))
    if not found:
        raise task.error("BLENDER_DOWNLOAD", f"No Linux build found for Blender {series}",
                         "Check GPU_BRIDGE_BLENDER_VERSION or input.blender_version.")
    version = max(found, key=lambda v: [int(x) for x in v.split(".")])
    target = os.path.join(task.install_dir, f"blender-{version}-linux-x64")
    exe = os.path.join(target, "blender")
    if os.path.exists(exe):
        task.log(f"Blender {version} is already installed")
        return exe
    task.log(f"Installing Blender {version}")
    task.run(["bash", "-lc", "apt-get -qq update >/dev/null 2>&1; DEBIAN_FRONTEND=noninteractive "
              "apt-get -qq install -y libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 "
              "libsm6 libegl1 >/dev/null 2>&1 || true"], check=False)
    tarball = target + ".tar.xz"
    partial = target + ".part"
    task.download(f"{DOWNLOADS}/Blender{series}/blender-{version}-linux-x64.tar.xz", tarball)
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    task.run(["tar", "-xf", tarball, "-C", partial, "--strip-components=1"])
    os.replace(partial, target)
    os.remove(tarball)
    return exe
