"""Cycles device selection: OptiX -> CUDA -> other GPU backends -> CPU."""

from __future__ import annotations

import bpy

from .util import log

PREFERRED = ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL")


def setup_cycles(scene, prefer: str | None = None) -> str:
    """Enable the best GPU backend for Cycles. Returns the backend name used ('CPU' if none)."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    order = ((prefer.upper(),) if prefer else ()) + PREFERRED
    for backend in order:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue  # backend not compiled into this build
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if not gpus:
            continue
        for d in prefs.devices:
            d.use = d.type == backend
        scene.cycles.device = "GPU"
        log(f"Cycles device: {backend} ({', '.join(d.name for d in gpus)})")
        return backend
    prefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
    log("Cycles device: CPU (no supported GPU found)")
    return "CPU"
