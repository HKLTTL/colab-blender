"""Shared helpers for the in-Blender pipeline. Runs inside Blender's Python."""

from __future__ import annotations

import math
import time

import bpy
from mathutils import Vector

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[blender {time.time() - _T0:7.1f}s] {msg}", flush=True)


def call_op(op, **kwargs):
    """Call a bpy operator, dropping kwargs this Blender version doesn't know.

    Keeps the pipeline working across Blender LTS releases where exporter
    options get renamed or removed.
    """
    props = {p.identifier for p in op.get_rna_type().properties}
    dropped = sorted(k for k in kwargs if k not in props)
    if dropped:
        log(f"  (ignoring unsupported {op.idname_py()} options: {', '.join(dropped)})")
    return op(**{k: v for k, v in kwargs.items() if k in props})


def deselect_all() -> None:
    for ob in bpy.context.view_layer.objects:
        if ob is not None:
            ob.select_set(False)


def select(objs, active=None) -> None:
    deselect_all()
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


def ensure_object_mode() -> None:
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def mesh_objects(scene=None):
    scene = scene or bpy.context.scene
    return [ob for ob in scene.objects if ob.type == "MESH"]


def world_bounds(objs):
    """(min, max) corners of the world-space bounding box of objects."""
    lo = Vector((math.inf,) * 3)
    hi = Vector((-math.inf,) * 3)
    for ob in objs:
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    if lo.x == math.inf:
        return Vector((0, 0, 0)), Vector((0, 0, 0))
    return lo, hi


def tri_count(ob) -> int:
    me = ob.data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


def total_tris(objs) -> int:
    return sum(tri_count(o) for o in objs if o.type == "MESH")
