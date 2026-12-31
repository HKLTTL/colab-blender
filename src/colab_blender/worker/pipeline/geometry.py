"""Geometry stages: join, cleanup, normalise scale/origin, retopology (decimate / voxel remesh)."""

from __future__ import annotations

import bmesh
import bpy
from mathutils import Matrix, Vector

from .util import log, select, tri_count, world_bounds


def join(objs, name: str):
    if len(objs) > 1:
        select(objs)
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active if len(objs) > 1 else objs[0]
    ob.name = name
    ob.data.name = name
    return ob


def cleanup(objs, merge_distance: float) -> dict:
    """Merge doubles, drop loose/degenerate geometry, make normals consistent."""
    stats = {"merged_verts": 0, "removed_loose": 0}
    for ob in objs:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        n0 = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_distance)
        stats["merged_verts"] += n0 - len(bm.verts)
        bmesh.ops.dissolve_degenerate(bm, dist=merge_distance * 0.1, edges=bm.edges)
        loose_e = [e for e in bm.edges if not e.link_faces]
        loose_v = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in loose_v if v.is_valid], context="VERTS")
        stats["removed_loose"] += len(loose_v)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        me.update()
    log(f"Cleanup: merged {stats['merged_verts']} verts, removed {stats['removed_loose']} loose")
    return stats


def triangulate(objs) -> None:
    """Triangulate before baking so the tangent basis used by the normal map matches every engine."""
    for ob in objs:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.to_mesh(ob.data)
        bm.free()
        ob.data.update()


def normalise(objs, target_size_m: float | None, origin: str) -> None:
    """Scale so the longest side == target_size_m, then put the origin where engines expect it."""
    lo, hi = world_bounds(objs)
    size = hi - lo
    longest = max(size)
    if target_size_m and longest > 0:
        s = target_size_m / longest
        for ob in objs:
            ob.matrix_world = Matrix.Scale(s, 4) @ ob.matrix_world
        bpy.context.view_layer.update()
        log(f"Scaled by {s:.4f} -> longest side {target_size_m} m")
        lo, hi = world_bounds(objs)
    if origin == "keep":
        return
    pivot = (lo + hi) / 2
    if origin == "bottom_center":
        pivot.z = lo.z
    for ob in objs:
        ob.matrix_world = Matrix.Translation(-pivot) @ ob.matrix_world
    bpy.context.view_layer.update()
    # Bake transforms into mesh data so exported nodes have identity transforms at the origin.
    select(objs)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for ob in objs:
        ob.location = Vector((0, 0, 0))


def decimate_to(ob, target_tris: int) -> None:
    cur = tri_count(ob)
    if cur <= target_tris:
        return
    m = ob.modifiers.new("Decimate", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = max(0.0005, target_tris / cur)
    m.use_collapse_triangulate = True
    select([ob])
    bpy.ops.object.modifier_apply(modifier=m.name)
    log(f"Decimated {ob.name}: {cur} -> {tri_count(ob)} tris")


def make_lowpoly(hi, target_tris: int, method: str):
    """Duplicate `hi` and reduce it. Returns the low-poly object; `hi` stays untouched for baking."""
    select([hi])
    bpy.ops.object.duplicate()
    lo = bpy.context.view_layer.objects.active
    base = hi.name
    hi.name = base + "_high"
    lo.name = base
    lo.data = lo.data.copy()
    if method == "remesh":
        dims = max(lo.dimensions)
        # Voxel size so the remeshed surface has roughly 4x the target polycount before decimation.
        lo.data.remesh_voxel_size = max(dims / 400.0, (dims * dims * 6 / (target_tris * 4)) ** 0.5 / 1.5)
        select([lo])
        bpy.ops.object.voxel_remesh()
        log(f"Voxel remesh ({lo.data.remesh_voxel_size:.4f} m) -> {tri_count(lo)} tris")
    decimate_to(lo, target_tris)
    return lo
