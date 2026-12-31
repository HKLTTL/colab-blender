"""Build the scene from the job source: an agent-written bpy script, or imported files."""

from __future__ import annotations

import math
import os
import runpy

import bpy

from . import cbkit
from .util import call_op, log

GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD"}


def empty_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def run_script(path: str, params: dict, asset_name: str) -> None:
    log(f"Running build script {os.path.basename(path)}")
    init_globals = {
        "PARAMS": params or {},
        "ASSET_NAME": asset_name,
        "cbkit": cbkit,
        "__file__": path,
    }
    ns = runpy.run_path(path, init_globals=init_globals, run_name="__cb_build__")
    # Optional convention: a build(params) function instead of top-level code.
    if callable(ns.get("build")):
        ns["build"](params or {})


def import_file(path: str) -> None:
    ext = os.path.splitext(path)[1].lower()
    log(f"Importing {os.path.basename(path)}")
    if ext == ".obj":
        call_op(bpy.ops.wm.obj_import, filepath=path)
    elif ext == ".fbx":
        call_op(bpy.ops.import_scene.fbx, filepath=path, use_image_search=True)
    elif ext in (".glb", ".gltf", ".vrm"):
        call_op(bpy.ops.import_scene.gltf, filepath=path)
    elif ext == ".ply":
        call_op(bpy.ops.wm.ply_import, filepath=path)
    elif ext == ".stl":
        call_op(bpy.ops.wm.stl_import, filepath=path)
    elif ext in (".usd", ".usda", ".usdc", ".usdz"):
        call_op(bpy.ops.wm.usd_import, filepath=path)
    elif ext == ".abc":
        call_op(bpy.ops.wm.alembic_import, filepath=path)
    elif ext == ".dae" and hasattr(bpy.ops.wm, "collada_import"):
        call_op(bpy.ops.wm.collada_import, filepath=path)
    elif ext == ".blend":
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for ob in dst.objects:
            if ob is not None:
                bpy.context.scene.collection.objects.link(ob)
    else:
        raise ValueError(f"Unsupported import format: {ext}")


def import_generated(path: str, material: dict | None = None) -> None:
    """Generated meshes (TripoSR PLY with vertex colours, Hunyuan GLB untextured)."""
    import_file(path)
    for ob in bpy.context.scene.objects:
        if ob.type != "MESH":
            continue
        if material:  # explicit override, e.g. {"color": "#8a8f98", "roughness": 0.4, "metallic": 1}
            cbkit.assign(ob, cbkit.pbr("generated", **material))
        elif ob.data.color_attributes and not ob.data.materials:
            ob.data.materials.clear()
            ob.data.materials.append(vertex_color_material(ob.data.color_attributes[0].name))


def rotate_all(objs, degrees) -> None:
    """Fix the up-axis of imported/generated meshes: rotation in degrees about X, Y, Z (world)."""
    from mathutils import Euler

    m = Euler([math.radians(a) for a in degrees], "XYZ").to_matrix().to_4x4()
    for ob in objs:
        ob.matrix_world = m @ ob.matrix_world
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def vertex_color_material(attr_name: str):
    mat = bpy.data.materials.new("vertex_color")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = attr_name
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.7
    return mat


def to_mesh_only() -> None:
    """Drop cameras/lights/hidden helpers and bake every remaining geometry object to a plain mesh."""
    scene = bpy.context.scene
    for ob in list(scene.objects):
        if ob.type not in GEOMETRY_TYPES | {"EMPTY"} or ob.hide_render:
            bpy.data.objects.remove(ob, do_unlink=True)
    geo = [ob for ob in scene.objects if ob.type in GEOMETRY_TYPES]
    if not geo:
        raise RuntimeError("Source produced no geometry (no mesh/curve/text objects in the scene).")
    for ob in geo:
        ob.hide_set(False)
        ob.hide_viewport = False
    # Make data single-user so applying modifiers/transforms can't leak across instances.
    bpy.ops.object.select_all(action="DESELECT")
    for ob in geo:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = geo[0]
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.convert(target="MESH")  # applies modifiers, converts curves/text
    meshes = [ob for ob in scene.objects if ob.type == "MESH"]
    # Un-parent while keeping transforms, then delete leftover empties.
    for ob in meshes:
        if ob.parent:
            mw = ob.matrix_world.copy()
            ob.parent = None
            ob.matrix_world = mw
    for ob in list(scene.objects):
        if ob.type != "MESH":
            bpy.data.objects.remove(ob, do_unlink=True)
    for ob in meshes:
        ob.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    log(f"Source geometry: {len(meshes)} mesh object(s)")


def apply_shading(objs, mode: str) -> None:
    if mode == "keep":
        return
    for ob in objs:
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        if mode == "flat":
            bpy.ops.object.shade_flat()
        elif mode == "smooth":
            bpy.ops.object.shade_smooth()
        elif mode == "auto":
            if hasattr(bpy.ops.object, "shade_smooth_by_angle"):
                bpy.ops.object.shade_smooth_by_angle(angle=math.radians(35))
            else:  # pre-4.1
                bpy.ops.object.shade_smooth()
                ob.data.use_auto_smooth = True
                ob.data.auto_smooth_angle = math.radians(35)
