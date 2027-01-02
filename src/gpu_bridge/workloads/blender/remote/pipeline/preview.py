"""Studio preview renders in Cycles: beauty shot, orthographic views, wireframe, turntable video."""

from __future__ import annotations

import math
import os

import bpy
from mathutils import Vector

from .util import log, world_bounds


def _bg_world(scene, bg_linear, hdri: str, strength: float = 1.0):
    """HDRI lighting from Blender's bundled studio lights; camera rays see a flat background colour."""
    world = bpy.data.worlds.new("gb_world")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    path = os.path.join(bpy.utils.system_resource("DATAFILES"), "studiolights", "world", f"{hdri}.exr")
    env.image = bpy.data.images.load(path, check_existing=True)
    light_bg = nt.nodes.new("ShaderNodeBackground")
    light_bg.inputs["Strength"].default_value = strength
    flat_bg = nt.nodes.new("ShaderNodeBackground")
    flat_bg.inputs["Color"].default_value = (*bg_linear, 1)
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    L = nt.links.new
    L(env.outputs["Color"], light_bg.inputs["Color"])
    L(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    L(light_bg.outputs["Background"], mix.inputs[1])
    L(flat_bg.outputs["Background"], mix.inputs[2])
    L(mix.outputs["Shader"], out.inputs["Surface"])


def _key_light(lo, hi):
    size = max(hi - lo)
    data = bpy.data.lights.new("gb_key", "AREA")
    data.energy = 80 * size * size
    data.size = size * 1.5
    ob = bpy.data.objects.new("gb_key", data)
    bpy.context.scene.collection.objects.link(ob)
    center = (lo + hi) / 2
    ob.location = center + Vector((size * 1.6, -size * 1.6, size * 2.2))
    ob.rotation_euler = (center - ob.location).to_track_quat("-Z", "Y").to_euler()
    return ob


def _ground(lo, hi):
    size = max(hi - lo)
    bpy.ops.mesh.primitive_plane_add(size=size * 40, location=(0, 0, lo.z))
    plane = bpy.context.active_object
    plane.name = "gb_ground"
    plane.is_shadow_catcher = True
    return plane


def _camera(scene, lo, hi, view: str):
    center = (lo + hi) / 2
    size = hi - lo
    radius = max(size.length / 2, 1e-3)
    cam_data = bpy.data.cameras.new(f"gb_cam_{view}")
    cam = bpy.data.objects.new(f"gb_cam_{view}", cam_data)
    scene.collection.objects.link(cam)
    dirs = {
        "front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "right": Vector((1, 0, 0)),
        "left": Vector((-1, 0, 0)), "top": Vector((0, 0, 1)),
    }
    aspect = scene.render.resolution_x / scene.render.resolution_y
    if view in dirs:
        cam_data.type = "ORTHO"
        d = dirs[view]
        extent = [abs(c) for c in size]
        if view in ("front", "back"):
            w, h = extent[0], extent[2]
        elif view in ("left", "right"):
            w, h = extent[1], extent[2]
        else:
            w, h = extent[0], extent[1]
        cam_data.ortho_scale = max(w, h * aspect) * 1.15
        cam.location = center + d * radius * 4
    else:  # 3/4 perspective
        cam_data.lens = 50
        az, el = math.radians(35), math.radians(22)  # front-right, slightly above
        d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        # The sensor fits the wider image side, so the narrower side has the smaller field of view.
        half = math.atan(math.tan(cam_data.angle / 2) / max(aspect, 1 / aspect))
        dist = radius / math.sin(half) * 1.05
        cam.location = center + d.normalized() * dist
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_start = radius * 0.01
    cam_data.clip_end = radius * 100
    return cam


def _wire_overlay(objs):
    mat = bpy.data.materials.new("gb_wire")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.02, 0.02, 0.025, 1)
    clay = bpy.data.materials.new("gb_clay")
    clay.use_nodes = True
    clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.32, 0.32, 0.34, 1)
    created = []
    for ob in objs:
        w = ob.copy()
        w.data = ob.data.copy()
        bpy.context.scene.collection.objects.link(w)
        w.data.materials.clear()
        w.data.materials.append(mat)
        dims = max(ob.dimensions)
        m = w.modifiers.new("wire", "WIREFRAME")
        m.thickness = dims * 0.0025
        m.use_relative_offset = False
        m.use_even_offset = True
        created.append(w)
    saved = {ob.name: list(ob.data.materials) for ob in objs}
    for ob in objs:
        ob.data.materials.clear()
        ob.data.materials.append(clay)
    return created, saved


def _restore_materials(objs, saved):
    for ob in objs:
        ob.data.materials.clear()
        for m in saved[ob.name]:
            ob.data.materials.append(m)


def _set_still(scene, path):
    scene.render.filepath = path
    s = scene.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = "IMAGE"
    s.file_format = "PNG"
    s.color_mode = "RGB"


def render_previews(objs, out_dir: str, cfg: dict) -> dict:
    scene = bpy.context.scene
    os.makedirs(out_dir, exist_ok=True)
    res = int(cfg.get("resolution", 1600))
    samples = int(cfg.get("samples", 128))
    bg = cfg.get("background_linear", (0.18, 0.18, 0.19))
    scene.render.resolution_x = res
    scene.render.resolution_y = int(res * 0.75)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.view_settings.view_transform = "AgX" if "AgX" in [
        v.identifier for v in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    scene.view_settings.look = "None"

    lo, hi = world_bounds(objs)
    _bg_world(scene, bg, cfg.get("hdri", "studio"))
    _key_light(lo, hi)
    _ground(lo, hi)
    files = {}

    if cfg.get("beauty", True):
        cam = _camera(scene, lo, hi, "persp")
        scene.camera = cam
        p = os.path.join(out_dir, "beauty.png")
        _set_still(scene, p)
        log(f"Rendering beauty ({scene.render.resolution_x}x{scene.render.resolution_y}, {samples} spp)")
        bpy.ops.render.render(write_still=True)
        files["beauty"] = p

    if cfg.get("views", True):
        vdir = os.path.join(out_dir, "views")
        os.makedirs(vdir, exist_ok=True)
        scene.render.resolution_x = scene.render.resolution_y = 768
        scene.cycles.samples = max(16, samples // 4)
        for v in ("front", "right", "back", "top"):
            scene.camera = _camera(scene, lo, hi, v)
            p = os.path.join(vdir, f"{v}.png")
            _set_still(scene, p)
            bpy.ops.render.render(write_still=True)
            files[f"view_{v}"] = p
        log("Rendered orthographic views")

    if cfg.get("wireframe", True):
        scene.render.resolution_x = 1200
        scene.render.resolution_y = 900
        scene.cycles.samples = max(16, samples // 4)
        scene.camera = _camera(scene, lo, hi, "persp")
        wires, saved = _wire_overlay(objs)
        p = os.path.join(out_dir, "wireframe.png")
        _set_still(scene, p)
        bpy.ops.render.render(write_still=True)
        files["wireframe"] = p
        for w in wires:
            bpy.data.objects.remove(w, do_unlink=True)
        _restore_materials(objs, saved)
        log("Rendered wireframe")

    frames = int(cfg.get("turntable_frames", 0))
    if frames > 0:
        files["turntable"] = _turntable(scene, objs, lo, hi, frames, samples, out_dir)
    return files


def _turntable(scene, objs, lo, hi, frames, samples, out_dir):
    pivot = bpy.data.objects.new("gb_turntable", None)
    scene.collection.objects.link(pivot)
    for ob in objs:
        ob.parent = pivot
    pivot.rotation_euler = (0, 0, 0)
    pivot.keyframe_insert("rotation_euler", index=2, frame=1)
    pivot.rotation_euler = (0, 0, math.radians(360) * frames / (frames + 1))
    pivot.keyframe_insert("rotation_euler", index=2, frame=frames)
    if pivot.animation_data and pivot.animation_data.action:
        fcurves = getattr(pivot.animation_data.action, "fcurves", None)
        for fc in fcurves or []:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 24
    scene.render.resolution_x, scene.render.resolution_y = 1280, 960
    scene.cycles.samples = max(16, samples // 4)
    scene.camera = _camera(scene, lo, hi, "persp")
    s = scene.render.image_settings
    path = os.path.join(out_dir, "turntable.mp4")
    try:
        if hasattr(s, "media_type"):
            s.media_type = "VIDEO"
        s.file_format = "FFMPEG"
        ff = scene.render.ffmpeg
        ff.format = "MPEG4"
        ff.codec = "H264"
        ff.constant_rate_factor = "HIGH"
        scene.render.filepath = path
        log(f"Rendering turntable ({frames} frames)")
        bpy.ops.render.render(animation=True)
    except (TypeError, RuntimeError) as e:  # build without ffmpeg: fall back to PNG frames
        log(f"  video output unavailable ({e}); writing PNG frames")
        frames_dir = os.path.join(out_dir, "turntable")
        os.makedirs(frames_dir, exist_ok=True)
        _set_still(scene, os.path.join(frames_dir, "frame_"))
        bpy.ops.render.render(animation=True)
        path = frames_dir
    scene.frame_set(1)
    for ob in objs:
        mw = ob.matrix_world.copy()
        ob.parent = None
        ob.matrix_world = mw
    return path
