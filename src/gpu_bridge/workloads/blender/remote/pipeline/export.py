"""LOD generation and exporters (GLB/glTF, FBX, USD/USDZ, OBJ, STL, PLY, .blend)."""

from __future__ import annotations

import os

import bpy

from .util import call_op, log, select, tri_count


def make_lods(objs, ratios: list[float], name: str) -> dict[int, list]:
    """Returns {lod_index: [objects]}; LOD0 is the input objects (renamed with _LOD0 suffix later)."""
    lods = {0: objs}
    for i, ratio in enumerate(ratios[1:], start=1):
        copies = []
        for ob in objs:
            select([ob])
            bpy.ops.object.duplicate()
            c = bpy.context.view_layer.objects.active
            c.data = c.data.copy()
            m = c.modifiers.new("LOD", "DECIMATE")
            m.decimate_type = "COLLAPSE"
            m.ratio = ratio
            m.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier=m.name)
            c.name = f"{ob.name}_LOD{i}"
            copies.append(c)
        lods[i] = copies
        log(f"LOD{i} (ratio {ratio}): {sum(tri_count(c) for c in copies)} tris")
    return lods


def _gltf(path, fmt, draco):
    call_op(bpy.ops.export_scene.gltf, filepath=path, export_format=fmt, use_selection=True,
            export_apply=True, export_yup=True, export_texcoords=True, export_normals=True,
            export_tangents=True, export_materials="EXPORT", export_image_format="AUTO",
            export_draco_mesh_compression_enable=draco, export_cameras=False, export_lights=False,
            export_extras=False, export_animations=False)


def _fbx(path):
    call_op(bpy.ops.export_scene.fbx, filepath=path, use_selection=True, object_types={"MESH", "EMPTY"},
            apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS", axis_forward="-Z", axis_up="Y",
            use_mesh_modifiers=True, mesh_smooth_type="FACE", use_tspace=True, add_leaf_bones=False,
            path_mode="COPY", embed_textures=True, bake_anim=False)


def _usd(path):
    call_op(bpy.ops.wm.usd_export, filepath=path, selected_objects_only=True, export_materials=True,
            generate_preview_surface=True, export_textures=True, export_textures_mode="NEW",
            overwrite_textures=True, export_uvmaps=True, export_normals=True, export_animation=False,
            relative_paths=True, convert_orientation=True, export_global_forward_selection="NEGATIVE_Z",
            export_global_up_selection="Y")


def _obj(path):
    call_op(bpy.ops.wm.obj_export, filepath=path, export_selected_objects=True, export_materials=True,
            export_uv=True, export_normals=True, apply_modifiers=True, path_mode="COPY",
            forward_axis="NEGATIVE_Z", up_axis="Y")


def _stl(path):
    call_op(bpy.ops.wm.stl_export, filepath=path, export_selected_objects=True, apply_modifiers=True,
            ascii_format=False)


def _ply(path):
    call_op(bpy.ops.wm.ply_export, filepath=path, export_selected_objects=True, apply_modifiers=True,
            export_uv=True, export_normals=True, export_colors="SRGB")


def export_all(lods: dict[int, list], formats: list[str], name: str, model_dir: str,
               draco: bool = False) -> dict[str, list[str]]:
    os.makedirs(model_dir, exist_ok=True)
    files: dict[str, list[str]] = {}
    lod0 = lods[0]
    all_lods = [o for objs in lods.values() for o in objs]
    multi = len(lods) > 1

    def add(fmt, path):
        files.setdefault(fmt, []).append(os.path.relpath(path, os.path.dirname(model_dir)).replace("\\", "/"))

    # FBX/USD use the _LODn naming convention so Unity/Unreal build LOD groups automatically.
    if multi:
        for i, objs in lods.items():
            for ob in objs:
                base = ob.name.rsplit("_LOD", 1)[0]
                ob.name = f"{base}_LOD{i}"

    for fmt in formats:
        log(f"Exporting {fmt}")
        if fmt in ("glb", "gltf"):
            ext = "glb" if fmt == "glb" else "gltf"
            gfmt = "GLB" if fmt == "glb" else "GLTF_SEPARATE"
            sub = model_dir if fmt == "glb" else os.path.join(model_dir, "gltf")
            os.makedirs(sub, exist_ok=True)
            for i, objs in lods.items():
                select(objs)
                p = os.path.join(sub, f"{name}.{ext}" if i == 0 else f"{name}_LOD{i}.{ext}")
                _gltf(p, gfmt, draco)
                add(fmt, p)
        elif fmt == "fbx":
            select(all_lods)
            p = os.path.join(model_dir, f"{name}.fbx")
            _fbx(p)
            add(fmt, p)
        elif fmt in ("usdz", "usd"):
            sub = model_dir if fmt == "usdz" else os.path.join(model_dir, "usd")
            os.makedirs(sub, exist_ok=True)
            select(lod0)
            p = os.path.join(sub, f"{name}.{'usdz' if fmt == 'usdz' else 'usdc'}")
            _usd(p)
            add(fmt, p)
        elif fmt == "obj":
            sub = os.path.join(model_dir, "obj")
            os.makedirs(sub, exist_ok=True)
            select(lod0)
            p = os.path.join(sub, f"{name}.obj")
            _obj(p)
            add(fmt, p)
        elif fmt == "stl":
            select(lod0)
            p = os.path.join(model_dir, f"{name}.stl")
            _stl(p)
            add(fmt, p)
        elif fmt == "ply":
            select(lod0)
            p = os.path.join(model_dir, f"{name}.ply")
            _ply(p)
            add(fmt, p)
        elif fmt == "blend":
            p = os.path.join(model_dir, f"{name}.blend")
            try:
                bpy.ops.file.pack_all()
            except RuntimeError as e:
                log(f"  pack_all: {e}")
            bpy.ops.wm.save_as_mainfile(filepath=p, copy=True, compress=True)
            add(fmt, p)
        else:
            raise ValueError(f"Unknown export format {fmt}")
    return files
