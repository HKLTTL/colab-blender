"""UV unwrapping and GPU texture baking to a single PBR material.

Approach (the usual game-asset workflow):
  * a fresh non-overlapping UV map ("bake UV") is unwrapped on the target mesh(es);
  * each PBR channel is baked with the *emission trick*: the channel's input is
    routed through an Emission shader and baked with type EMIT, which yields
    exact albedo/roughness/metallic values independent of lighting;
  * normal and AO are baked with Cycles' native NORMAL / AO passes;
  * with a separate high-poly source, all bakes are selected-to-active (high -> low);
  * channels that come out uniform collapse to plain material values;
  * the target gets one clean Principled BSDF that glTF/FBX/USD exporters understand.
"""

from __future__ import annotations

import math
import os

import bpy
import numpy as np

from .util import call_op, log, select

COLOR_MAPS = {"basecolor", "emission"}
EMIT_CHANNELS = {
    "basecolor": "Base Color",
    "roughness": "Roughness",
    "metallic": "Metallic",
    "emission": "Emission Color",
    "alpha": "Alpha",
}
DEFAULTS = {"basecolor": (0.8, 0.8, 0.8, 1), "roughness": 0.5, "metallic": 0.0, "emission": (0, 0, 0, 1), "alpha": 1.0}
BAKE_UV = "cb_bake_uv"


# ----------------------------------------------------------------------------- analysis

def default_material():
    mat = bpy.data.materials.get("cb_default") or bpy.data.materials.new("cb_default")
    mat.use_nodes = True
    return mat


def ensure_materials(objs) -> None:
    for ob in objs:
        if not ob.data.materials or all(m is None for m in ob.data.materials):
            ob.data.materials.clear()
            ob.data.materials.append(default_material())
        else:
            for slot in ob.material_slots:
                if slot.material is None:
                    slot.material = default_material()
        for m in ob.data.materials:
            if m and not m.use_nodes:
                m.use_nodes = True


def _output_node(nt):
    outs = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"]
    for n in outs:
        if n.is_active_output:
            return n
    return outs[0] if outs else None


def _upstream(socket, seen=None):
    seen = set() if seen is None else seen
    for link in socket.links:
        n = link.from_node
        if n.name in seen:
            continue
        seen.add(n.name)
        yield n
        for s in n.inputs:
            yield from _upstream(s, seen)


def is_simple_material(mat) -> bool:
    """True if the material is a Principled BSDF fed only by image textures (already export-ready)."""
    if not mat or not mat.use_nodes:
        return True
    out = _output_node(mat.node_tree)
    if not out or not out.inputs["Surface"].links:
        return False
    bsdf = out.inputs["Surface"].links[0].from_node
    if bsdf.type != "BSDF_PRINCIPLED":
        return False
    allowed = {"TEX_IMAGE", "NORMAL_MAP", "UVMAP", "TEX_COORD", "MAPPING", "SEPARATE_COLOR", "SEPRGB", "REROUTE"}
    return all(n.type in allowed for s in bsdf.inputs for n in _upstream(s))


def bake_reasons(objs) -> list[str]:
    reasons = []
    mats = {m for ob in objs for m in ob.data.materials if m}
    for m in mats:
        if not is_simple_material(m):
            reasons.append(f"material '{m.name}' is procedural/non-standard")
    if any(not ob.data.uv_layers for ob in objs):
        reasons.append("mesh has no UVs")
    return reasons


def needs_alpha(objs) -> bool:
    for ob in objs:
        for m in ob.data.materials:
            if not m or not m.use_nodes:
                continue
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    a = n.inputs["Alpha"]
                    if a.links or a.default_value < 0.999:
                        return True
    return False


# ----------------------------------------------------------------------------- UVs

def smart_uv(objs, margin: float, name: str = BAKE_UV) -> None:
    """Unwrap a new UV map (made `active` but not `active_render`, so existing textures keep sampling the old one)."""
    for ob in objs:
        uv = ob.data.uv_layers.get(name) or ob.data.uv_layers.new(name=name)
        ob.data.uv_layers.active = uv
        if len(ob.data.uv_layers) == 1:
            uv.active_render = True
    select(objs)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    call_op(bpy.ops.uv.smart_project, angle_limit=math.radians(66), island_margin=margin,
            area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    call_op(bpy.ops.uv.pack_islands, margin=margin, rotate=True, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    log(f"UV unwrap ({name}) on {len(objs)} object(s)")


def finalize_uvs(objs, keep: str = BAKE_UV) -> None:
    """After baking, the bake UV becomes the only UV map, named 'UVMap'."""
    for ob in objs:
        layers = ob.data.uv_layers
        for uv in [u for u in layers if u.name != keep]:
            layers.remove(uv)
        if layers:
            layers[0].name = "UVMap"
            layers.active = layers[0]
            layers[0].active_render = True


# ----------------------------------------------------------------------------- channel routing

class _Router:
    """Temporarily rewires a material so a single PBR channel drives an Emission shader."""

    def __init__(self, mat):
        self.mat = mat
        self.nt = mat.node_tree
        self.tmp = []
        self.out = _output_node(self.nt)
        self.orig_from = None
        if self.out is None:
            self.out = self._new("ShaderNodeOutputMaterial")
        surf = self.out.inputs["Surface"]
        if surf.links:
            self.orig_from = surf.links[0].from_socket

    def _new(self, kind):
        n = self.nt.nodes.new(kind)
        self.tmp.append(n)
        return n

    def _channel(self, shader_node, channel):
        """Return (socket or None, constant) giving `channel` for the given shader node."""
        if shader_node is None:
            return None, DEFAULTS[channel]
        t = shader_node.type
        if t == "BSDF_PRINCIPLED":
            s = shader_node.inputs[EMIT_CHANNELS[channel]]
            if s.links:
                return s.links[0].from_socket, None
            v = s.default_value
            return None, (tuple(v) if hasattr(v, "__len__") else v)
        if t == "MIX_SHADER":
            fac = shader_node.inputs[0]
            a = self._from(shader_node.inputs[1])
            b = self._from(shader_node.inputs[2])
            mix = self._new("ShaderNodeMix")
            mix.data_type = "RGBA"
            if fac.links:
                self.nt.links.new(fac.links[0].from_socket, mix.inputs["Factor"])
            else:
                mix.inputs["Factor"].default_value = fac.default_value
            for sock_in, node in (("A", a), ("B", b)):
                s, c = self._channel(node, channel)
                target = [i for i in mix.inputs if i.name == sock_in and i.type == "RGBA"][0]
                if s is not None:
                    self.nt.links.new(s, target)
                else:
                    target.default_value = c if hasattr(c, "__len__") else (c, c, c, 1)
            return [o for o in mix.outputs if o.type == "RGBA"][0], None
        if t == "ADD_SHADER":
            return self._channel(self._from(shader_node.inputs[0]), channel)
        # Other BSDFs (Diffuse, Glossy, ...): best-effort mapping.
        if channel == "basecolor" and "Color" in shader_node.inputs:
            s = shader_node.inputs["Color"]
            return (s.links[0].from_socket, None) if s.links else (None, tuple(s.default_value))
        if channel == "roughness" and "Roughness" in shader_node.inputs:
            s = shader_node.inputs["Roughness"]
            return (s.links[0].from_socket, None) if s.links else (None, s.default_value)
        if channel == "metallic":
            return None, 1.0 if t in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC") else 0.0
        if channel == "emission" and t == "EMISSION":
            s = shader_node.inputs["Color"]
            return (s.links[0].from_socket, None) if s.links else (None, tuple(s.default_value))
        return None, DEFAULTS[channel]

    @staticmethod
    def _from(socket):
        return socket.links[0].from_node if socket.links else None

    def route(self, channel):
        shader = self.orig_from.node if self.orig_from is not None else None
        sock, const = self._channel(shader, channel)
        em = self._new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        if sock is not None:
            self.nt.links.new(sock, em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = const if hasattr(const, "__len__") else (const, const, const, 1)
        self.nt.links.new(em.outputs["Emission"], self.out.inputs["Surface"])

    def restore(self):
        for n in self.tmp:
            self.nt.nodes.remove(n)
        self.tmp.clear()
        if self.orig_from is not None:
            self.nt.links.new(self.orig_from, self.out.inputs["Surface"])


# ----------------------------------------------------------------------------- baking

def _new_image(name, size, colorspace):
    img = bpy.data.images.new(name, size, size, alpha=True)
    img.colorspace_settings.name = colorspace
    img.generated_color = (0, 0, 0, 0)
    return img


def _pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(-1, 4)


def _set_pixels(img, arr):
    img.pixels.foreach_set(arr.astype(np.float32).ravel())
    img.update()


def _finish_map(img, kind):
    """Fill uncovered pixels, force opaque. Returns (is_uniform, mean_rgb)."""
    px = _pixels(img)
    covered = px[:, 3] > 0.5
    if not covered.any():
        return True, (0.0, 0.0, 0.0)
    rgb = px[covered, :3]
    mean = rgb.mean(axis=0)
    uniform = float((rgb.max(axis=0) - rgb.min(axis=0)).max()) < (3 / 255)
    px[~covered, :3] = mean
    px[:, 3] = 1.0
    _set_pixels(img, px)
    return uniform, tuple(float(x) for x in mean)


def bake(targets, size: int, maps: list[str], name: str, tex_dir: str, high=None, samples: int = 16,
         cage_extrusion: float = 0.0, max_ray_distance: float = 0.0) -> dict:
    """Bake `maps` onto `targets` (bake UV must exist). Returns {map: path | constant}."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.bake.margin = max(4, size // 128)
    if hasattr(scene.render.bake, "margin_type"):
        scene.render.bake.margin_type = "EXTEND"
    s2a = high is not None
    sources = [high] if s2a else targets
    os.makedirs(tex_dir, exist_ok=True)

    # Image-node hosts: with high->low the low mesh gets a single fresh material.
    if s2a:
        host = bpy.data.materials.new(f"{name}_bake_host")
        host.use_nodes = True
        for ob in targets:
            ob.data.materials.clear()
            ob.data.materials.append(host)
        host_mats = [host]
    else:
        host_mats = list({m for ob in targets for m in ob.data.materials if m})
    src_mats = list({m for ob in sources for m in ob.data.materials if m})

    img_nodes = {}
    for m in host_mats:
        n = m.node_tree.nodes.new("ShaderNodeTexImage")
        n.name = "cb_bake_target"
        img_nodes[m.name] = n

    if s2a:
        select([high, *targets], active=targets[0])
    else:
        select(targets)

    want_alpha = "alpha" in maps or needs_alpha(sources)
    order = [m for m in ("basecolor", "roughness", "metallic", "normal", "ao", "emission") if m in maps]
    if want_alpha and "basecolor" in order:
        order.insert(order.index("basecolor") + 1, "alpha")

    results, images = {}, {}
    for kind in order:
        colorspace = "sRGB" if kind in COLOR_MAPS else "Non-Color"
        img = _new_image(f"{name}_{kind}", size, colorspace)
        images[kind] = img
        for m in host_mats:
            node = img_nodes[m.name]
            node.image = img
            m.node_tree.nodes.active = node
            node.select = True

        routers = []
        if kind in EMIT_CHANNELS:
            routers = [_Router(m) for m in src_mats]
            for r in routers:
                r.route(kind)
            bake_type, scene.cycles.samples = "EMIT", max(4, min(samples, 16))
        elif kind == "normal":
            bake_type, scene.cycles.samples = "NORMAL", max(4, min(samples, 16))
        else:  # ao
            bake_type, scene.cycles.samples = "AO", max(32, samples * 4)
        log(f"Baking {kind} ({bake_type}, {size}px{', high->low' if s2a else ''})")
        try:
            call_op(bpy.ops.object.bake, type=bake_type, use_selected_to_active=s2a,
                    cage_extrusion=cage_extrusion, max_ray_distance=max_ray_distance,
                    margin=scene.render.bake.margin, use_clear=False, normal_space="TANGENT",
                    target="IMAGE_TEXTURES", save_mode="INTERNAL")
        finally:
            for r in routers:
                r.restore()

        uniform, mean = _finish_map(img, kind)
        if kind == "normal":
            flat = abs(mean[0] - 0.5) < 0.02 and abs(mean[1] - 0.5) < 0.02 and mean[2] > 0.97
            uniform = uniform and flat
        if uniform and kind != "alpha":
            results[kind] = mean[0] if kind in ("roughness", "metallic", "ao") else mean
            log(f"  {kind}: uniform -> constant {tuple(round(x, 3) for x in mean)}")
        else:
            results[kind] = img

    # Alpha goes into basecolor.A
    alpha_img = images.pop("alpha", None)
    results.pop("alpha", None)
    has_alpha = False
    if alpha_img is not None:
        a = _pixels(alpha_img)[:, 0]
        if a.min() < 0.999 and isinstance(results.get("basecolor"), bpy.types.Image):
            px = _pixels(results["basecolor"])
            px[:, 3] = a
            _set_pixels(results["basecolor"], px)
            has_alpha = True
        bpy.data.images.remove(alpha_img)

    for m in host_mats:
        m.node_tree.nodes.remove(img_nodes[m.name])

    # Save non-uniform maps to disk.
    out = {}
    for kind, val in results.items():
        if isinstance(val, bpy.types.Image):
            path = os.path.join(tex_dir, f"{name}_{kind}.png")
            val.filepath_raw = path
            val.file_format = "PNG"
            val.save()
            out[kind] = path
        else:
            out[kind] = val
    out["_has_alpha"] = has_alpha
    out["_images"] = {k: v for k, v in results.items() if isinstance(v, bpy.types.Image)}
    write_orm(out, size, name, tex_dir)
    return out


def write_orm(maps: dict, size: int, name: str, tex_dir: str) -> None:
    """Unreal-style packed ORM (R=AO, G=Roughness, B=Metallic) as an extra deliverable."""
    imgs = maps["_images"]
    if not any(k in imgs for k in ("ao", "roughness", "metallic")):
        return

    def chan(kind, default):
        if kind in imgs:
            return _pixels(imgs[kind])[:, 0]
        v = maps.get(kind, default)
        return np.full(size * size, float(v if not hasattr(v, "__len__") else v[0]), dtype=np.float32)

    orm = np.stack([chan("ao", 1.0), chan("roughness", 0.5), chan("metallic", 0.0),
                    np.ones(size * size, dtype=np.float32)], axis=1)
    img = bpy.data.images.new(f"{name}_orm", size, size, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    _set_pixels(img, orm)
    path = os.path.join(tex_dir, f"{name}_orm.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    maps["orm"] = path


# ----------------------------------------------------------------------------- final material

def _gltf_output_group():
    ng = bpy.data.node_groups.get("glTF Material Output")
    if ng:
        return ng
    ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    if hasattr(ng, "interface"):
        ng.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
        ng.interface.new_socket("Thickness", in_out="INPUT", socket_type="NodeSocketFloat")
    else:  # Blender < 4.0
        ng.inputs.new("NodeSocketFloat", "Occlusion")
        ng.inputs.new("NodeSocketFloat", "Thickness")
    return ng


def build_pbr_material(name: str, maps: dict):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    L = nt.links.new
    x = -700

    def tex(kind, colorspace, y):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(maps[kind], check_existing=True)
        n.image.colorspace_settings.name = colorspace
        n.location = (x, y)
        n.label = kind
        return n

    def is_tex(kind):
        return isinstance(maps.get(kind), str)

    def const(kind):
        v = maps.get(kind)
        return v if v is not None and not isinstance(v, str) else None

    if is_tex("basecolor"):
        n = tex("basecolor", "sRGB", 300)
        L(n.outputs["Color"], bsdf.inputs["Base Color"])
        if maps.get("_has_alpha"):
            L(n.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            else:
                mat.blend_method = "BLEND"
    elif const("basecolor") is not None:
        bsdf.inputs["Base Color"].default_value = (*const("basecolor")[:3], 1.0)
    for kind, y in (("roughness", 0), ("metallic", -250)):
        if is_tex(kind):
            L(tex(kind, "Non-Color", y).outputs["Color"], bsdf.inputs[kind.capitalize()])
        elif const(kind) is not None:
            bsdf.inputs[kind.capitalize()].default_value = float(const(kind))
    if is_tex("normal"):
        n = tex("normal", "Non-Color", -500)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-300, -500)
        L(n.outputs["Color"], nm.inputs["Color"])
        L(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if is_tex("emission"):
        L(tex("emission", "sRGB", -750).outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    if is_tex("ao"):
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = _gltf_output_group()
        g.location = (300, -400)
        L(tex("ao", "Non-Color", -1000).outputs["Color"], g.inputs["Occlusion"])
    return mat


def assign_single(objs, mat) -> None:
    for ob in objs:
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        for p in ob.data.polygons:
            p.material_index = 0


def collect_textures(objs) -> list[dict]:
    seen, out = set(), []
    for ob in objs:
        for m in ob.data.materials:
            if not m or not m.use_nodes:
                continue
            for n in m.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image and n.image.name not in seen:
                    seen.add(n.image.name)
                    out.append({"name": n.image.name, "size": list(n.image.size),
                                "colorspace": n.image.colorspace_settings.name})
    return out
