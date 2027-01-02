"""cbkit: small helper library injected into build scripts as the global `cbkit`.

Everything here is plain bpy; scripts may ignore it entirely. Procedural
materials are fine: the pipeline bakes them to PBR textures on the GPU.
"""

from __future__ import annotations

import bpy


def hex_color(value: str, alpha: float = 1.0):
    """'#b5651d' -> linear RGBA tuple suitable for Principled BSDF inputs."""
    value = value.lstrip("#")
    srgb = [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*lin, alpha)


def _color(c):
    if isinstance(c, str):
        return hex_color(c)
    return tuple(c) + ((1.0,) if len(c) == 3 else ())


def pbr(name: str, color="#cccccc", roughness: float = 0.5, metallic: float = 0.0,
        emission=None, emission_strength: float = 1.0):
    """Flat PBR material (Principled BSDF)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = _color(color)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = _color(emission)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _bsdf_mat(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    return mat, nt, nt.nodes["Principled BSDF"]


def wood(name: str = "wood", light="#c8945a", dark="#7a4a24", scale: float = 18.0, roughness: float = 0.55,
         grain_axis: str = "X"):
    """Procedural wood grain running along `grain_axis` (object space), baked to textures by the pipeline.

    Use one material per grain direction, e.g. grain_axis="Z" for legs and "X" for a seat.
    """
    mat, nt, bsdf = _bsdf_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Stretch the noise along the grain so it reads as long fibres.
    stretch = {"X": (0.08, 1.0, 1.0), "Y": (1.0, 0.08, 1.0), "Z": (1.0, 1.0, 0.08)}[grain_axis.upper()]
    mapping.inputs["Scale"].default_value = stretch
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 8.0
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    # Bands perpendicular to the grain axis are the stripes we want to avoid, so pick another axis.
    wave.bands_direction = {"X": "Y", "Y": "X", "Z": "X"}[grain_axis.upper()]
    wave.inputs["Scale"].default_value = scale
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _color(dark)
    ramp.color_ramp.elements[1].color = _color(light)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.15
    L = nt.links.new
    mixf = nt.nodes.new("ShaderNodeMath")
    mixf.operation = "MULTIPLY_ADD"  # wave * 0.8 + noise * 0.25 -> grain with blotchy variation
    mixf.inputs[1].default_value = 0.8
    noise_w = nt.nodes.new("ShaderNodeMath")
    noise_w.operation = "MULTIPLY"
    noise_w.inputs[1].default_value = 0.25
    L(tc.outputs["Object"], mapping.inputs["Vector"])
    L(mapping.outputs["Vector"], noise.inputs["Vector"])
    L(mapping.outputs["Vector"], wave.inputs["Vector"])
    L(noise.outputs["Fac"], noise_w.inputs[0])
    L(wave.outputs["Fac"], mixf.inputs[0])
    L(noise_w.outputs["Value"], mixf.inputs[2])
    L(mixf.outputs["Value"], ramp.inputs["Fac"])
    L(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    L(wave.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def metal(name: str = "metal", color="#b8b8bc", roughness: float = 0.3, grain: float = 0.08):
    """Metal with subtle noise-varied roughness."""
    mat, nt, bsdf = _bsdf_mat(name)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 40.0
    noise.inputs["Detail"].default_value = 8.0
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.inputs["To Min"].default_value = max(0.0, roughness - grain)
    rng.inputs["To Max"].default_value = min(1.0, roughness + grain)
    nt.links.new(noise.outputs["Fac"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Base Color"].default_value = _color(color)
    bsdf.inputs["Metallic"].default_value = 1.0
    return mat


def worn_paint(name: str = "paint", color="#3a6ea5", under="#6b6b6b", wear: float = 0.35,
               roughness: float = 0.45):
    """Painted surface with noise-driven wear revealing an under-layer (metal-ish)."""
    mat, nt, bsdf = _bsdf_mat(name)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 8.0
    noise.inputs["Detail"].default_value = 10.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = wear
    ramp.color_ramp.elements[1].position = wear + 0.05
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Factor"])
    mix.inputs["A"].default_value = _color(under)
    mix.inputs["B"].default_value = _color(color)
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], inv.inputs[1])
    nt.links.new(inv.outputs["Value"], bsdf.inputs["Metallic"])
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def bevel(obj, width: float = 0.004, segments: int = 3, angle_deg: float = 30):
    import math

    m = obj.modifiers.new("Bevel", "BEVEL")
    m.width = width
    m.segments = segments
    m.limit_method = "ANGLE"
    m.angle_limit = math.radians(angle_deg)
    m.harden_normals = False
    return obj


def subsurf(obj, levels: int = 2):
    m = obj.modifiers.new("Subdivision", "SUBSURF")
    m.levels = m.render_levels = levels
    return obj


def _active():
    return bpy.context.active_object


def box(name: str, size=(1, 1, 1), location=(0, 0, 0), rotation=(0, 0, 0), material=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location, rotation=rotation)
    ob = _active()
    ob.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if material:
        assign(ob, material)
    return ob


def cylinder(name: str, radius=0.5, depth=1.0, location=(0, 0, 0), rotation=(0, 0, 0),
             vertices: int = 48, material=None):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, vertices=vertices,
                                        location=location, rotation=rotation)
    ob = _active()
    ob.name = name
    if material:
        assign(ob, material)
    return ob


def sphere(name: str, radius=0.5, location=(0, 0, 0), segments: int = 48, rings: int = 24, material=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=segments, ring_count=rings, location=location)
    ob = _active()
    ob.name = name
    bpy.ops.object.shade_smooth()
    if material:
        assign(ob, material)
    return ob


def torus(name: str, major=0.5, minor=0.1, location=(0, 0, 0), rotation=(0, 0, 0), material=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, location=location,
                                     rotation=rotation, major_segments=64, minor_segments=24)
    ob = _active()
    ob.name = name
    bpy.ops.object.shade_smooth()
    if material:
        assign(ob, material)
    return ob
