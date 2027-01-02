"""Quality checks and the asset report."""

from __future__ import annotations

import os

import bmesh
import bpy

from .util import call_op, log, tri_count, world_bounds


def mesh_stats(objs) -> dict:
    tris = verts = non_manifold = boundary = zero_area = 0
    no_uv = []
    for ob in objs:
        me = ob.data
        tris += tri_count(ob)
        verts += len(me.vertices)
        bm = bmesh.new()
        bm.from_mesh(me)
        for e in bm.edges:
            if e.is_boundary:
                boundary += 1
            elif not e.is_manifold:
                non_manifold += 1
        zero_area += sum(1 for f in bm.faces if f.calc_area() < 1e-12)
        bm.free()
        if not me.uv_layers:
            no_uv.append(ob.name)
    lo, hi = world_bounds(objs)
    return {
        "objects": len(objs),
        "triangles": tris,
        "vertices": verts,
        "non_manifold_edges": non_manifold,
        "boundary_edges": boundary,
        "zero_area_faces": zero_area,
        "objects_without_uvs": no_uv,
        "dimensions_m": [round(v, 4) for v in (hi - lo)],
        "bounds_min": [round(v, 4) for v in lo],
        "bounds_max": [round(v, 4) for v in hi],
        "materials": sorted({m.name for ob in objs for m in ob.data.materials if m}),
    }


def roundtrip_glb(path: str) -> dict:
    """Re-import the exported GLB into an empty scene and count triangles. Destroys the current scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    call_op(bpy.ops.import_scene.gltf, filepath=path)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    tris = sum(tri_count(o) for o in objs)
    textures = sum(1 for i in bpy.data.images if i.size[0] > 0)
    return {"objects": len(objs), "triangles": tris, "textures": textures}


def evaluate(report: dict, qa_cfg: dict) -> list[dict]:
    """Turn stats into pass/warn/fail checks. qa_cfg['fail_on'] lists which checks are fatal."""
    fail_on = set(qa_cfg.get("fail_on", []))
    s = report["lod0"]
    checks = []

    def check(cid, ok, detail, warn_only=False):
        level = "pass" if ok else ("fail" if cid in fail_on and not warn_only else "warn")
        checks.append({"id": cid, "status": level, "detail": detail})

    max_tris = qa_cfg.get("max_tris")
    if max_tris:
        check("over_budget", s["triangles"] <= max_tris, f"{s['triangles']} tris (budget {max_tris})")
    check("empty", s["triangles"] > 0, f"{s['triangles']} tris")
    check("non_manifold", s["non_manifold_edges"] == 0, f"{s['non_manifold_edges']} non-manifold edges")
    check("open_boundaries", s["boundary_edges"] == 0, f"{s['boundary_edges']} boundary edges (open mesh)")
    check("missing_uvs", not s["objects_without_uvs"], f"objects without UVs: {s['objects_without_uvs'] or 'none'}")
    check("degenerate_faces", s["zero_area_faces"] == 0, f"{s['zero_area_faces']} zero-area faces")
    dims = s["dimensions_m"]
    sane = 0.001 <= max(dims) <= 1000
    check("scale", sane, f"dimensions {dims} m")
    max_tex = qa_cfg.get("max_texture_size")
    if max_tex:
        big = [t["name"] for t in report.get("textures", []) if max(t["size"]) > max_tex]
        check("texture_size", not big, f"textures over {max_tex}px: {big or 'none'}")
    rt = report.get("roundtrip")
    if rt:
        ok = abs(rt["triangles"] - s["triangles"]) <= max(2, s["triangles"] * 0.01)
        check("roundtrip_mismatch", ok, f"GLB re-import: {rt['triangles']} tris vs {s['triangles']} in scene")
    return checks


def file_sizes(out_dir: str, files: dict) -> dict:
    sizes = {}
    for paths in files.values():
        for p in paths:
            full = os.path.join(out_dir, p)
            if os.path.isfile(full):
                sizes[p] = os.path.getsize(full)
    return sizes


def write_markdown(report: dict, path: str) -> None:
    s = report["lod0"]
    lines = [
        f"# {report['name']}  —  {'PASSED' if report['passed'] else 'FAILED'}",
        "",
        f"- Source: `{report['source']}`  |  Blender {report['blender']}  |  device {report['device']}",
        f"- LOD0: **{s['triangles']:,} tris**, {s['vertices']:,} verts, {s['objects']} object(s)",
        f"- Dimensions (m): {s['dimensions_m']}",
        f"- Materials: {', '.join(s['materials']) or 'none'}",
    ]
    if report.get("lods"):
        lines.append("- LODs: " + ", ".join(f"LOD{i}: {t:,}" for i, t in enumerate(report["lods"])))
    if report.get("bake"):
        b = report["bake"]
        lines.append(f"- Baked {b['size']}px: " + ", ".join(f"{k}={'texture' if v == 'texture' else v}"
                                                         for k, v in b["maps"].items()))
    lines += ["", "## Checks", "", "| check | status | detail |", "|---|---|---|"]
    icon = {"pass": "✅", "warn": "⚠️", "fail": "❌"}
    for c in report["checks"]:
        lines.append(f"| {c['id']} | {icon[c['status']]} {c['status']} | {c['detail']} |")
    lines += ["", "## Files", ""]
    for p, size in report.get("file_sizes", {}).items():
        lines.append(f"- `{p}` ({size / 1024:.0f} KB)")
    for k, p in report.get("previews", {}).items():
        lines.append(f"- preview `{k}`: `{p}`")
    if report.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"Report written: {os.path.basename(path)}")
