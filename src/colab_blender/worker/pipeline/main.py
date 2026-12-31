"""Entry point executed inside Blender:

    blender -b --factory-startup --python-exit-code 1 --python main.py -- \
        --job job.json --in-dir IN --out-dir OUT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bpy  # noqa: E402
from pipeline import export, geometry, gpu, materials, preview, qa, source  # noqa: E402
from pipeline.util import log, mesh_objects, total_tris  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def run(job: dict, in_dir: str, out_dir: str) -> dict:
    name = job["name"]
    src, pl, qa_cfg = job["source"], job["pipeline"], job["qa"]
    warnings: list[str] = []
    model_dir = os.path.join(out_dir, "model")
    tex_dir = os.path.join(out_dir, "textures")

    # 1. Scene + device
    source.empty_scene()
    scene = bpy.context.scene
    device = gpu.setup_cycles(scene, job.get("runtime", {}).get("cycles_device"))

    # 2. Source
    if src["type"] == "script":
        source.run_script(os.path.join(in_dir, src["script"]), src.get("params", {}), name)
    elif src["type"] == "import":
        source.import_file(os.path.join(in_dir, src["file"]))
    elif src["type"] == "generate":
        source.import_generated(os.path.join(in_dir, src["generated_mesh"]), src.get("material"))
    else:
        raise ValueError(f"unknown source type {src['type']}")
    source.to_mesh_only()
    objs = mesh_objects()
    if any(src.get("rotate_deg") or ()):
        source.rotate_all(objs, src["rotate_deg"])
    materials.ensure_materials(objs)
    tris_in = total_tris(objs)
    log(f"Input: {tris_in:,} tris in {len(objs)} object(s)")

    # 3. Retopology decision (needs a single joined mesh)
    target = pl.get("target_tris")
    retopo = pl.get("retopo", "auto")
    if retopo == "auto":
        retopo = "decimate" if target and tris_in > target * 1.25 else "none"
    if retopo != "none" or pl.get("join", True):
        objs = [geometry.join(objs, name)]

    # 4. Cleanup, normalise, shading
    if pl.get("cleanup", True):
        geometry.cleanup(objs, pl.get("merge_distance", 0.0001))
    geometry.normalise(objs, pl.get("target_size_m"), pl.get("origin", "bottom_center"))
    source.apply_shading(objs, pl.get("shading", "keep"))

    high = None
    if retopo != "none":
        if not target:
            raise ValueError("retopo requires pipeline.target_tris")
        high = objs[0]
        objs = [geometry.make_lowpoly(high, target, retopo)]
        if pl.get("shading", "keep") == "keep":
            source.apply_shading(objs, "auto")

    if pl.get("triangulate", True):
        geometry.triangulate(objs)

    # 5. Bake decision
    bake_mode = pl.get("bake", "auto")
    reasons = materials.bake_reasons(objs)
    do_bake = bake_mode == "always" or (bake_mode == "auto" and (high is not None or reasons))
    if bake_mode == "never" and high is not None:
        warnings.append("retopology without baking: surface detail/colours from the high-poly are lost")
    size = int(pl.get("texture_size", 2048))
    margin = max(0.002, 8 / size)
    bake_info = None

    if do_bake:
        log("Baking because: " + ("; ".join(reasons) if reasons else
                                  ("high->low retopology" if high else "bake=always")))
        materials.smart_uv(objs, margin)
        dims = max(objs[0].dimensions)
        maps = materials.bake(objs, size, pl.get("maps", ["basecolor", "roughness", "metallic", "normal"]),
                              name, tex_dir, high=high, samples=int(pl.get("bake_samples", 16)),
                              cage_extrusion=dims * 0.01 if high else 0.0,
                              max_ray_distance=dims * 0.03 if high else 0.0)
        mat = materials.build_pbr_material(f"{name}_mat", maps)
        materials.assign_single(objs, mat)
        materials.finalize_uvs(objs)
        bake_info = {"size": size, "maps": {k: ("texture" if isinstance(v, str) else
                                                (round(v, 3) if isinstance(v, float) else [round(c, 3) for c in v]))
                                            for k, v in maps.items() if not k.startswith("_")}}
        if high is not None:
            bpy.data.objects.remove(high, do_unlink=True)
            bpy.context.view_layer.update()
    else:
        uv_mode = pl.get("uv", "auto")
        missing = [o for o in objs if not o.data.uv_layers]
        if uv_mode == "smart":
            materials.smart_uv(objs, margin)
            materials.finalize_uvs(objs)
        elif missing and uv_mode != "keep":
            materials.smart_uv(missing, margin)
            materials.finalize_uvs(missing)

    if len(objs) == 1:
        objs[0].name = objs[0].data.name = name

    # 6. LODs + export
    ratios = pl.get("lods") or [1.0]
    lods = export.make_lods(objs, ratios, name) if len(ratios) > 1 else {0: objs}
    files = export.export_all(lods, job["exports"], name, model_dir, draco=pl.get("draco", False))
    if bake_info:
        files["textures"] = [os.path.relpath(p, out_dir).replace("\\", "/")
                             for p in sorted(os.path.join(tex_dir, f) for f in os.listdir(tex_dir))]

    report = {
        "name": name,
        "job_id": job.get("job_id"),
        "source": src["type"],
        "blender": bpy.app.version_string,
        "device": device,
        "input_triangles": tris_in,
        "retopo": retopo,
        "lod0": qa.mesh_stats(lods[0]),
        "lods": [total_tris(lods[i]) for i in sorted(lods)],
        "textures": materials.collect_textures(lods[0]),
        "bake": bake_info,
        "files": files,
        "warnings": warnings,
    }

    # 7. Previews (LOD0 only)
    pv = job.get("previews", {})
    if pv.get("enabled", True):
        for i, objs_i in lods.items():
            for o in objs_i:
                o.hide_render = i != 0
        prev = preview.render_previews(lods[0], os.path.join(out_dir, "previews"), pv)
        report["previews"] = {k: os.path.relpath(p, out_dir).replace("\\", "/") for k, p in prev.items()}

    # 8. Round-trip check (destroys the scene, so it runs last)
    glbs = files.get("glb")
    if glbs:
        report["roundtrip"] = qa.roundtrip_glb(os.path.join(out_dir, glbs[0]))

    report["file_sizes"] = qa.file_sizes(out_dir, files)
    report["checks"] = qa.evaluate(report, qa_cfg)
    report["passed"] = not any(c["status"] == "fail" for c in report["checks"])
    return report


def main():
    args = parse_args()
    with open(args.job, encoding="utf-8") as f:
        job = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    try:
        report = run(job, args.in_dir, args.out_dir)
    except Exception as e:
        traceback.print_exc()
        err = {"name": job.get("name"), "passed": False, "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc()}
        with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        raise
    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    qa.write_markdown(report, os.path.join(args.out_dir, "report.md"))
    log("QA " + ("PASSED" if report["passed"] else "FAILED") +
        f": {sum(c['status'] == 'fail' for c in report['checks'])} fail, "
        f"{sum(c['status'] == 'warn' for c in report['checks'])} warn")


if __name__ == "__main__":
    main()
