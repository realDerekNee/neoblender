"""Read the original projects in a dedicated background Blender process."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import bpy

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "bench/integrated"))
from release_policy import compositor_active, pin_timing_seed
import cycles_policy
import raw_passes
job = json.loads(sys.argv[-1])
dest = Path(job["dest"])


def describe():
    sc = bpy.context.scene
    nodes = Counter()
    files = []
    for img in bpy.data.images:
        if img.source == "FILE" and not img.packed_file and img.filepath:
            path = Path(bpy.path.abspath(img.filepath, library=img.library))
            if not path.is_file():
                files.append(img.name)
    types = [m.node_tree for m in bpy.data.materials if m.node_tree] + list(
        bpy.data.node_groups
    )
    rough = []
    for tree in types:
        for node in tree.nodes:
            nodes[node.bl_idname] += 1
            if node.type == "BSDF_GLASS":
                r = node.inputs["Roughness"]
                rough.append("linked" if r.is_linked else r.default_value)
    return {
        "name": sc.name,
        "scenes": [s.name for s in bpy.data.scenes],
        "version": list(bpy.data.version),
        "camera": sc.camera.name if sc.camera else None,
        "frame": sc.frame_current,
        "engine": sc.render.engine,
        "resolution": [
            sc.render.resolution_x,
            sc.render.resolution_y,
            sc.render.resolution_percentage,
        ],
        "layers": [(l.name, l.use) for l in sc.view_layers],
        "objects": len(sc.objects),
        "materials": len(bpy.data.materials),
        "trees": len(types),
        "nodes": nodes,
        "glass": rough,
        "images": len(bpy.data.images),
        "missing": files,
        "particles": [
            (p.name, p.count, p.rendered_child_count)
            for p in bpy.data.particles
            if p.type == "HAIR"
        ],
        "texts": [(t.name, t.use_module) for t in bpy.data.texts],
        "script_fail": bpy.app.autoexec_fail,
        "script_reason": bpy.app.autoexec_fail_message,
        "linked": [l.filepath for l in bpy.data.libraries],
        "compositor": [
            n.bl_idname for n in getattr(sc.compositing_node_group, "nodes", [])
        ],
        "original": {
            k: getattr(sc.cycles, k)
            for k in (
                "samples",
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
                "transparent_max_bounces",
                "volume_bounces",
                "blur_glossy",
                "sample_clamp_direct",
                "sample_clamp_indirect",
                "pixel_filter_type",
                "filter_width",
                "use_denoising",
                "use_adaptive_sampling",
            )
        },
    }


start = time.perf_counter()
if (
    job["scene"] == "sprite"
    and job.get("rigs")
    and not hasattr(bpy.types.Action, "fcurves")
):
    # The 3.0 rig scripts use the old single-action API. Expose the original
    # channel bag in the new slot API without editing any keys or text blocks.
    def bag(action):
        bags = [
            b
            for layer in action.layers
            for strip in layer.strips
            for b in strip.channelbags
        ]
        if len(bags) != 1:
            raise ValueError(f"ambiguous legacy action {action.name}")
        return bags[0]

    bpy.types.Action.fcurves = property(lambda a: bag(a).fcurves)
    bpy.types.Action.groups = property(lambda a: bag(a).groups)
    print("COMPAT Blender 3.0 Action channel bags", flush=True)
if bpy.ops.wm.open_mainfile(
    filepath=job["src"], load_ui=False, use_scripts=job.get("rigs", False)
) != {"FINISHED"}:
    raise RuntimeError("project load failed")
opened = time.perf_counter()
sc = bpy.context.scene
if job["backend"] == "inspect":
    print("RESULT", json.dumps({"project": describe()}), flush=True)


def inventory():
    # Preserve the evaluated viewport and render visibility, including hair.
    texts = {t.name: t.as_string() for t in bpy.data.texts if t.use_module}
    for i, text in enumerate(texts.values()):
        (dest / f"module{i}.txt").write_text(text)
    refs = {m.name: [] for m in bpy.data.materials}
    for ob in sc.objects:
        for slot in ob.material_slots:
            if slot.material:
                refs[slot.material.name].append((ob.name, ob.hide_render))
    invalid = []
    drivers = []
    for kind in (
        "objects",
        "meshes",
        "materials",
        "node_groups",
        "shape_keys",
        "armatures",
        "cameras",
        "lights",
    ):
        for obj in getattr(bpy.data, kind):
            if obj.animation_data:
                for f in obj.animation_data.drivers:
                    drv = f.driver
                    if drv.type == "SCRIPTED":
                        drivers.append(drv.expression)
                    if not drv.is_valid:
                        invalid.append([obj.name, f.data_path, drv.expression])
    missing = set(describe()["missing"])
    mapping = {}
    for mat in bpy.data.materials:
        if mat.node_tree:
            for n in mat.node_tree.nodes:
                if getattr(n, "image", None) and n.image.name in missing:
                    mapping.setdefault(n.image.name, []).append(
                        [mat.name, mat.users, refs[mat.name][:8]]
                    )
    info = {
        "missing": mapping,
        "invalid": invalid,
        "expressions": sorted(set(drivers)),
        "texts": list(texts),
        "details": [
            (i.name, i.filepath, i.users) for i in bpy.data.images if i.name in missing
        ],
    }
    if job["scene"] == "barber":
        import hashlib
        import zipfile

        # Compare the packed textures shared with the source shot, and map
        # unlinked nodes separately from those feeding material outputs.
        archive = root / "target/huge/r3/assets/shot.zip"
        if archive.exists():
            with zipfile.ZipFile(archive) as z:
                names = {
                    name.split("/lib/", 1)[1]: name
                    for name in z.namelist()
                    if "/lib/" in name and not name.endswith("/")
                }
                check = {}
                for im in bpy.data.images:
                    rel = im.filepath.split("/lib/", 1)[-1]
                    if im.packed_file and rel in names:
                        check[rel] = (
                            hashlib.sha256(im.packed_file.data).hexdigest()
                            == hashlib.sha256(z.read(names[rel])).hexdigest()
                        )
                info["packed_comparison"] = check

        def graph():
            for mat in bpy.data.materials:
                if not mat.node_tree:
                    continue
                sources = [
                    n
                    for n in mat.node_tree.nodes
                    if n.type == "OUTPUT_MATERIAL" and n.is_active_output
                ]
                seen = set()
                while sources:
                    n = sources.pop()
                    if n in seen:
                        continue
                    seen.add(n)
                    sources.extend(
                        link.from_node for inp in n.inputs for link in inp.links
                    )
                    if getattr(n, "node_tree", None):
                        sources.extend(
                            child
                            for child in n.node_tree.nodes
                            if child.type == "GROUP_OUTPUT"
                        )
                    if getattr(n, "image", None) and n.image.name in missing:
                        yield [mat.name, n.image.name, refs[mat.name][:8]]

        info["reachable_missing"] = list(graph())
    (dest / "inputs.json").write_text(json.dumps(info, indent=2))


if job["backend"] == "inspect":
    inventory()


def render():
    import ctypes as ct
    import hashlib
    import os

    import numpy as np

    saved_engine = sc.render.engine
    # Like bench/cycles_gpu_bench.py, request the Cycles comparator in this
    # process only. Never substitute a camera, edit the source or run the
    # Neo path through a different engine. Keep strict inspection by default.
    if (saved_engine != "CYCLES" and job.get("cycles_control") and job["backend"] == "cycles"
            and job.get("profile") == "scene" and sc.camera):
        sc.render.engine = "CYCLES"
    if sc.render.engine != "CYCLES" or not sc.camera:
        raise ValueError("Requires the existing Cycles camera")
    if bpy.app.autoexec_fail:
        raise ValueError("Original rig or script disabled")
    observer = None
    if job["debug"]:
        observer = ct.CDLL(str(root / "target/huge/observe.dylib"))
        observer.stop_probe.restype = ct.c_ulong
        if not observer.start_probe():
            raise RuntimeError("no observer")
    policy = None
    if job["backend"] == "hybrid" or job["debug"]:
        policy = ct.CDLL(str(root / "target/huge/r3/policy.dylib"))
        policy.build_stat.restype = ct.c_ulong
        mode = (
            {"build": 1, "traverse": 2, "compact": 3}[job["strategy"]]
            if job["backend"] == "hybrid"
            else 0
        )
        if not policy.begin_build_policy(mode):
            raise RuntimeError("policy not installed")
    prefs = bpy.context.preferences.addons["cycles"].preferences
    cpu_proof = job["backend"] == "cpu-proof"
    prefs.compute_device_type = "NONE" if cpu_proof else "METAL"
    if job.get("optimization"):
        prefs.kernel_optimization_level = job["optimization"]
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == ("CPU" if cpu_proof else "METAL")
    prefs.metalrt = "OFF" if cpu_proof or job.get("software_bvh") else "ON"
    devices = ["CPU"] if cpu_proof else [d.name for d in prefs.devices if d.use]
    if not devices:
        raise ValueError("Metal required")
    c = sc.cycles
    r = sc.render
    c.device = "CPU" if cpu_proof else "GPU"
    if job.get("aux_passes"):
        for view in sc.view_layers:
            if view.use:
                view.cycles.denoising_store_passes = True
    # The timing seed, like the sample budget, is supplied by the sweep.
    # Animated seeds can otherwise collapse independent references to one.
    seed_channels = pin_timing_seed(sc) if job.get("cycles_control") and job["backend"] == "cycles" else 0
    paired = job.get("cycles_protocol") is not None
    if paired:
        if job["cycles_protocol"] != cycles_policy.POLICY or job["backend"] != "cycles":
            raise ValueError("invalid unified sampling protocol")
        if not cycles_policy.full_region(r):
            raise ValueError("partial Cycles film")
        sampling = cycles_policy.configure(sc, job["reference"])
        bindings = raw_passes.bind(sc, job["reference"])
    else:
        if job.get("unified"):
            c.use_sample_subset = False
        c.use_adaptive_sampling = False
        c.use_denoising = False
    c.time_limit = 0
    c.use_animated_seed = False
    r.resolution_x = round(1080 * r.resolution_x / r.resolution_y)
    r.resolution_y = 1080
    r.resolution_percentage = 100
    # 5.3 can crash when freeing a persistent Metal session after the fog
    # layers of Sprite Fright. Both jobs release this session at frame end.
    r.use_persistent_data = job["scene"] != "sprite" and job.get("persistent", True)
    if job.get("auto_threads"):
        r.threads_mode = "AUTO"
    else:
        r.threads_mode = "FIXED"
        r.threads = 6
    r.dither_intensity = 0
    r.filepath = str(dest / "frame")
    # Direct file-output nodes to this job's private folder. Keep every node
    # and render pass, including compositor denoisers in the source project.
    for owner in bpy.data.scenes:
        for i, node in enumerate(getattr(owner.compositing_node_group, "nodes", [])):
            if node.type == "OUTPUT_FILE":
                folder = dest / f"outputs-{i}"
                if hasattr(node, "directory"):
                    node.directory = str(folder)
                else:
                    node.base_path = str(folder)
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"
    w, h = r.resolution_x, r.resolution_y

    def transport():
        return dict(
            backend=c.device,
            rt=prefs.metalrt,
            **({"use_sample_subset": c.use_sample_subset} if job.get("unified") or paired else {}),
            **({"raw_consumers": raw_passes.receipt(bindings, job["reference"]),
                "scene_film_exposure": c.film_exposure} if paired else {}),
            **({"adaptive_threshold": c.adaptive_threshold, "adaptive_min_samples": c.adaptive_min_samples,
                "film_exposure": c.film_exposure} if paired and not job["reference"] else {}),
            devices=devices,
            optimization=prefs.kernel_optimization_level,
            res=[w, h],
            **{
                k: getattr(c, k)
                for k in (
                    "max_bounces",
                    "diffuse_bounces",
                    "glossy_bounces",
                    "transmission_bounces",
                    "transparent_max_bounces",
                    "volume_bounces",
                    "blur_glossy",
                    "sample_clamp_direct",
                    "sample_clamp_indirect",
                    "pixel_filter_type",
                    "filter_width",
                    "use_denoising",
                    "use_adaptive_sampling",
                    "use_light_tree",
                    "caustics_reflective",
                    "caustics_refractive",
                    "sampling_pattern",
                )
            },
            scene=sc.name,
            camera=sc.camera.name,
            frame=sc.frame_current,
            view=sc.view_settings.view_transform,
            look=sc.view_settings.look,
            exposure=sc.view_settings.exposure,
            gamma=sc.view_settings.gamma,
            compositor=compositor_active(sc),
            layers=[(ly.name, ly.use, ly.samples) for ly in sc.view_layers],
            **(
                {"persistent": r.use_persistent_data}
                if job["scene"] == "sprite"
                else {}
            ),
        )

    project_device = [r.compositor_device, r.compositor_precision]
    if job.get("compositor") == "gpu":
        r.compositor_device = "GPU"
        r.compositor_precision = "FULL"
    configured = [r.compositor_device, r.compositor_precision]
    expected = ["GPU", "FULL"] if job.get("compositor") == "gpu" else project_device
    if configured != expected:
        raise ValueError("wrong compositor")
    settings = transport()
    print("TRANSPORT", json.dumps(settings), flush=True)
    samples = None
    if job.get("stage_trace"):
        if not job["debug"]:
            raise ValueError("stage traces are diagnostic, never timed")

        def hook(name):
            def record(*unused):
                if samples is not None:
                    samples.append([name, (time.perf_counter() - t) * 1000.0])

            return record

        for name in (
            "render_init",
            "render_pre",
            "render_post",
            "render_complete",
            "depsgraph_update_pre",
            "depsgraph_update_post",
            "frame_change_pre",
            "frame_change_post",
        ):
            getattr(bpy.app.handlers, name).append(hook(name))
    rows = []
    metal = None
    take = job.get("take")
    if take is not None:
        sys.path.insert(0, str(root / "bench/huge"))
        if job.get("skeletal"):
            from spring_clip import STEPS, advance, rig, state
        else:
            from spring_take import STEPS, advance, rig, state

        if job["scene"] != "spring" or r.use_motion_blur:
            raise ValueError("requires the Spring shot without shutter integration")
        control, scarf = rig(sc)
        if len(take) != len(job["sweep"].split(",")):
            raise ValueError("one sample budget per take step")
    for spec in job["sweep"].split(","):
        spp, seed, count = map(int, spec.split(":"))
        times = []
        if paired and ((spp, count) != ((256, 1) if job["reference"] else (job.get("timing_samples", 32), 3))
                       or (seed % cycles_policy.STRIDE in (233, 9941)) != job["reference"]):
            raise ValueError("invalid reference or timed sweep")
        if not (job.get("skeletal") or job.get("keep_settings")) or (
            c.samples,
            c.seed,
        ) != (spp, seed):
            c.samples = spp
            c.seed = seed
            sc.update_tag()
            bpy.context.view_layer.update()
        for _ in range(count):
            if job.get("stage_trace"):
                samples = []
                print("STAGE_BEGIN", flush=True)
            t = time.perf_counter()
            if not rows and not times:
                prep = (t - start) * 1000
            if take is not None:
                step = take[len(rows)]
                if count != 1 or not 0 <= step < len(STEPS):
                    raise ValueError("invalid step")
                if not job.get("skeletal") and step == len(STEPS) - 1 and not rows:
                    advance(sc, scarf, step - 1)
                if job.get("defer_frame") and (
                    job.get("skeletal") or step < len(STEPS) - 1
                ):
                    sc.frame_current = STEPS[step]
                else:
                    advance(sc, scarf, step)
                frame_ms = (time.perf_counter() - t) * 1000
            if bpy.ops.render.render() != {"FINISHED"}:
                raise ValueError("incomplete")
            elapsed = (time.perf_counter() - t) * 1000
            if samples is not None:
                print("STAGES", json.dumps(samples), flush=True)
                samples = None
            times.append(elapsed)
            print("FRAME", spp, seed, elapsed, flush=True)
            if [r.compositor_device, r.compositor_precision] != configured:
                raise ValueError("compositor changed during render")
            if (c.samples, c.seed) != (spp, seed):
                raise ValueError(f"requested samples/seed {(spp, seed)}, rendered {(c.samples, c.seed)}")
            wanted = dict(settings, frame=STEPS[step] if take is not None else settings["frame"])
            actual = transport()
            if paired and (cycles_policy.receipt(sc, job["reference"]) != sampling
                           or c.time_limit != 0 or c.use_animated_seed):
                raise ValueError("Cycles profile drift")
            if wanted != actual:
                changed = {key: (v, actual[key]) for key, v in wanted.items() if actual[key] != v}
                raise ValueError(f"settings changed during render {changed}")
            if not rows and len(times) == 1:
                if observer:
                    metal = observer.stop_probe()
                info = (ct.c_uint64 * 64)()
                if ct.CDLL(None).proc_pid_rusage(os.getpid(), 4, info):
                    raise RuntimeError("footprint")
                footprint = info[30]
                bounds = [policy.build_stat(i) for i in range(8)] if policy else None
        stem = dest / (("" if take is None else f"{step}-") + f"{spp}-{seed}")
        result = bpy.data.images["Render Result"]
        result.save_render(str(stem.with_suffix(".png")), scene=sc)
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.image_settings.exr_codec = "NONE"
        output = stem.with_suffix(".exr")
        result.save_render(str(output), scene=sc)
        img = bpy.data.images.load(str(output), check_existing=False)
        if tuple(img.size) != (w, h):
            raise RuntimeError(("invalid film", tuple(img.size), w, h))
        pixels = np.empty((h, w, 4), np.float32)
        img.pixels.foreach_get(pixels.ravel())
        scene_rgb = pixels[::-1, :, :3].copy()
        if not np.isfinite(scene_rgb).all() or scene_rgb.max() <= 0:
            raise ValueError("bad RGB")
        scene_rgb.tofile(stem.with_suffix(".rgb"))
        bpy.data.images.remove(img)
        output.unlink()
        r.image_settings.file_format = "PNG"
        r.image_settings.color_depth = "8"
        rows.append(
            {
                "ms": times,
                "seed": seed,
                "spp": spp,
                "rgb_sha256": hashlib.sha256(scene_rgb).hexdigest(),
                **(
                    {"step": step, "frame_ms": frame_ms, "pose": state(sc, control)}
                    if take is not None
                    else {}
                ),
            }
        )
    print(
        "RESULT",
        json.dumps(
            {
                "transport": settings,
                **({"sampling": sampling} if paired else {}),
                "persistent": r.use_persistent_data,
                "cpu_threads": [r.threads_mode, r.threads],
                "configured": configured,
                "project_device": project_device,
                "saved_engine": saved_engine,
                "pinned_seed_channels": seed_channels,
                "project": describe(),
                "rows": rows,
                "blender": bpy.app.version_string,
                "version": bpy.app.build_hash.decode(),
                "open_ms": 1000 * (opened - start),
                "prep_ms": prep,
                "first_footprint": footprint,
                "build_queries": bounds,
                "metal": metal,
            }
        ),
        flush=True,
    )


if job["backend"] == "nodes":
    sys.path.insert(0, str(root / "bench/huge"))
    from node_check import check

    check(sc, root, dest)
elif job["backend"] != "inspect":
    render()
