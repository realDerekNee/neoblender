"""Blender background only. Read the saved edition and its original R10 counterpart.
No save, camera replacement or material conversion on the saved edition.
"""

import sys, os, json, hashlib
from pathlib import Path
import bpy, numpy as np, OpenImageIO as oiio

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.cycles_settings import read_cycles
from neoblender_bridge.compiler import compile_scene

plan = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
blend = Path("target/vol2/editable/perfume.blend").resolve()
expected = json.loads(Path("target/vol10/rna/perfume.json").read_text())["cycles"]


def key(x):
    try:
        return [key(v) for v in x] if not isinstance(x, str) else x
    except TypeError:
        return x


def optical(s):
    obs = {
        "cycles": read_cycles(s),
        "sampling": {
            k: getattr(s.cycles, k)
            for k in (
                "samples",
                "seed",
                "use_animated_seed",
                "use_adaptive_sampling",
                "adaptive_min_samples",
                "adaptive_threshold",
                "use_denoising",
                "min_light_bounces",
                "min_transparent_bounces",
                "pixel_filter_type",
                "filter_width",
                "sampling_pattern",
                "light_sampling_threshold",
            )
            if hasattr(s.cycles, k)
        },
        "film": [
            s.render.engine,
            s.render.resolution_x,
            s.render.resolution_y,
            s.render.resolution_percentage,
            s.view_settings.view_transform,
        ],
        "materials": {},
        "objects": {},
    }
    for o in s.objects:
        d = o.data
        if o.type not in ("LIGHT", "CAMERA", "MESH"):
            continue
        item = {"matrix": key(o.matrix_world), "hidden": o.hide_render}
        if o.type == "LIGHT":
            item.update(
                {
                    k: key(getattr(d, k))
                    for k in (
                        "type",
                        "energy",
                        "color",
                        "shadow_soft_size",
                        "spot_size",
                        "spot_blend",
                        "size",
                        "size_y",
                        "shape",
                        "normalize",
                        "diffuse_factor",
                        "specular_factor",
                        "volume_factor",
                    )
                    if hasattr(d, k)
                }
            )
        elif o.type == "CAMERA":
            item.update(lens=d.lens, sensor_width=d.sensor_width, dof=d.dof.use_dof)
        else:
            item["bounds"] = key(o.bound_box)
            item["mats"] = [mat.name for mat in d.materials if mat]
            for mat in d.materials:
                if mat and mat.node_tree:
                    obs["materials"][mat.name] = [
                        [
                            n.type,
                            [
                                [v.name, key(v.default_value)]
                                for v in n.inputs
                                if hasattr(v, "default_value") and not v.is_linked
                            ],
                        ]
                        for n in mat.node_tree.nodes
                    ]
        obs["objects"][o.name] = item
    assert obs["cycles"] == expected, obs["cycles"]
    return obs


if plan.get("inspect"):
    src = Path("target/vol2/hero/perfume")
    os.environ["NB_VOLUME_CACHE"] = str((src / "vdb").resolve())
    compile_scene(json.loads((src / "scene.json").read_text()))
    for lamp in bpy.data.lights:
        if lamp.type == "SPOT":
            lamp.shadow_soft_size = 0
    checks = {
        "legacy": optical(bpy.context.scene),
        "sha256": hashlib.sha256(blend.read_bytes()).hexdigest(),
        "blender": bpy.app.version_string,
    }
assert "FINISHED" in bpy.ops.wm.open_mainfile(
    filepath=str(blend), load_ui=False, use_scripts=False
)
sc = bpy.context.scene
if plan.get("inspect"):
    for i in (16, 36):
        sc.frame_set(i)
        checks[str(i)] = optical(sc)
    Path(plan["inspect"]).write_text(
        json.dumps(checks, sort_keys=True, indent=1, default=str) + "\n"
    )
# Counterfactuals affect a disposable copy in memory only. Never alter the
# renderer profile or save a .blend. Keep extinction fixed for absorption.
control = plan.get("control", "normal")
assert control in (
    "normal",
    "absorber",
    "opaque-alpha",
    "muted",
    "no-outer",
    "scatter-off",
    "unlimited",
    "groups",
    "flat",
)
if control in {"groups", "unlimited", "flat"}:
    layer = sc.view_layers[0]
    lights = [ob for ob in sc.objects if ob.type == "LIGHT"]
    assert len(lights) == 9 and not len(layer.lightgroups)
    for tag in ["Spot", "Area", "Key"]:
        group = layer.lightgroups.add(name=tag)
        assert group.name == tag
    for ob in lights:
        tag = (
            "Spot"
            if ob.data.type == "SPOT"
            else ("Key" if ob.name == "p108" else "Area")
        )
        ob.lightgroup = tag
        assert ob.lightgroup == tag
    print("LIGHTGROUPS", [(ob.name, ob.lightgroup) for ob in lights], flush=True)
if control == "absorber":
    tree = bpy.data.materials["Fog medium"].node_tree
    scatter = next(n for n in tree.nodes if n.type == "VOLUME_SCATTER")
    absorb = next(n for n in tree.nodes if n.type == "VOLUME_ABSORPTION")
    sigma = (
        np.array(scatter.inputs["Color"].default_value[:3])
        * scatter.inputs["Density"].default_value
    )
    sigma += (1.0 - np.array(absorb.inputs["Color"].default_value[:3])) * absorb.inputs[
        "Density"
    ].default_value
    assert np.allclose(sigma, [1.52, 2.32, 3.28])
    scatter.inputs["Density"].default_value = 0.0
    absorb.inputs["Density"].default_value = max(sigma)
    absorb.inputs["Color"].default_value = (*list(1.0 - sigma / max(sigma)), 1.0)
if control == "opaque-alpha":
    nodes = [
        n
        for m in bpy.data.materials
        if m.name.startswith("clear_glass_")
        for n in m.node_tree.nodes
        if n.type == "BSDF_PRINCIPLED"
    ]
    assert len(nodes) == 3
    for n in nodes:
        assert n.inputs["Alpha"].default_value == 0.25
        n.inputs["Alpha"].default_value = 1.0
if control == "no-outer":
    mat = bpy.data.materials["Fog medium.001"]
    next(n for n in mat.node_tree.nodes if n.type == "VOLUME_SCATTER").inputs[
        "Density"
    ].default_value = 0.0
if control == "scatter-off":
    lights = [o for o in sc.objects if o.type == "LIGHT"]
    assert len(lights) == 9 and all(o.visible_volume_scatter for o in lights)
    for o in lights:
        o.visible_volume_scatter = False
    print("MASK", control, [o.name for o in lights], flush=True)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
assert any(dev.use for dev in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
for frame, x, y, w, h, spp, seed, target in plan["jobs"]:
    if control == "unlimited":
        sc.cycles.sample_clamp_indirect = expected["sample_clamp_indirect"]
    if control == "flat":
        sc.cycles.use_light_tree = expected["use_light_tree"]
    sc.frame_set(frame)
    if control == "muted":
        ob = bpy.data.objects["p108"]
        print("BEFORE_MUTE", ob.data.energy, bool(ob.data.animation_data), flush=True)
        ob.data.animation_data_clear()
        ob.data.energy = 0.0
        bpy.context.view_layer.update()

        def key_power():
            return ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.energy

        assert key_power() == 0
    assert read_cycles(sc) == expected
    c = sc.cycles
    if control == "unlimited":
        c.sample_clamp_indirect = 0.0
    if control == "flat":
        c.use_light_tree = False
        assert read_cycles(sc) == dict(expected, use_light_tree=False)
    c.device = "GPU"
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = seed
    c.samples = spp
    r = sc.render
    r.engine = "CYCLES"
    r.resolution_x = 1920
    r.resolution_y = 1080
    r.resolution_percentage = 100
    r.use_persistent_data = True
    r.dither_intensity = 0
    r.use_border = True
    r.use_crop_to_border = True
    r.border_min_x = (x + 0.25) / 1920
    r.border_max_x = (x + w + 0.25) / 1920
    r.border_min_y = 1 - (y + h - 0.25) / 1080
    r.border_max_y = 1 - (y - 0.25) / 1080
    vl = sc.view_layers[0]
    for kind in ("glossy", "transmission", "diffuse", "volume"):
        for part in ("direct", "indirect", "color"):
            prop = f"use_pass_{kind}_{part}"
            for a in [vl, vl.cycles]:
                if hasattr(a, prop):
                    setattr(a, prop, True)
    fmt = r.image_settings
    fmt.media_type = "MULTI_LAYER_IMAGE"
    fmt.file_format = "OPEN_EXR_MULTILAYER"
    fmt.color_depth = "32"
    fmt.exr_codec = "NONE"
    path = Path(target).with_suffix(".exr")
    r.filepath = str(path)
    assert "FINISHED" in bpy.ops.render.render(write_still=True)
    if control == "muted":
        assert key_power() == 0
        print("MUTED", ob.name, key_power(), flush=True)
    if control == "unlimited":
        assert c.sample_clamp_indirect == 0.0
    if control == "flat":
        assert read_cycles(sc) == dict(expected, use_light_tree=False)
    inp = oiio.ImageInput.open(str(path))
    chunks, names = [], []
    while inp.seek_subimage(len(chunks), 0):
        names.extend(inp.spec().channelnames)
        chunks.append(
            inp.read_image(len(chunks), 0, 0, inp.spec().nchannels, oiio.FLOAT)
        )
    data = np.concatenate(chunks, axis=2)
    inp.close()
    assert data.shape[:2] == (h, w) and np.isfinite(data).all(), data.shape
    np.savez(target, data=data, names=names)
    path.unlink()
    print("FILM", target, spp, seed, flush=True)
