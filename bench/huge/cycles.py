"""Blender 5.3 background only. Read the *same* packed data as the native engine."""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

job = json.loads(sys.argv[-1])
root = Path("target/huge")
src = root / job["scene"]

out = Path(job["dest"])
probe = None
if not job.get("clean"):
    probe = ctypes.CDLL(str((root / "observe.dylib").resolve()))
    probe.stop_probe.restype = ctypes.c_ulong
    if not probe.start_probe():
        raise RuntimeError("Metal probe failed")
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
r = sc.render
r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "METAL"
assert any(d.use for d in prefs.devices)
prefs.metalrt = "ON"
r.resolution_x, r.resolution_y = job["w"], job["h"]
r.resolution_percentage = 100
r.use_persistent_data = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
r.dither_intensity = 0
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "None"
c = sc.cycles
c.device = "GPU"
c.max_bounces = c.diffuse_bounces = 1
c.use_denoising = c.use_adaptive_sampling = False
before = [c.sample_clamp_direct, c.sample_clamp_indirect, c.blur_glossy]
if job.get("audit"):
    c.sample_clamp_direct = c.sample_clamp_indirect = c.blur_glossy = 0
    c.use_animated_seed = False
    c.time_limit = 0
    c.light_sampling_threshold = 0
    c.min_light_bounces = 9
    c.min_transparent_bounces = 9
    c.caustics_reflective = c.caustics_refractive = True
if job.get("oidn"):
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_use_gpu = True
c.pixel_filter_type = "BOX"
c.filter_width = 1
sc.cycles_curves.shape = "THICK_LINEAR"
sc.world = bpy.data.worlds.new("Uniform")
sc.world.use_nodes = True
sc.world.cycles.sampling_method = "NONE"
start = time.perf_counter()
data = json.loads((src / "scene.json").read_text())
if "limits" in data:
    c.max_bounces, c.diffuse_bounces = data["limits"]
    c.glossy_bounces = c.transmission_bounces = c.max_bounces
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = [*data["sky"], 1]


def link(name, block):
    obj = bpy.data.objects.new(name, block)
    sc.collection.objects.link(obj)
    return obj


cam = link("Lens", bpy.data.cameras.new("Lens"))
sc.camera = cam
cam.data.lens = data["lens"]
cam.data.clip_end = 10000
cam.data.clip_start = data.get("near", 0.1)
cam.location = data["eye"]
cam.rotation_euler = (
    (Vector(data["target"]) - cam.location).to_track_quat("-Z", "Y").to_euler()
)
lamp = link("Sun", bpy.data.lights.new("Sun", "SUN"))
lamp.data.energy, lamp.data.angle = data["energy"], 0
lamp.rotation_euler = (-Vector(data["sun"])).to_track_quat("-Z", "Y").to_euler()


for desc in data.get("lamps", []):
    fill = link("Lamp", bpy.data.lights.new("Lamp", "POINT"))
    fill.location = desc["position"]
    fill.data.energy = desc["power"]
    fill.data.color = desc["color"]
    fill.data.shadow_soft_size = 0


def vein_color(tree, color):
    def op(node, *args):
        kind = "ShaderNodeVectorMath" if node == "DOT_PRODUCT" else "ShaderNodeMath"
        b = tree.nodes.new(kind)
        b.operation = node
        for socket, arg in zip(b.inputs, args):
            if isinstance(arg, bpy.types.NodeSocket):
                tree.links.new(arg, socket)
            else:
                socket.default_value = arg
        return b.outputs["Value"]

    p = tree.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    phase = op(
        "ADD",
        op("DOT_PRODUCT", p, (9, 3, 22)),
        op("MULTIPLY", 1.6, op("SINE", op("DOT_PRODUCT", p, (13, 21, 6)))),
    )
    density = op("POWER", op("ADD", 0.5, op("MULTIPLY", 0.5, op("SINE", phase))), 12)
    s = tree.nodes.new("ShaderNodeVectorMath")
    s.operation = "SCALE"
    s.inputs[0].default_value = color
    tree.links.new(op("SUBTRACT", 1, op("MULTIPLY", 0.43, density)), s.inputs["Scale"])
    return s.outputs[0]


def attach(key, a):
    n, m = a["verts"], a["faces"]
    with (src / (key + ".bin")).open("rb") as f:
        pos = np.fromfile(f, "<f4", 3 * n)
        if m:
            mesh = bpy.data.meshes.new(key)
            mesh.vertices.add(n)
            mesh.vertices.foreach_set("co", pos)
            idx = np.fromfile(f, "<i4", 3 * m)
            mesh.loops.add(3 * m)
            mesh.loops.foreach_set("vertex_index", idx)
            mesh.polygons.add(m)
            mesh.polygons.foreach_set(
                "loop_start", np.arange(0, 3 * m, 3, dtype=np.int32)
            )
            mesh.update(calc_edges=True)
            mesh.polygons.foreach_set("use_smooth", np.zeros(m, np.bool_))
            if a["size"]:
                uv = np.fromfile(f, "<f4", n * 2).reshape(-1, 2)[idx]
                mesh.uv_layers.new().uv.foreach_set("vector", uv.ravel())
        else:
            mesh = bpy.data.hair_curves.new(key)
            mesh.add_curves([2] * (n // 2))
            mesh.position_data.foreach_set("vector", pos)
            mesh.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
                "value", np.fromfile(f, "<f4", n)
            )
            assert len(mesh.curves) == n // 2
        assert not f.read(1)
    obj = link(key, mesh)
    mat = bpy.data.materials.new(key)
    mat.use_nodes = True
    tree = mat.node_tree
    kind = a.get("kind", "diffuse")
    diffuse = tree.nodes.new(
        {
            "diffuse": "ShaderNodeBsdfDiffuse",
            "mirror": "ShaderNodeBsdfGlossy",
            "glass": "ShaderNodeBsdfGlass",
            "burley": "ShaderNodeSubsurfaceScattering",
        }[kind]
    )
    if kind == "burley":
        diffuse.falloff = "BURLEY"
        diffuse.inputs["Scale"].default_value = 1
        diffuse.inputs["Radius"].default_value = a["radius"]
    if kind in ["mirror", "glass"]:
        diffuse.distribution = "GGX"
    if kind == "glass":
        diffuse.inputs["IOR"].default_value = a["ior"]
    diffuse.inputs["Color"].default_value = [*a["color"], 1]
    if "Roughness" in diffuse.inputs:
        diffuse.inputs["Roughness"].default_value = 0
    if a.get("veins"):
        tree.links.new(vein_color(tree, a["color"]), diffuse.inputs["Color"])
    shader = diffuse.outputs[0]
    if "emission" in a:
        mat.cycles.emission_sampling = "NONE"
        add = tree.nodes.new("ShaderNodeAddShader")
        emit = tree.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = [*a["emission"], 1]
        tree.links.new(shader, add.inputs[0])
        tree.links.new(emit.outputs[0], add.inputs[1])
        shader = add.outputs[0]
    tree.links.new(shader, tree.nodes["Material Output"].inputs[0])
    if a["size"]:
        t = tree.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str((src / (key + ".tga")).resolve()))
        t.image.colorspace_settings.name = "Non-Color"
        assert tuple(t.image.size) == (a["size"], a["size"])
        t.interpolation = "Linear"
        tree.links.new(t.outputs[0], diffuse.inputs["Color"])
    mesh.materials.append(mat)
    offsets = a["offsets"]
    if len(offsets) == 1:
        obj.location = offsets[0]
    else:
        points = bpy.data.meshes.new(key + " anchors")
        points.from_pydata(offsets, [], [])
        parent = link(key + " array", points)
        parent.instance_type = "VERTS"
        parent.show_instancer_for_render = False
        obj.parent = parent


for i, a in enumerate(data["assets"]):
    attach(str(i), a)
bpy.context.view_layer.update()
prep = time.perf_counter() - start
print("READY", prep, flush=True)
rows = []
for samples, seed, runs in job["sweep"]:
    c.samples = samples
    c.seed = seed
    sc.update_tag()
    bpy.context.view_layer.update()
    times = []
    for i in range(runs):
        t = time.perf_counter()
        if (
            bpy.ops.render.render() != {"FINISHED"}
            or c.samples != samples
            or c.seed != seed
        ):
            raise RuntimeError("unexpected render state")
        times.append((time.perf_counter() - t) * 1000)
        print("RENDER", samples, seed, i, times[-1], flush=True)
    if not rows:
        # Snapshot before PNG export or any reference run, in the same process.
        peak = probe.stop_probe() if probe else None
        info = (ctypes.c_uint64 * 64)()
        assert ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, info) == 0
        footprint = info[30]
    bpy.data.images["Render Result"].save_render(
        str((out / f"c{samples}-{seed}.png").resolve()), scene=sc
    )
    if job.get("audit"):
        tmp = out / "linear.exr"
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.image_settings.exr_codec = "NONE"
        bpy.data.images["Render Result"].save_render(str(tmp.resolve()), scene=sc)
        im = bpy.data.images.load(str(tmp.resolve()), check_existing=False)
        vals = np.empty(job["w"] * job["h"] * 4, np.float32)
        im.pixels.foreach_get(vals)
        rgb = vals.reshape(job["h"], job["w"], 4)[::-1, :, :3]
        if not np.all(np.isfinite(rgb)) or not rgb.max() > 0:
            raise ValueError("invalid frame")
        rgb.tofile(out / f"c{samples}-{seed}.rgb")
        bpy.data.images.remove(im)
        tmp.unlink()
        r.image_settings.file_format = "PNG"
        r.image_settings.color_depth = "8"
    rows.append({"samples": samples, "seed": seed, "ms": times})
assert peak or not probe
print(
    "RESULT",
    json.dumps(
        {
            "rows": rows,
            "metal": peak,
            "first_footprint": footprint,
            "prep_ms": prep * 1000,
            "version": bpy.app.version_string,
            "original_clamp_glossy": before,
            "near": cam.data.clip_start,
            "settings": {
                k: getattr(c, k)
                for k in [
                    "sample_clamp_direct",
                    "sample_clamp_indirect",
                    "blur_glossy",
                    "use_adaptive_sampling",
                    "use_denoising",
                    "max_bounces",
                    "diffuse_bounces",
                    "glossy_bounces",
                    "transmission_bounces",
                    "min_light_bounces",
                    "light_sampling_threshold",
                    "pixel_filter_type",
                    "filter_width",
                    "sampling_pattern",
                ]
            },
            "device": [d.name for d in prefs.devices if d.use],
        }
    ),
    flush=True,
)
