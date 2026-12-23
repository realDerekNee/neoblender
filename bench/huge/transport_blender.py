"""Original-camera Cycles border pairs for instanced transport tests. Never save the blend."""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

job = json.loads(sys.argv[-1])
folder = Path(job["out"])
source = job["blend"]
if (
    bpy.ops.wm.open_mainfile(filepath=source, load_ui=False, use_scripts=False)
    != {"FINISHED"}
    or bpy.app.autoexec_fail
):
    raise ValueError("load failed")
s = bpy.context.scene
assert s.render.engine == "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
prefs.metalrt = "ON"
assert any(d.use for d in prefs.devices)
c = s.cycles
c.device = "GPU"
c.use_denoising = c.use_adaptive_sampling = c.use_animated_seed = False
c.time_limit = 0
c.samples = job["spp"]
if job.get("direct_only"):
    assert job["probe"] == "medium"
    c.volume_bounces = 0
r = s.render
w, h = job["size"]
assert (
    w == round(1080 * r.resolution_x / r.resolution_y)
    and h == 1080
    and s.frame_current == job["frame"]
)
r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
r.use_compositing = False
r.use_persistent_data = True
r.use_border = r.use_crop_to_border = True
x, y, rw, rh = job["roi"]
r.border_min_x, r.border_max_x = (x + 0.125) / w, (x + rw + 0.125) / w
r.border_min_y, r.border_max_y = (h - y - rh + 0.125) / h, (h - y + 0.125) / h
r.threads_mode = "FIXED"
r.threads = 6
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_mode = "RGBA"
r.image_settings.exr_codec = "NONE"
r.image_settings.color_depth = "32"


def shaders(tree):
    for node in tree.nodes:
        if node.type == "GROUP":
            yield from shaders(node.node_tree)
        else:
            yield node


def turn_off_sss():
    changed = []
    for name in job["sss"]:
        material = bpy.data.materials[name]
        for node in shaders(material.node_tree):
            if node.type != "BSDF_PRINCIPLED":
                continue
            socket = node.inputs["Subsurface Weight"]
            if socket.default_value == 0 and not socket.is_linked:
                continue
            assert (
                not socket.is_linked
                and socket.default_value == 1
                and node.subsurface_method == "BURLEY"
            )
            socket.default_value = 0
            changed.append(name)
    if sorted(set(changed)) != job["sss"]:
        raise ValueError(("SSS bindings", changed, job["sss"]))
    return changed


def density(mode):
    tree = bpy.data.materials["Smoke"].node_tree
    (vol,) = [n for n in tree.nodes if n.type == "PRINCIPLED_VOLUME"]
    d = vol.inputs["Density"]
    if mode == "off":
        assert not d.is_linked and d.default_value == 3
        d.default_value = 0
    else:
        if mode in ("absorb", "scatter"):
            color = vol.inputs["Color"]
            if (
                tuple(vol.inputs["Absorption Color"].default_value[:3]) != (0, 0, 0)
                or vol.inputs["Emission Strength"].default_value != 0
            ):
                raise ValueError("unmatched medium")
            for link in list(color.links):
                tree.links.remove(link)
            rho = 0.0 if mode == "absorb" else 0.5
            color.default_value = (rho, rho, rho, 1.0)
        # The original noise is signed and unnormalized. Keep all downstream
        # colors intact. Evaluate max(0, 3 * Fac + 3) as the test density.
        (noise,) = [n for n in tree.nodes if n.type == "TEX_NOISE"]
        assert not noise.normalize and noise.inputs["Detail"].default_value == 9
        math = tree.nodes.new("ShaderNodeMath")
        math.operation = "MULTIPLY_ADD"
        math.inputs[1].default_value = math.inputs[2].default_value = 3
        tree.links.new(noise.outputs["Fac"], math.inputs[0])
        floor = tree.nodes.new("ShaderNodeMath")
        floor.operation = "MAXIMUM"
        floor.inputs[1].default_value = 0
        tree.links.new(math.outputs[0], floor.inputs[0])
        tree.links.new(floor.outputs[0], d)
    return ["Smoke"]


records = []
for mode in job["modes"]:
    changed = []
    if mode != "original":
        changed = turn_off_sss() if job["probe"] == "sss" else density(mode)
    for seed in job["seeds"]:
        c.seed = seed
        s.update_tag()
        bpy.context.view_layer.update()
        if bpy.ops.render.render() != {"FINISHED"}:
            raise ValueError("render")
        name = folder / f"{mode}-{seed}.exr"
        bpy.data.images["Render Result"].save_render(str(name), scene=s)
        image = bpy.data.images.load(str(name), check_existing=False)
        if tuple(image.size) != (rw, rh):
            raise ValueError(("border", tuple(image.size), rw, rh))
        pixels = np.empty((rh, rw, 4), np.float32)
        image.pixels.foreach_get(pixels.ravel())
        rgb = pixels[::-1, :, :3].copy()
        if not np.isfinite(rgb).all() or rgb.max() <= 0:
            raise ValueError("bad border")
        rgb.tofile(name.with_suffix(".rgb"))
        bpy.data.images.remove(image)
        name.unlink()
        records.append(
            {
                "mode": mode,
                "seed": seed,
                "sha": hashlib.sha256(rgb).hexdigest(),
                "changed": changed,
            }
        )
        print("BORDER", records[-1], flush=True)
print(
    "RESULT",
    json.dumps(
        {
            "rows": records,
            "device": c.device,
            "rt": prefs.metalrt,
            "frame": s.frame_current,
            "volume": c.volume_bounces,
            "bounces": c.max_bounces,
        }
    ),
    flush=True,
)
