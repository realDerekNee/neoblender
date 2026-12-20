"""Blender CPU-only diagnostic. Preserve the saved camera and production timing plan."""

import hashlib
import json
import sys
from pathlib import Path

import bpy

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
plan = json.loads((root / "round70/cycles/plan.json").read_text())
guides = "--guides" in sys.argv
amber = "--amber" in sys.argv
assert not (guides and amber)
d = root / (
    "round97/cycles" if amber else ("round84/cy_guides" if guides else "round84/cycles")
)
d.mkdir(parents=True, exist_ok=True)
shot = plan["cases"]["perfume_glass_233"]
assert (
    hashlib.sha256(Path(shot["blend"]).read_bytes()).hexdigest() == shot["blend_sha256"]
)
bpy.ops.wm.open_mainfile(filepath=shot["blend"], load_ui=False, use_scripts=False)
s = bpy.context.scene
s.frame_set(s.frame_start)
s.render.engine = "CYCLES"
s.cycles.device = "CPU"
s.render.threads_mode = "FIXED"
s.render.threads = 2
s.render.use_persistent_data = True
s.render.use_compositing = False
s.render.use_sequencer = False
s.render.resolution_x = 1280
s.render.resolution_y = 720
s.render.resolution_percentage = 100
s.render.use_border = True
s.render.use_crop_to_border = True
x, y, w, h = (619, 393, 59, 69) if amber else (512, 192, 256, 416)
# Cycles uses bottom-up film coords. Verify the data window when decoding.
s.render.border_min_x = (x + 0.01) / 1280
s.render.border_max_x = (x + w + 0.01) / 1280
s.render.border_min_y = (720 - y - h + 0.01) / 720
s.render.border_max_y = (720 - y + 0.01) / 720
s.render.dither_intensity = 0
im = s.render.image_settings
if hasattr(im, "media_type"):
    im.media_type = "MULTI_LAYER_IMAGE"
    im.use_exr_interleave = True
im.file_format = "OPEN_EXR_MULTILAYER"
im.color_mode = "RGBA"
im.color_depth = "32"
im.exr_codec = "NONE"
layer = s.view_layers[0]
layer.cycles.denoising_store_passes = guides
for prefix in ("glossy", "transmission", "diffuse"):
    for suffix in ("direct", "indirect", "color"):
        setattr(layer, "use_pass_" + prefix + "_" + suffix, True)
layer.use_pass_emit = True
layer.use_pass_environment = True
layer.use_pass_object_index = True
objects = []
for index, obj in enumerate(s.objects, 1):
    obj.pass_index = index
    mats = []
    for slot in obj.material_slots:
        m = slot.material
        if m and m.node_tree:
            for node in m.node_tree.nodes:
                if node.type.startswith("BSDF"):
                    mats.append(
                        [
                            node.type,
                            {
                                j.name: (
                                    float(j.default_value)
                                    if j.type == "VALUE"
                                    else list(j.default_value)
                                )
                                for j in node.inputs
                                if j.type in ("VALUE", "RGBA")
                            },
                        ]
                    )
    objects.append([index, obj.name, obj.type, mats])
meta = {
    "engine": bpy.app.version_string,
    "guides": {
        k: getattr(layer.cycles, k)
        for k in dir(layer.cycles)
        if k.startswith("denoising_pass")
    },
    "input": shot["blend_sha256"],
    "lens": s.camera.data.lens,
    "dof": s.camera.data.dof.use_dof,
    "fstop": s.camera.data.dof.aperture_fstop,
    "focus": s.camera.data.dof.focus_distance,
    "crop": [x, y, w, h],
    "objects": objects,
    "jobs": {},
}
for seed in [8311, 15493, 23887] if amber else [233, 9941, 365]:
    opts = {
        **plan["cycles"],
        "samples": 8192 if amber else (128 if guides else 512),
        "seed": seed,
        "use_denoising": False,
        "denoising_use_gpu": False,
        "use_adaptive_sampling": guides,
    }
    for key, v in opts.items():
        setattr(s.cycles, key, v)
    assert all(getattr(s.cycles, k) == v for k, v in opts.items())
    assert s.cycles.device == "CPU" and not s.cycles.use_denoising
    path = d / f"{seed}.exr"
    assert not path.exists()
    s.render.filepath = str(path)
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    meta["jobs"][str(seed)] = {
        "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
        "settings": opts,
        "device": s.cycles.device,
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("CPU raw", seed, flush=True)
