"""Blender -b only. Read two complete 256 spp reference films twice. Save each
linear result and its PNG from the same Render Result, no compositor edits."""

from pathlib import Path
import json, sys
import bpy, OpenImageIO as oiio, numpy as np

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.cycles_settings import read_cycles

p = Path(sys.argv[sys.argv.index("--") + 1])
cfg = json.loads(p.read_text())
assert "FINISHED" in bpy.ops.wm.open_mainfile(filepath=cfg["blend"], load_ui=False, use_scripts=False)
sc = bpy.context.scene
sc.frame_set(cfg["frame"])
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
assert any(dev.use for dev in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
sc.cycles.device = "GPU"
c = sc.cycles
r = sc.render
assert (r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage) == ("CYCLES", 1920, 1080, 100)
assert (
    c.samples == 256
    and c.seed == 0
    and not c.use_animated_seed
    and not c.use_denoising
    and not c.use_adaptive_sampling
)
assert not r.use_border and sc.view_settings.view_transform == "AgX"
r.dither_intensity = 0
r.use_persistent_data = True
fmt = r.image_settings
types = {k.identifier for k in fmt.bl_rna.properties["media_type"].enum_items}
if "IMAGE" in types:
    fmt.media_type = "IMAGE"
elif "SINGLE_LAYER_IMAGE" in types:
    fmt.media_type = "SINGLE_LAYER_IMAGE"
print("MEDIA_TYPE", fmt.media_type, types, flush=True)
for stage in ["raw", "oidn"]:
    assert read_cycles(sc) == cfg["cycles"]
    c.use_denoising = stage == "oidn"
    if c.use_denoising:
        c.denoiser = "OPENIMAGEDENOISE"
        c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        c.denoising_prefilter = "ACCURATE"
    tag = Path(cfg["out"] + "-" + stage)
    note = dict(
        frame=sc.frame_current,
        stage=stage,
        spp=c.samples,
        seed=c.seed,
        denoise=c.use_denoising,
        settings=read_cycles(sc),
        view=sc.view_settings.view_transform,
        look=sc.view_settings.look,
        exposure=sc.view_settings.exposure,
        gamma=sc.view_settings.gamma,
        hardware=[d.name for d in prefs.devices if d.use],
        regions={},
    )
    assert "FINISHED" in bpy.ops.render.render()
    im = bpy.data.images["Render Result"]
    for suffix, filetype, bits in [(".png", "PNG", "8"), (".exr", "OPEN_EXR", "32")]:
        fmt.file_format = filetype
        fmt.color_mode = "RGB"
        fmt.color_depth = bits
        if bits == "32":
            fmt.exr_codec = "ZIP"
        dest = tag.with_suffix(suffix)
        assert not dest.exists()
        im.save_render(str(dest), scene=sc)
    inp = oiio.ImageInput.open(str(tag.with_suffix(".exr")))
    img = inp.read_image(0, 0, 0, 3, oiio.FLOAT)
    assert (
        img.shape == (1080, 1920, 3)
        and np.all(np.isfinite(img))
        and tuple(inp.spec().channelnames[:3]) == ("R", "G", "B")
    )
    inp.close()
    for key, (x, y, w, h) in cfg["regions"].items():
        note["regions"][key] = img[y : y + h, x : x + w].mean((0, 1), dtype=float).tolist()
    tag.with_suffix(".json").write_text(json.dumps(note, indent=1) + "\n")
    print("FRAME_DONE", tag, flush=True)
