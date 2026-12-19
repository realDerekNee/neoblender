"""Isolate the lower-right glint. Never use a cropped render for timing or acceptance."""

import bpy, sys
from pathlib import Path

directory = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
directory.mkdir(exist_ok=True, parents=True)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
assert any(d.use for d in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.frame_set(36)
sc.objects["p108"].data.animation_data_clear()
c = sc.cycles
c.device = "GPU"
c.samples = 256
c.seed = 117
c.use_adaptive_sampling = False
c.use_denoising = False
sc.render.use_border = True
sc.render.use_crop_to_border = True
sc.render.border_min_x = 1152 / 1920
sc.render.border_max_x = 1280 / 1920
sc.render.border_min_y = 64 / 1080
sc.render.border_max_y = 192 / 1080
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_depth = "8"
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 3
sc.render.dither_intensity = 0
if "--roulette" in sys.argv:
    assert c.min_light_bounces == c.min_transparent_bounces == 0
    for label, light, trans in [("base", 0, 0), ("light", 12, 0), ("pass", 0, 8), ("both", 12, 8)]:
        c.min_light_bounces = light
        c.min_transparent_bounces = trans
        sc.render.filepath = str(directory / (label + ".png"))
        bpy.ops.render.render(write_still=True)
else:
    for name, clamp, blur, vol, panel in [
        ("original", 10, 1, 2, 70),
        ("unclamped", 0, 1, 2, 70),
        ("no_gloss_filter", 10, 0, 2, 70),
        ("direct", 10, 1, 0, 70),
        ("no_key", 10, 1, 2, 0),
    ]:
        c.sample_clamp_indirect = clamp
        c.blur_glossy = blur
        c.volume_bounces = vol
        sc.objects["p108"].data.energy = panel
        sc.render.filepath = str(directory / (name + ".png"))
        bpy.ops.render.render(write_still=True)
