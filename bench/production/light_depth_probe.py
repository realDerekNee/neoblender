"""Blender background script. Change lamp bounce limits only in memory.

Pass -- '{"out":"target/...","height":1080,"region":[980,224,112,112]}'.
Never save the source scene. These CPU crops cannot enter the raw film gate.
"""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import job, out, r, sc

x, y, w, h = job["region"]
if not (
    r.resolution_y == 1080
    and 0 < w <= 160
    and 0 < h <= 160
    and 0 <= x <= r.resolution_x - w
    and 0 <= y <= 1080 - h
):
    raise ValueError("use a small diagnostic region on the original 1080-line film")
out.mkdir(parents=True, exist_ok=True)
r.engine = "CYCLES"
r.threads = 3
sc.cycles.device = "CPU"
sc.cycles.samples = 128
sc.cycles.use_denoising = False
sc.cycles.use_adaptive_sampling = False
r.use_border = r.use_crop_to_border = True
r.border_min_x = x / r.resolution_x
r.border_max_x = (x + w) / r.resolution_x
r.border_min_y = (1080 - y - h) / 1080
r.border_max_y = (1080 - y) / 1080
r.use_persistent_data = False
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
lights = {l: l.cycles.max_bounces for l in bpy.data.lights}
manifest = dict(
    region=job["region"],
    samples=sc.cycles.samples,
    original={l.name_full: v for l, v in lights.items()},
    variants={},
)
try:
    for label, types in (
        ("source", set()),
        ("point", {"POINT"}),
        ("area", {"AREA"}),
        ("all", {l.type for l in lights}),
    ):
        expected = {l: 1024 if l.type in types else v for l, v in lights.items()}
        for lamp, limit in expected.items():
            lamp.cycles.max_bounces = limit
        sc.update_tag()
        if bpy.ops.render.render() != {"FINISHED"} or any(
            l.cycles.max_bounces != k for l, k in expected.items()
        ):
            raise RuntimeError("unexpected light settings")
        bpy.data.images["Render Result"].save_render(str((out / f"cycles-{label}.png").resolve()), scene=sc)
        manifest["variants"][label] = dict(
            seed=sc.cycles.seed, changed=[l.name_full for l, n in expected.items() if n != lights[l]]
        )
finally:
    for lamp, limit in lights.items():
        lamp.cycles.max_bounces = limit
(out / "lamp-depth.json").write_text(json.dumps(manifest, indent=2))
