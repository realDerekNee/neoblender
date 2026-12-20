import json
import sys
from pathlib import Path

import bpy

job = json.loads(sys.argv[sys.argv.index("--") + 1])
out = Path(job["out"])
sc = bpy.data.scenes[job["loaded_scene"]] if job.get("loaded_scene") else bpy.context.scene
r = sc.render
r.resolution_x = round(job["height"] * r.resolution_x / r.resolution_y)
r.resolution_y = job["height"]
r.resolution_percentage = 100
r.use_border = r.use_sequencer = r.use_compositing = r.film_transparent = False
r.dither_intensity = 0
r.threads_mode = "FIXED"
r.threads = 5
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "None"
sc.view_settings.gamma = 1
sc.view_settings.use_curve_mapping = False
