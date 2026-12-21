"""Write a controlled .blend and validate the multiplier on 32-bit CPU EXRs."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

folder=Path(sys.argv[sys.argv.index("--")+1])
scene=bpy.context.scene
scene.render.engine="CYCLES"
scene.cycles.device="CPU"
scene.cycles.samples=8
scene.cycles.seed=42
scene.cycles.use_adaptive_sampling=False
scene.cycles.use_denoising=False
scene.render.resolution_x=scene.render.resolution_y=64
scene.render.resolution_percentage=100
scene.render.use_compositing=False
scene.render.use_sequencer=False
scene.view_settings.exposure=0
scene.render.image_settings.file_format="OPEN_EXR"
scene.render.image_settings.color_mode="RGB"
scene.render.image_settings.color_depth="32"
scene.cycles.film_exposure=5
bpy.ops.wm.save_as_mainfile(filepath=str(folder/"film.blend"),compress=True)
rows=[]
for gain in [1,5,.25,0]:
    scene.cycles.film_exposure=gain
    file=folder/(str(gain)+".exr")
    scene.render.filepath=str(file)
    bpy.ops.render.render(write_still=True)
    image=bpy.data.images.load(str(file),check_existing=False)
    rgb=np.array(image.pixels[:],dtype=np.float32).reshape(64,64,4)[:,:,:3]
    if gain==1: base=rgb.copy()
    assert np.isfinite(rgb).all() and base.mean()>0
    rows.append(dict(mean=float(rgb.mean(dtype="d")),peak=float(rgb.max()),film=scene.cycles.film_exposure,
                maximum_error=float(np.max(np.abs(rgb-gain*base))),view=scene.view_settings.exposure))
    bpy.data.images.remove(image)
(folder/"reference.json").write_text(json.dumps(dict(version=bpy.app.version_string,device=scene.cycles.device,
    seed=scene.cycles.seed,spp=scene.cycles.samples,minimum=scene.cycles.bl_rna.properties["film_exposure"].hard_min,
    results=rows),indent=2))
