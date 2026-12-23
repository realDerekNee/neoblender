"""Save three single-frame mesh studies and verify the relative VDB without rendering."""

from pathlib import Path
import bpy
import json, sys, os
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

folder = Path(sys.argv[-1]).resolve()
os.environ["NB_VOLUME_CACHE"] = str(folder / "density")
for name in ["flask", "profile", "crescent"]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    spec = json.loads((folder.parent / f"{name}.json").read_text())
    compile_scene(spec)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = 0
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//" + name + "-"
    scene.cycles.samples = 256
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    for lamp in bpy.data.lights:
        if lamp.type == "SPOT":
            lamp.shadow_soft_size = 0
    bpy.data.texts.load(str(folder / (name + ".nb")), internal=True)
    dst = folder / (name + ".blend")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(dst), relative_remap=True, compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(dst))
    scene = bpy.context.scene
    assert scene.render.engine == "CYCLES" and scene.cycles.samples == 256
    np.testing.assert_allclose(scene.camera.location, spec["cameras"][0]["position"], atol=1e-5)
    for l in spec["lights"]:
        np.testing.assert_allclose(scene.objects[l["id"]].data.energy, l["energy"], rtol=1e-5)
    if name == "profile":
        vol = next(o.data for o in scene.objects if o.type == "VOLUME")
        vol.grids.load()
        assert vol.filepath.startswith("//density/") and "density" in vol.grids
    else:
        domain = [o for o in scene.objects if o.name.startswith("Fog domain")]
        assert len(domain) == 2
        for m in domain:
            assert m.type == "MESH" and len(m.data.polygons) > 12
    print("Verified", name, flush=True)
