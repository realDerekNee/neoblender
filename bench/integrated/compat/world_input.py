"""Lower a linked environment for the instance compositor, without scene geometry."""
from pathlib import Path
from math import pi

import json
import bpy
import numpy as np


def panorama(scene, out):
    # Same environment projection as production/materials.py, but explicitly
    # Metal-only. This is texture conversion, not a view of the user's scene.
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "METAL"
    prefs.metalrt = "ON"
    if not any(d.use and d.type == "METAL" for d in prefs.devices):
        raise RuntimeError("Metal required for world texture conversion")
    sky = bpy.data.scenes.new("Isolated world texture")
    camera = bpy.data.cameras.new("Equirectangular lookup")
    obj = bpy.data.objects.new(camera.name, camera)
    sky.collection.objects.link(obj)
    sky.camera = obj
    try:
        sky.world = scene.world
        sky.frame_current = scene.frame_current
        camera.type = "PANO"
        camera.panorama_type = "EQUIRECTANGULAR"
        obj.rotation_euler = (pi / 2, 0, -pi / 2)
        r = sky.render
        r.engine = "CYCLES"
        sky.cycles.device = "GPU"
        sky.cycles.samples = 1
        sky.cycles.use_adaptive_sampling = sky.cycles.use_denoising = False
        sky.cycles.pixel_filter_type = "BOX"
        r.resolution_x, r.resolution_y, r.resolution_percentage = 1024, 512, 100
        r.use_compositing = r.use_sequencer = False
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        r.filepath = str(Path(out) / "project_environment.exr")
        if bpy.ops.render.render(scene=sky.name, write_still=True) != {"FINISHED"}:
            raise RuntimeError("incomplete world graph")
        image = bpy.data.images.load(r.filepath, check_existing=False)
        try:
            w, h = image.size
            data = np.empty((h, w, 4), np.float32)
            image.pixels.foreach_get(data.reshape(-1))
            if not np.isfinite(data).all():
                raise ValueError("non-finite world texture")
            return np.average(data[:, :, :3].mean(1), axis=0, weights=np.sin((np.arange(h) + 0.5) * pi / h))
        finally:
            bpy.data.images.remove(image)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.cameras.remove(camera)
        bpy.data.scenes.remove(sky)


def prepare(scope, warn):
    scene = scope["sc"]
    if not scope["project_post"] or scene.compositing_node_group is None:
        return
    world = scene.world
    bg = scope["active"](world.node_tree, "OUTPUT_WORLD") if world else None
    if bg and bg.type == "BACKGROUND" and not bg.inputs[1].is_linked:
        return
    rgb = panorama(scene, scope["out"]) if bg else (world.color[:] if world else (0., 0., 0.))
    result = bpy.data.worlds.new("Integrated world projection")
    result.use_nodes = True
    background = next(n for n in result.node_tree.nodes if n.type == "BACKGROUND")
    background.inputs[0].default_value = (*rgb, 1.0)
    background.inputs[1].default_value = 1.0
    (Path(scope["out"]) / "world_projection.json").write_text(json.dumps(list(map(float, rgb))))
    scene.world = result
    warn("linked world + compositor: constant solid-angle mean of the world, directional variation lost")
