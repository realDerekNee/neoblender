"""Lower a linked environment for the instance compositor, without scene geometry."""
from pathlib import Path
from math import pi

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
        sky.cycles.samples = 4
        sky.cycles.use_adaptive_sampling = sky.cycles.use_denoising = False
        sky.cycles.pixel_filter_type = "BOX"
        r.resolution_x, r.resolution_y, r.resolution_percentage = 2048, 1024, 100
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
            # Blender stores the south pole first. The Metal sampler indexes
            # rows from the north pole and uses the same rotation as production.
            data[::-1, :, :3].astype("<f4").tofile(Path(out) / "world.rgb")
            return [w, h]
        finally:
            bpy.data.images.remove(image)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.cameras.remove(camera)
        bpy.data.scenes.remove(sky)


def prepare(scope, warn):
    scene = scope["sc"]
    world = scene.world
    bg = scope["active"](world.node_tree, "OUTPUT_WORLD") if world and world.node_tree else None
    if bg and (bg.type != "BACKGROUND" or any(s.is_linked for s in bg.inputs[:2])):
        scope["environment"] = panorama(scene, scope["out"])
    tree = scene.compositing_node_group if scope["project_post"] else None
    passes = {link.from_socket.name for link in tree.links
              if link.from_node.type == "R_LAYERS" and
              (not scope.get("layer_name") or link.from_node.layer == scope["layer_name"])} if tree else set()
    scope["depth_pass"] = "Depth" in passes
    if passes & {"Depth", "Mist", "Environment", "Noisy Image", "Ambient Occlusion"}:
        m = world.mist_settings if world else None
        exponent = {"LINEAR": 1., "QUADRATIC": 2., "INVERSE_QUADRATIC": .5}
        scope["camera_passes"] = [
            m.start if m else 0., 1. / m.depth if m and m.depth > 0 else 0.,
            exponent[m.falloff] if m else 1., int("Ambient Occlusion" in passes),
        ]
