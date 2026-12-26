"""Blender prelude for a read-only record of each loaded product project."""
import json

import bpy


@bpy.app.handlers.persistent
def product_pose(*_):
    scene = bpy.context.scene
    obj = scene.camera
    camera = obj.data
    r = scene.render
    record = dict(camera=obj.name, frame=scene.frame_current,
                  camera_world=[list(row) for row in obj.matrix_world],
                  projection=camera.type, lens_mm=camera.lens, sensor_fit=camera.sensor_fit,
                  sensor_mm=[camera.sensor_width, camera.sensor_height],
                  shift=[camera.shift_x, camera.shift_y], pixel_aspect=[r.pixel_aspect_x, r.pixel_aspect_y],
                  dof=camera.dof.use_dof, focus_distance=camera.dof.focus_distance,
                  fstop=camera.dof.aperture_fstop, transparent=r.film_transparent,
                  compositor=bool(r.use_compositing and scene.compositing_node_group is not None),
                  layers=[[layer.name, layer.samples] for layer in scene.view_layers if layer.use])
    print("PRODUCT_VIEW", json.dumps(record), flush=True)


bpy.app.handlers.load_post.append(product_pose)
