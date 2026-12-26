"""Provide absent Render Layers outputs to the stock Blender compositor.

Only used in a fresh postprocessing process. No Cycles image, reference or
scene identifiers enter this module. Preserve the original OCIO and nodes.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import release_policy

original_passes = release_policy.input_passes


def distance_plane(sc, width, height):
    # The instance film does not store primary hit distances. Reproject
    # the evaluated scene on a coarse grid. Avoid a second beauty render.
    graph = bpy.context.evaluated_depsgraph_get()
    cam = sc.camera.evaluated_get(graph)
    transform = cam.matrix_world.normalized()
    rect = np.array(cam.data.view_frame(scene=sc))
    low, high = rect.min(0), rect.max(0)
    ortho = cam.data.type == "ORTHO"
    forward = transform.to_3x3() @ Vector((0, 0, -1))
    near, far = cam.data.clip_start, cam.data.clip_end
    nx, ny = (width + 19) // 20, (height + 19) // 20
    buf = np.full((ny, nx), 1e10, np.float32)
    for row in range(ny):
        for col in range(nx):
            screen = low + (high - low) * ((col + 0.5) / nx, (row + 0.5) / ny, 0)
            origin = transform.translation
            if ortho:
                origin = transform @ Vector((screen[0], screen[1], 0.0))
            direction = forward if ortho else (transform.to_3x3() @ Vector(screen)).normalized()
            hit, point, *_ = sc.ray_cast(graph, origin + near * direction, direction, distance=far - near)
            if hit:
                buf[row, col] = (point - origin).length
    return buf[np.arange(height)[:, None] * ny // height, np.arange(width) * nx // width]


def approximate(name, depth, scene, cfg):
    if name == "Depth":
        return depth[..., None]
    if name == "Environment":
        record = Path(cfg["source"]) / "world_projection.json"
        rgb = json.loads(record.read_text()) if record.exists() else list(scene.world.color)
        return (depth[..., None] >= 1e10) * np.array(rgb)
    if name == "Mist":
        mist = scene.world.mist_settings
        x = np.clip((depth - mist.start) / max(1e-8, mist.depth), 0, 1)
        power = {"QUADRATIC": 2, "INVERSE_QUADRATIC": 0.5}.get(mist.falloff, 1)
        return (x ** power)[..., None]
    raise ValueError(f"unmapped compositor channel {name}")


def passes(tree):
    supported = {"Image", "Ambient Occlusion", "Emission"}
    layers = {link.from_node.layer for link in tree.links if link.from_node.type == "R_LAYERS"}
    if len(layers) > 1:
        print("COMPAT_WARNING multiple view layers share the evaluated Combined input", flush=True)
    pending = [(link.from_node, link.from_socket.name, link.to_socket) for link in tree.links
               if link.from_node.type == "R_LAYERS" and link.from_socket.name not in supported]
    depth, nodes = None, {}
    for layer, name, target in pending:
        if name == "Noisy Image":
            print("COMPAT_WARNING Noisy Image uses instance Combined before project compositing", flush=True)
            source = layer.outputs["Image"]
        else:
            sc = bpy.context.scene
            w, h = sc.render.resolution_x, sc.render.resolution_y
            if name not in nodes:
                print(f"COMPAT_WARNING {name} uses coarse camera visibility, no transparency or motion", flush=True)
                if depth is None:
                    depth = distance_plane(sc, w, h)
                pixels = np.ones((h, w, 4), dtype=np.float32)
                pixels[:, :, :3] = approximate(name, depth, sc, json.loads(sys.argv[-1]))
                image = bpy.data.images.new("Projected " + name, width=w, height=h, float_buffer=True, alpha=True)
                image.pixels.foreach_set(pixels.ravel())
                image.update()
                node = tree.nodes.new("CompositorNodeImage")
                node.image = image
                nodes[name] = node
            source = nodes[name].outputs["Image"]
        tree.links.new(source, target)
    return original_passes(tree)


release_policy.input_passes = passes
