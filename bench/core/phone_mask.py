"""CPU-only center-ray material masks for the exact Studio phone export.

Run in Blender's background Python with --disable-autoexec. Does not run
Cycles, write to the source blend, or change the rendered RGB samples.
"""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


def material(m):
    (n,) = [node for node in m.node_tree.nodes if node.type == "BSDF_PRINCIPLED"]
    bsdf = {}
    for key in (
        "Base Color",
        "Metallic",
        "Roughness",
        "IOR",
        "Specular IOR Level",
        "Coat Weight",
        "Coat Roughness",
        "Coat IOR",
        "Transmission Weight",
    ):
        socket = n.inputs[key]
        assert not socket.is_linked
        value = socket.default_value
        bsdf[key] = list(value)[:3] if key == "Base Color" else value
    return bsdf


def project(d, output):
    case = json.loads((d / "cycles/plan.json").read_text())["cases"]["phone_dark_233"]
    assert Path(bpy.data.filepath).resolve() == Path(case["blend"]).resolve()
    assert (
        hashlib.sha256(Path(case["blend"]).read_bytes()).hexdigest()
        == case["blend_sha256"]
    )
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    camera = scene.camera
    w, h = case["w"], case["h"]
    assert not camera.data.dof.use_dof and camera.data.type == "PERSP"
    assert scene.render.resolution_x * h == scene.render.resolution_y * w
    assert scene.render.pixel_aspect_x == scene.render.pixel_aspect_y
    graph = bpy.context.evaluated_depsgraph_get()
    mats = {}
    names = ["miss"]
    verts, triangles, codes = [], [], []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or not obj.visible_camera:
            continue
        obj = obj.evaluated_get(graph)
        mesh = obj.data
        (m,) = mesh.materials
        if m.name not in mats:
            names.append(m.name)
            mats[m.name] = material(m)
        mesh.calc_loop_triangles()
        i = len(verts)
        verts.extend(obj.matrix_world @ v.co for v in mesh.vertices)
        triangles.extend(tuple(i + v for v in t.vertices) for t in mesh.loop_triangles)
        codes.extend([names.index(m.name)] * len(mesh.loop_triangles))
    bvh = BVHTree.FromPolygons(verts, triangles, all_triangles=True)
    a, b, c, f = [camera.matrix_world @ p for p in camera.data.view_frame(scene=scene)]
    origin = camera.matrix_world.translation
    dx, dy = (a - f) / w, (c - f) / h
    assert (b - f - dx * w - dy * h).length < 1e-5
    labels = np.zeros((h, w), np.uint8)
    for y in range(h):
        ray = f - origin + dy * (y + 0.5)
        for x in range(w):
            tri = bvh.ray_cast(origin, (ray + dx * (x + 0.5)).normalized())[2]
            if tri is not None:
                labels[y, x] = codes[tri]
    np.savez_compressed(output / "phone-mask.npz", index=labels)
    metadata = {
        "blend_sha256": case["blend_sha256"],
        "version": bpy.app.version_string,
        "names": names,
        "materials": mats,
        "pixels": np.bincount(labels.ravel(), minlength=len(names)).tolist(),
    }
    (output / "phone-materials.json").write_text(json.dumps(metadata, indent=2))
    print(dict(zip(names, metadata["pixels"])))


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    assert 1 <= len(args) <= 2
    output = Path(args[-1]).resolve()
    output.mkdir(exist_ok=True, parents=True)
    project(Path(args[0]).resolve(), output)
