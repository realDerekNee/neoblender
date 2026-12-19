"""Blender geometry export only. No textures, embedded drivers, animation or renderer."""

import bpy
import numpy as np
import sys
from mathutils import Vector

key, dst = sys.argv[-2:]
graph = bpy.context.evaluated_depsgraph_get()
out = {}
for ob in sorted(bpy.context.scene.objects, key=lambda x: x.name):
    if ob.type != "MESH" or ob.hide_render:
        continue
    if key == "quay":
        pts = np.array([ob.matrix_world @ Vector(x) for x in ob.bound_box])
        lo, hi = pts.min(0), pts.max(0)
        if hi[0] < -9.9 or lo[0] > 39 or hi[1] < -10 or lo[1] > 16 or lo[2] > 18 or hi[2] < -4:
            continue
        if len(ob.data.polygons) > 5000 and any(
            i in ob.name.lower() for i in ["ivy", "cypress", "linde_tree", "wind", "tree_large"]
        ):
            continue
        if len(ob.data.polygons) < 55 and lo[0] > 12:
            continue
    else:
        if ob.name not in (
            "Desk",
            "Tea Cup",
            "Tea Pot",
            "Book",
            "Book.001",
            "Book.002",
            "Potted Plant - Bluebell",
        ):
            continue
    e = ob.evaluated_get(graph)
    mesh = e.to_mesh()
    mesh.calc_loop_triangles()
    m = np.array(e.matrix_world)
    n = len(mesh.vertices)
    if not n or not mesh.loop_triangles:
        e.to_mesh_clear()
        continue

    def read(seq, key, count, dtype="f"):
        buf = np.empty(len(seq) * count, dtype)
        seq.foreach_get(key, buf)
        return buf.reshape(-1, count)

    v = read(mesh.vertices, "co", 3) @ m[:3, :3].T + m[:3, 3]
    norm = read(mesh.vertices, "normal", 3) @ np.linalg.inv(m[:3, :3])
    norm /= np.maximum(1.0e-12, np.linalg.norm(norm, axis=1, keepdims=True))
    tri = read(mesh.loop_triangles, "vertices", 3, "i")
    if np.linalg.det(m[:3, :3]) < 0:
        tri = tri[:, ::-1]
    material = read(mesh.loop_triangles, "material_index", 1, "i").ravel()
    for mid in np.unique(material):
        group = tri[material == mid]
        ids, idx = np.unique(group.ravel(), return_inverse=True)
        name = mesh.materials[mid].name if mid < len(mesh.materials) and mesh.materials[mid] else "stone"
        prefix = f"{ob.name}|{mid}|{name}|"
        out[prefix + "p"] = v[ids].astype("<f4")
        out[prefix + "n"] = norm[ids].astype("<f4")
        out[prefix + "t"] = idx.ravel().astype("<u4")
    e.to_mesh_clear()
np.savez(dst, **out)
print("groups", len(out) // 3, "triangles", sum(v.size // 3 for k, v in out.items() if k.endswith("|t")))
