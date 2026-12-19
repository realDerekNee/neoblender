"""Convex emission-only volumes on the layer path.

Store local XY emission strength, independent of camera, resolution, lights
and occluders. Clip each path segment against the six world-space planes in
Metal. Disjoint, nested and intersecting emitters simply add their radiance.
"""

import bpy
import numpy as np
from height_fields import geometry_field
from node_graph import require

SIDE = 256


def emission(mat):
    if not mat or not mat.node_tree:
        return None
    output = next(
        (
            n
            for n in mat.node_tree.nodes
            if n.type == "OUTPUT_MATERIAL" and n.is_active_output and n.target in {"CYCLES", "ALL"}
        ),
        None,
    )
    if not output or output.inputs["Surface"].is_linked or not output.inputs["Volume"].is_linked:
        return None
    shader = output.inputs["Volume"].links[0].from_node
    return shader if shader.type == "EMISSION" else None


def static_color(socket):
    for _ in range(12):
        if not socket.is_linked:
            return list(socket.default_value[:3])
        plug = socket.links[0].from_socket
        node = plug.node
        if node.type == "RGB":
            return list(plug.default_value[:3])
        if node.type != "GROUP":
            return None
        group = next(n for n in node.node_tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output)
        socket = group.inputs[list(node.outputs).index(plug)]
    return None


def xy_field(socket):
    if not socket.is_linked:
        return True
    n = socket.links[0].from_node
    if n.mute or n.type not in {
        "MATH",
        "TEX_NOISE",
        "MAPPING",
        "TEX_COORD",
        "VALTORGB",
        "VALUE",
        "RGB",
        "REROUTE",
    }:
        return False
    if n.type == "TEX_COORD":
        return n.object is None and socket.links[0].from_socket.name == "Object"
    if n.type == "MAPPING":
        rot = n.inputs["Rotation"]
        if rot.is_linked or any(abs(v) > 1.0e-7 for v in rot.default_value[:2]):
            return False
    if n.type == "TEX_NOISE" and (n.noise_dimensions != "2D" or not n.inputs["Vector"].is_linked):
        return False
    return all(xy_field(i) for i in n.inputs if i.enabled and i.is_linked)


def capture(o, matrix, layer, queue):
    if (
        o.type != "MESH"
        or len(o.material_slots) != 1
        or len(o.data.vertices) != 8
        or len(o.data.polygons) != 6
    ):
        return False
    mat = layer.material_override or o.material_slots[0].material
    shader = emission(mat)
    if shader is None:
        return False
    rgb = static_color(shader.inputs["Color"])
    strength = shader.inputs["Strength"]
    if rgb is None or not xy_field(strength):
        return False
    camera = o.visible_camera and not o.original.indirect_only_get(view_layer=layer)
    indirect = o.visible_diffuse or o.visible_glossy or o.visible_transmission or o.visible_volume_scatter
    mask = int(camera) | (int(indirect) << 1)
    if not mask:
        return True
    mesh = o.data
    local = np.array([v.co[:] for v in mesh.vertices])
    lo, hi = local.min(axis=0), local.max(axis=0)
    if np.any(hi - lo < 1.0e-7):
        return False
    inverse = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    planes = []
    for face in mesh.polygons:
        if len(face.vertices) != 4:
            return False
        n = np.array(face.normal[:])
        d = -n @ local[face.vertices[0]]
        # Some old boxes have inward winding. Orient the clipping
        # half-spaces from the centroid, independently of mesh winding.
        if n @ local.mean(axis=0) + d > 0:
            n, d = -n, -d
        error = local @ n + d
        if abs(error[list(face.vertices)]).max() > 1.0e-4 or error.max() > 1.0e-4:
            return False
        planes.append((np.r_[n, d] @ inverse).tolist())
    uv = inverse[:2, :].copy()
    uv[:, 3] -= lo[:2]
    uv /= (hi - lo)[:2, None]
    grid = SIDE if strength.is_linked else 0
    if not grid:
        rgb = [v * strength.default_value for v in rgb]
    item = {
        "name": o.original.name,
        "material": mat.name_full,
        "planes": planes,
        "uv": uv.tolist(),
        "rgb": rgb,
        "mask": mask,
        "side": grid,
    }
    queue.append((item, mat.original, lo, hi))
    return True


def sample_grid(scene, mat, lo, hi):
    tree = geometry_field(
        mat, [(("pos", "Object", ""), "nb_xy", "FLOAT_VECTOR")], emission(mat).inputs["Strength"]
    )
    mesh = bpy.data.meshes.new("Volume coordinates")
    obj = bpy.data.objects.new("Volume samples", mesh)
    scene.collection.objects.link(obj)
    try:
        mesh.vertices.add(SIDE**2)
        grid = np.linspace(lo, hi, SIDE, dtype=np.float32)
        points = np.empty((SIDE, SIDE, 3), np.float32)
        points[:, :, 0] = grid[None, :, 0]
        points[:, :, 1] = grid[:, None, 1]
        points[:, :, 2] = 0
        attr = mesh.attributes.new("nb_xy", "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", points.ravel())
        mesh.update()
        obj.modifiers.new("Strength", "NODES").node_group = tree
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        output = obj.evaluated_get(dg).data.attributes.get("nb_displacement")
        require(output and len(output.data) == SIDE**2, "missing volume field")
        values = np.empty(SIDE**2, np.float32)
        output.data.foreach_get("value", values)
        require(np.isfinite(values).all(), "nonfinite emission grid")
        return values
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.node_groups.remove(tree)


def finish(queue, result, out):
    if not queue:
        return
    original = bpy.context.window.scene
    scene = bpy.data.scenes.new("Volume inputs")
    result["emissive_fields"] = []
    try:
        bpy.context.window.scene = scene
        for index, (item, mat, lo, hi) in enumerate(queue):
            if item["side"]:
                values = sample_grid(scene, mat, lo, hi)
                item["range"] = [float(values.min()), float(values.max())]
                values.astype("<f4").tofile(out / f"emission{index}.bin")
            result["emissive_fields"].append(item)
    finally:
        bpy.context.window.scene = original
        bpy.data.scenes.remove(scene)
