"""Carry generated texture coordinates through Blender's deformation stack."""
import numpy as np


DEFORM = frozenset({
    "ARMATURE", "CAST", "CORRECTIVE_SMOOTH", "CURVE", "DISPLACE", "HOOK",
    "LAPLACIANDEFORM", "LAPLACIANSMOOTH", "LATTICE", "MESH_DEFORM", "SHRINKWRAP",
    "SIMPLE_DEFORM", "SMOOTH", "SURFACE_DEFORM", "WARP", "WAVE",
})


def request_rest_positions(objects):
    """Request a depsgraph attribute. Do not touch pre-existing user attributes."""
    for obj in objects:
        if obj.type != "MESH" or obj.library or obj.hide_render:
            continue
        if not (obj.data.shape_keys or any(m.show_render and m.type in DEFORM for m in obj.modifiers)):
            continue
        if "rest_position" not in obj.data.attributes and hasattr(obj, "add_rest_position_attribute"):
            obj.add_rest_position_attribute = True


def texture_bounds(mesh, lo, hi):
    """Explicit texture space can extend far outside the geometry bounds."""
    if getattr(mesh, "use_auto_texspace", True):
        return lo, hi
    center = np.asarray(mesh.texspace_location, np.float32)
    radius = np.asarray(mesh.texspace_size, np.float32)
    return center - radius, center + radius


def from_rest(original, mesh, graph):
    if not original or "Generated" not in graph["needs"] or not getattr(original, "add_rest_position_attribute", False):
        return None
    attr = mesh.attributes.get("rest_position")
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_VECTOR":
        return None
    source = original.data
    if not hasattr(source, "texspace_size"):
        return None
    value = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    attr.data.foreach_get("vector", value.ravel())
    size = np.asarray(source.texspace_size, np.float32)
    value -= np.asarray(source.texspace_location, np.float32)
    value *= np.divide(0.5, size, out=np.zeros(3, np.float32), where=size != 0)
    value += 0.5
    return value


def bind_generated(material):
    """Only change the per-mesh instance. The same graph may also be on an undeformed mesh."""
    graph = material["node_graph"]
    index = len(material["channels"])
    if index >= 8:
        raise ValueError("generated coordinates exceed instance channel budget")
    def remap(op):
        code, mode, ids, data = op
        if code != "coord" or mode not in (0, 32, 64):
            return op
        field = {0: 0, 32: 5, 64: 6}[mode]
        return ["channel_data", index * 8 + field, ids, data]

    material["node_graph"] = dict(graph, ops=[remap(op) for op in graph["ops"]])
    material["channels"] = [*material["channels"], ("generated", "rest_position")]
