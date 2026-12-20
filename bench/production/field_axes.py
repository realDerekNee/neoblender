"""Find the object axes needed by a planar emission field.

Older Blender files can select a different component for each Noise input
*after* a separate Mapping node. Blender's geometry Noise node does not
inherit this hidden texture mapping when copying a shader tree.
"""
from math import isclose


def noise_axes(node):
    transform = node.texture_mapping
    if (any(transform.translation) or any(transform.rotation)
            or any(not isclose(v, 1.0) for v in transform.scale)
            or transform.use_min or transform.use_max):
        return None
    axes = (transform.mapping_x, transform.mapping_y, transform.mapping_z)
    return axes[:2] if all(v in ("X", "Y", "Z", "NONE") for v in axes[:2]) else None


def field_axes(strength):
    used = set()

    def visit(socket, components="XYZ"):
        if not socket.is_linked:
            return True
        link = socket.links[0]
        n = link.from_node
        if n.mute:
            return False
        if n.type == "TEX_COORD":
            if n.object is not None or link.from_socket.name != "Object":
                return False
            used.update(axis for axis in components if axis != "NONE")
            return len(used) <= 2
        if n.type == "REROUTE":
            return visit(n.inputs[0], components)
        if n.type == "MAPPING":
            if (n.vector_type != "POINT" or any(i.is_linked for i in list(n.inputs)[1:])
                    or any(n.inputs["Rotation"].default_value)):
                return False
            return visit(n.inputs["Vector"], components)
        if n.type == "TEX_NOISE":
            axes = noise_axes(n)
            if not axes or n.noise_dimensions != "2D" or not n.inputs["Vector"].is_linked:
                return False
            return all(visit(i, axes if i.name == "Vector" else "XYZ") for i in n.inputs if i.enabled)
        if n.type in {"MATH", "VALTORGB", "VALUE", "RGB"}:
            return all(visit(i) for i in n.inputs if i.enabled)
        return False

    if not visit(strength):
        return None
    # Pad constant/one-dimensional fields to match the fixed two-axis ABI.
    return tuple("XYZ".index(a) for a in (sorted(used) + sorted(set("XYZ") - used))[:2])


def wire_noise_axes(tree, node, axes):
    if axes == ("X", "Y"):
        return
    vector = node.inputs["Vector"]
    source = vector.links[0].from_socket
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    join = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(source, split.inputs[0])
    for i, axis in enumerate(axes):
        if axis != "NONE":
            tree.links.new(split.outputs[axis], join.inputs[i])
    tree.links.new(join.outputs[0], vector)
