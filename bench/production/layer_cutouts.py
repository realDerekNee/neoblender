"""Retain side-dependent visibility when a procedural group exceeds the surface compiler."""

from node_graph import Compiler, Unsupported, require

SIDE = 384  # Materials.bake's unlit input atlas


def linked(socket):
    for _ in range(32):
        if not socket or not socket.is_linked:
            return None
        node = socket.links[0].from_node
        if node.type != "REROUTE":
            return node
        socket = node.inputs[0]


class SidedInput(Compiler):
    def input(self, socket, shift=0):
        if socket == self.tint:
            require(not shift, "shifted side tint")
            return self.emit("image8", [self.coord("UV")], 64, [[self.index, SIDE, SIDE, 0]])
        if socket == self.normal:
            return self.coord("Normal", shift)
        return super().input(socket, shift)


def sided_group(root):
    """Only match an explicit Backfacing mix with a transparent branch and a UV tint."""
    if not root or root.type != "MIX_SHADER" or root.mute:
        return
    factor = root.inputs[0]
    geo = linked(factor)
    if not geo or geo.type != "NEW_GEOMETRY" or factor.links[0].from_socket.name != "Backfacing":
        return
    branches = [linked(socket) for socket in root.inputs[1:]]
    if not all(branches) or {n.type for n in branches} != {"BSDF_TRANSPARENT", "GROUP"}:
        return
    group = next(n for n in branches if n.type == "GROUP")
    tint = group.inputs.get("Diffuse Color")
    field = linked(tint)
    if not field or field.type != "GROUP" or tint.type != "RGBA":
        return
    uv = linked(field.inputs.get("Vector"))
    if not uv or uv.type != "UVMAP" or uv.from_instancer or uv.uv_map not in ("", "UVMap"):
        return
    return tint, group.inputs.get("Normal"), uv.uv_map


def recover(materials, key, mat, root, out):
    match = sided_group(root)
    if not match:
        return
    audit = materials.audit[key]
    prog = SidedInput(out, materials.node_images)
    prog.tint, prog.normal, name = match
    if name:
        prog.uv_names.add(name)
    prog.index = len(materials.node_images)
    prog.issues.append("unlit group tint on UV chart, smooth shading normal instead of linked normal")
    try:
        result = prog.compile(root, mat)
        require(len(materials.node_images) == prog.index, "additional side texture")
        require("node_graph" in result and result.get("node_transparent"), "missing side coverage")
    except Unsupported as exc:
        audit["approximations"].append("side coverage unavailable: " + str(exc))
        return
    tile = materials.tile(mat, prog.tint, "Color")
    materials.node_images[("side", key)] = (prog.index, SIDE * SIDE // 4)
    result["side_input"] = dict(tile=tile, index=prog.index, side=SIDE)
    materials.table[key] = result
    audit.update(path="sided-nodes", approximations=prog.issues)
