"""Shader node groups, opened into the material that uses them.

The converter reads a material by walking from its output to the BSDFs. A group that holds the BSDF (a studio's one
paper shader for a whole film, a library's glass) stopped that walk, and its colours baked black. `open_groups`
copies such groups' nodes into the material, as Ungroup does in the node editor (which needs a window).
"""

SKIP = {"name", "location", "location_absolute", "width", "height", "parent", "select", "node_tree", "color",
        "use_custom_color", "show_options", "show_preview", "show_texture", "hide", "label", "rna_type"}


def _copy_props(a, b, skip=()):
    for p in a.bl_rna.properties:
        if p.is_readonly or p.identifier in skip:
            continue
        try:
            setattr(b, p.identifier, getattr(a, p.identifier))
        except (AttributeError, TypeError, ValueError):
            pass


def _copy_ramp(a, b):
    _copy_props(a, b)
    while len(b.elements) > 1:
        b.elements.remove(b.elements[-1])
    for i, e in enumerate(a.elements):
        t = b.elements[0] if i == 0 else b.elements.new(e.position)
        t.position, t.color = e.position, tuple(e.color)


def _copy_curves(a, b):
    _copy_props(a, b)
    for ca, cb in zip(a.curves, b.curves):
        while len(cb.points) > len(ca.points):
            cb.points.remove(cb.points[-1])
        while len(cb.points) < len(ca.points):
            cb.points.new(0.5, 0.5)
        for pa, pb in zip(ca.points, cb.points):
            pb.location, pb.handle_type = tuple(pa.location), pa.handle_type
    b.update()


def _copy_node(nt, n):
    c = nt.nodes.new(n.bl_idname)
    if getattr(n, "node_tree", None) is not None:
        c.node_tree = n.node_tree
    _copy_props(n, c, SKIP)
    for k, copy in (("color_ramp", _copy_ramp), ("mapping", _copy_curves), ("image_user", _copy_props),
                    ("texture_mapping", _copy_props), ("color_mapping", _copy_props)):
        if hasattr(getattr(n, k, None), "bl_rna"):
            copy(getattr(n, k), getattr(c, k))
    for a, b in list(zip(n.inputs, c.inputs)) + list(zip(n.outputs, c.outputs)):
        if hasattr(a, "default_value") and a.type == b.type:
            try:
                b.default_value = a.default_value
            except (AttributeError, TypeError, ValueError):
                pass
    return c


def _at(sockets, s):
    return next(i for i, x in enumerate(sockets) if x == s)


def _constant(nt, s, like):
    """An output that gives socket `s`'s own value, of its own type (Blender converts it to `like`'s on the way)."""
    if s.type == "RGBA":
        n = nt.nodes.new("ShaderNodeRGB")
        n.outputs[0].default_value = tuple(s.default_value)
    elif s.type == "VECTOR":
        n = nt.nodes.new("ShaderNodeCombineXYZ")
        for i in range(3):
            n.inputs[i].default_value = s.default_value[i]
    else:
        n = nt.nodes.new("ShaderNodeValue")
        n.outputs[0].default_value = float(s.default_value)
    return n.outputs[0]


def _feed(nt, value, target):
    """Give `target` what `value` stands for: an output to link, or an unlinked socket whose value counts."""
    if value is None:
        return
    if value.is_output:
        nt.links.new(value, target)
    elif value.type == "SHADER" or not hasattr(value, "default_value"):
        return
    elif getattr(target, "hide_value", False) and not any(value.default_value if value.type == "VECTOR" else [1]):
        return  # an unset normal or coordinate: the node's own default
    elif value.type == target.type and target.node.bl_idname != "NodeReroute":  # a reroute's own value isn't read
        target.default_value = value.default_value
    else:
        nt.links.new(_constant(nt, value, target), target)


def _open(nt, group):
    tree = group.node_tree
    copies = {n: _copy_node(nt, n) for n in tree.nodes
              if n.bl_idname not in ("NodeGroupInput", "NodeGroupOutput", "NodeFrame")}
    outs = [n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"]
    out = next((n for n in outs if n.is_active_output), outs[0] if outs else None)

    def outside(i):
        s = group.inputs[i]
        return s.links[0].from_socket if s.links else s

    given = {}  # the group's output sockets, by index
    for l in list(tree.links):
        if not l.is_valid or l.is_muted:
            continue
        src = (outside(_at(l.from_node.outputs, l.from_socket)) if l.from_node.bl_idname == "NodeGroupInput"
               else copies[l.from_node].outputs[_at(l.from_node.outputs, l.from_socket)])
        if l.to_node == out:
            given[_at(out.inputs, l.to_socket)] = src
        elif l.to_node in copies:
            _feed(nt, src, copies[l.to_node].inputs[_at(l.to_node.inputs, l.to_socket)])
    for i, s in enumerate(group.outputs):
        value = given.get(i, out.inputs[i] if out is not None and i < len(out.inputs) else None)
        for t in [l.to_socket for l in s.links]:
            for l in list(t.links):
                nt.links.remove(l)
            _feed(nt, value, t)
    nt.nodes.remove(group)


def open_groups(mat, limit=200):
    """Open every node group with a shader among its outputs; returns how many."""
    if not (mat and mat.use_nodes and mat.node_tree):
        return 0
    nt, opened = mat.node_tree, 0
    while opened < limit:
        g = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeGroup" and n.node_tree and not n.mute
                  and any(s.type == "SHADER" for s in n.outputs)), None)
        if g is None:
            break
        _open(nt, g)
        opened += 1
    return opened
