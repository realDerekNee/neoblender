"""Apply the same RNA edit in the live bridge and in an independent full Blender export."""
import bpy


def stage_cameras(sc, sequence):
    """Give the demo files a second camera before switching. Never save the file."""
    for change in sequence:
        if change["kind"] != "camera" or "setup" not in change:
            continue
        name = change["name"]
        if name in bpy.data.objects:
            raise ValueError("benchmark camera already exists")
        bpy.context.view_layer.update()
        config = change["setup"]
        data = sc.camera.data.copy()
        data.lens = config["lens"]
        other = bpy.data.objects.new(name, data)
        sc.collection.objects.link(other)
        other.matrix_world = sc.camera.matrix_world.copy()
        other.location.x += config["offset_x"]
        bpy.context.view_layer.update()


# Only the current session owns these RNA handles. The benchmark never saves
# the modified scene and unwinds changes in reverse order.
_original = {}


def rewire(edit):
    m = bpy.data.materials[edit["name"]]
    nt = m.node_tree
    target = nt.nodes[edit["node"]].inputs[edit["input"]]
    if m.library or nt.animation_data or not target.is_linked or target.type != "RGBA":
        raise ValueError("requires a local linked color input")
    key = (m.name_full, edit["node"], edit["input"])
    if edit.get("undo"):
        hue, tint, source = _original.pop(key)
        nt.nodes.remove(hue)
        nt.nodes.remove(tint)
        nt.links.new(source, target)
    else:
        if key in _original:
            raise ValueError("already rewired")
        source = target.links[0].from_socket
        hue = nt.nodes.new("ShaderNodeHueSaturation")
        tint = nt.nodes.new("ShaderNodeMixRGB")
        hue.inputs["Hue"].default_value = edit["hue"]
        tint.blend_type = "MULTIPLY"
        tint.inputs[0].default_value = 1.
        tint.inputs[2].default_value = edit["tint"]
        nt.links.new(source, hue.inputs["Color"])
        nt.links.new(hue.outputs[0], tint.inputs[1])
        nt.links.new(tint.outputs[0], target)
        _original[key] = hue, tint, source
    return m


def topology(obj, edit):
    import bmesh
    key = (obj.name_full,)
    if edit.get("undo"):
        changed = obj.data
        obj.data = _original.pop(key)
        bpy.data.meshes.remove(changed)
        return obj
    if key in _original or obj.data.library or obj.data.color_attributes:
        raise ValueError("requires a local independent mesh")
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if edit["op"] == "inset":
            bmesh.ops.inset_individual(bm, faces=list(bm.faces), thickness=edit["thickness"],
                                        depth=edit["depth"], use_even_offset=True)
        elif edit["op"] == "cut":
            axis = edit["axis"]
            coords = [v.co[axis] for v in bm.verts]
            point, normal = [0.] * 3, [0.] * 3
            point[axis] = (min(coords) + max(coords)) / 2
            normal[axis] = 1.
            bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=point,
                                    plane_no=normal, clear_outer=True, dist=1e-6)
        else:
            raise ValueError("unsupported topology operation")
        bm.normal_update()
        changed = obj.data.copy()
        bm.to_mesh(changed)
        changed.update()
        _original[key] = obj.data
        obj.data = changed
    finally:
        bm.free()
    return obj


def apply(sc, edit):
    kind = edit["kind"]
    if kind == "node":
        return rewire(edit)
    if kind == "material":
        m = bpy.data.materials[edit["name"]]
        socket = m.node_tree.nodes[edit["node"]].inputs[edit["input"]]
        if socket.is_linked or m.library or m.node_tree.animation_data:
            raise ValueError("requires a local constant input")
        socket.default_value = edit["value"]
        return m
    if kind == "camera":
        if "name" in edit:
            other = sc.objects[edit["name"]]
            if other.type != "CAMERA":
                raise ValueError("expected a camera")
            sc.camera = other
        if "lens" in edit:
            sc.camera.data.lens = edit["lens"]
        return sc.camera
    if kind not in ("object", "light", "topology"):
        raise ValueError(kind)
    o = sc.objects[edit["name"]]
    if (o.type != ("MESH" if kind != "light" else "LIGHT") or o.library or o.parent or o.children
            or o.modifiers or o.constraints or o.animation_data or o.data.animation_data
            or o.is_instancer or o.delta_location.length or getattr(o.data, "shape_keys", None)):
        raise ValueError("requires an independent static object")
    if kind == "topology":
        return topology(o, edit)
    o.location[edit["axis"]] = edit["value"]
    return o
