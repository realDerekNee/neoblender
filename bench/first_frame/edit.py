"""Apply the same RNA edit in the live bridge and in an independent full Blender export."""
import bpy


def apply(sc, edit):
    kind = edit["kind"]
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
    if kind not in ("object", "light"):
        raise ValueError(kind)
    o = sc.objects[edit["name"]]
    if (o.type != ("MESH" if kind == "object" else "LIGHT") or o.library or o.parent or o.children
            or o.modifiers or o.constraints or o.animation_data or o.data.animation_data
            or o.is_instancer or o.delta_location.length or getattr(o.data, "shape_keys", None)):
        raise ValueError("requires an independent static object")
    o.location[edit["axis"]] = edit["value"]
    return o
