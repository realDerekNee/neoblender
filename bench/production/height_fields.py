"""Evaluate compound object-space displacement during Blender mesh capture.

A Blender Geometry Nodes field is evaluated on the *render* mesh's unique
loops. Read height values only, before launching Neo. No camera images or
light-transport results are involved. Unsupported field graphs fail closed.
"""

import gzip
import shutil

import bpy
import numpy as np
from displacement import move
from node_graph import Unsupported, require


def root(material):
    output = next(
        n
        for n in material.node_tree.nodes
        if n.type == "OUTPUT_MATERIAL" and n.is_active_output and n.target in ("ALL", "CYCLES")
    )
    node = output.inputs["Displacement"].links[0].from_node
    require(
        node.type == "DISPLACEMENT" and node.space == "OBJECT" and not node.inputs["Normal"].is_linked,
        "only object-space displacement fields",
    )
    return node


def ramp(src, dst):
    dst.color_mode = src.color_mode
    dst.interpolation = src.interpolation
    dst.hue_interpolation = src.hue_interpolation
    for i, point in enumerate(src.elements):
        e = dst.elements[i] if i < 2 else dst.elements.new(point.position)
        e.color = point.color
        e.position = point.position


def mapping(src, dst):
    src.initialize()
    dst.initialize()
    for k in (
        "extend",
        "tone",
        "use_clip",
        "clip_min_x",
        "clip_min_y",
        "clip_max_x",
        "clip_max_y",
        "black_level",
        "white_level",
    ):
        if hasattr(src, k):
            setattr(dst, k, getattr(src, k))
    for a, b in zip(src.curves, dst.curves, strict=True):
        pts = list(a.points)
        for pt, ref in zip((b.points[0], b.points[-1]), (pts[0], pts[-1]), strict=True):
            pt.location = ref.location
            pt.handle_type = ref.handle_type
        for ref in pts[1:-1]:
            item = b.points.new(*ref.location)
            item.handle_type = ref.handle_type
    dst.update()


def identifier(n, o):
    if n.type == "ATTRIBUTE":
        require(
            n.attribute_type in ("GEOMETRY", "OBJECT", "INSTANCER"),
            "unsupported attribute " + n.attribute_type,
        )
        return (n.attribute_type, n.attribute_name, o.name)
    if n.type == "UVMAP":
        return ("uv", n.uv_map, "")
    if n.type == "TEX_COORD":
        require(
            not n.object and o.name in ("Object", "Generated", "UV"), "unsupported displacement coordinates"
        )
        return ("uv", "", "") if o.name == "UV" else ("pos", o.name, "")
    return None


def leaves(node, feeds=None):
    found = set()
    seen = set()

    def walk(s, groups):
        if not s.is_linked:
            return
        o = s.links[0].from_socket
        n = o.node
        key = (groups, o)
        if key in seen:
            return
        seen.add(key)
        require(len(groups) < 16, "invalid field group")
        if n.mute:
            walk(next(link.from_socket for link in n.internal_links if link.to_socket == o), groups)
            return
        key = identifier(n, o)
        if key:
            found.add(key)
        elif n.type == "GROUP":
            end = next(i for i in n.node_tree.nodes if i.type == "GROUP_OUTPUT" and i.is_active_output)
            walk(end.inputs[list(n.outputs).index(o)], (*groups, n))
        elif n.type == "GROUP_INPUT":
            walk(groups[-1].inputs[list(n.outputs).index(o)], groups[:-1])
        else:
            for i in n.inputs:
                if i.enabled:
                    walk(i, groups)

    for i, path in feeds if feeds is not None else [(s, ()) for s in list(node.inputs)[:3]]:
        walk(i, path)
    return sorted(found)


def geometry_field(mat, fields, strength=None, feeds=None):
    tree = bpy.data.node_groups.new("Displacement capture", "GeometryNodeTree")
    nodes = tree.nodes
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    start = nodes.new("NodeGroupInput")
    end = nodes.new("NodeGroupOutput")
    store = nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type = "FLOAT"
    store.domain = "POINT"
    store.inputs["Name"].default_value = "nb_displacement"
    tree.links.new(start.outputs[0], store.inputs["Geometry"])
    tree.links.new(store.outputs["Geometry"], end.inputs[0])
    inputs = {}
    for key, name, kind in fields:
        read = nodes.new("GeometryNodeInputNamedAttribute")
        read.data_type = kind
        read.inputs["Name"].default_value = name
        inputs[key] = read.outputs["Attribute"]
    memo = {}

    def wire(src, dst, groups=()):
        if not src.is_linked:
            if hasattr(src, "default_value") and hasattr(dst, "default_value"):
                value = src.default_value
                if src.type in ("RGBA", "VECTOR") and dst.type == "VALUE":
                    value = np.mean(value[:3])
                elif src.type == "VALUE" and dst.type in ("VECTOR", "RGBA"):
                    value = (value,) * 3 + ((1.0,) if dst.type == "RGBA" else ())
                elif src.type == "VECTOR" and dst.type == "RGBA":
                    value = tuple(value[:3]) + (1.0,)
                elif src.type == "RGBA" and dst.type == "VECTOR":
                    value = tuple(value[:3])
                dst.default_value = value
            return
        o = src.links[0].from_socket
        n = o.node
        if n.mute:
            wire(next(link.from_socket for link in n.internal_links if link.to_socket == o), dst, groups)
            return
        key = identifier(n, o)
        if key:
            tree.links.new(inputs[key], dst)
            return
        index = list(n.outputs).index(o)
        if n.type == "GROUP":
            outlet = next(i for i in n.node_tree.nodes if i.type == "GROUP_OUTPUT" and i.is_active_output)
            wire(outlet.inputs[index], dst, (*groups, n))
            return
        if n.type == "GROUP_INPUT":
            wire(groups[-1].inputs[index], dst, groups[:-1])
            return
        if n.type == "REROUTE":
            wire(n.inputs[0], dst, groups)
            return
        if n.type == "MAPPING":
            require(n.vector_type == "POINT", "non-point field mapping")
            # Point mapping applies scale, XYZ Euler rotation, then translation.
            # Rotation about the origin must happen before Location, even in UV space.
            x = nodes.new("ShaderNodeVectorMath")
            x.operation = "MULTIPLY"
            wire(n.inputs["Vector"], x.inputs[0], groups)
            wire(n.inputs["Scale"], x.inputs[1], groups)
            rotation = n.inputs["Rotation"]
            if rotation.is_linked or any(rotation.default_value):
                turn = nodes.new("ShaderNodeVectorRotate")
                turn.rotation_type = "EULER_XYZ"
                tree.links.new(x.outputs[0], turn.inputs["Vector"])
                wire(rotation, turn.inputs["Rotation"], groups)
                x = turn
            offset = nodes.new("ShaderNodeVectorMath")
            offset.operation = "ADD"
            tree.links.new(x.outputs[0], offset.inputs[0])
            wire(n.inputs["Location"], offset.inputs[1], groups)
            tree.links.new(offset.outputs[0], dst)
            return
        key = (groups, n)
        if n.type == "TEX_IMAGE":
            require(n.image and n.projection == "FLAT" and n.inputs[0].is_linked, "field texture projection")
            if key not in memo:
                x = nodes.new("GeometryNodeImageTexture")
                memo[key] = x
                x.inputs["Image"].default_value = n.image
                x.interpolation, x.extension = n.interpolation, n.extension
                wire(n.inputs[0], x.inputs["Vector"], groups)
            tree.links.new(memo[key].outputs[index], dst)
            return
        if n.type == "RGB":
            x = nodes.new("FunctionNodeInputColor")
            # Node.color is the editor swatch. FunctionNodeInputColor.value
            # is the RGBA constant actually evaluated by Geometry Nodes.
            x.value = o.default_value[:]
            tree.links.new(x.outputs[0], dst)
            return
        if key not in memo:
            require(n.bl_idname.startswith("ShaderNode"), "invalid field operator")
            x = nodes.new(
                {
                    "ShaderNodeSeparateColor": "FunctionNodeSeparateColor",
                    "ShaderNodeCombineColor": "FunctionNodeCombineColor",
                }.get(n.bl_idname, n.bl_idname)
            )
            memo[key] = x
            for k in (
                "data_type",
                "operation",
                "blend_type",
                "factor_mode",
                "clamp_factor",
                "clamp_result",
                "use_clamp",
                "mode",
                "rotation_type",
                "invert",
                "noise_dimensions",
                "noise_type",
                "vector_type",
                "normalize",
                "voronoi_dimensions",
                "feature",
                "distance",
                "wave_type",
                "bands_direction",
                "rings_direction",
                "wave_profile",
                "interpolation_type",
                "clamp",
                "clamp_type",
            ):
                if hasattr(n, k) and hasattr(x, k):
                    setattr(x, k, getattr(n, k))
            if n.type == "CURVE_RGB":
                mapping(n.mapping, x.mapping)
            elif n.type == "VALTORGB":
                ramp(n.color_ramp, x.color_ramp)
            elif n.type in ("VALUE", "RGB"):
                x.outputs[0].default_value = n.outputs[0].default_value
            for i, s in enumerate(n.inputs):
                if s.enabled:
                    wire(s, x.inputs[i], groups)
            if strength is not None and n.type == "TEX_NOISE":
                from field_axes import noise_axes, wire_noise_axes
                axes = noise_axes(n)
                require(axes is not None, "unsupported noise texture transform")
                wire_noise_axes(tree, x, axes)
        tree.links.new(memo[key].outputs[index], dst)

    if feeds is not None:
        for index, (src, path) in enumerate(feeds):
            if index:
                new = nodes.new("GeometryNodeStoreNamedAttribute")
                new.domain = "POINT"
                tree.links.new(store.outputs["Geometry"], new.inputs["Geometry"])
                tree.links.new(new.outputs["Geometry"], end.inputs[0])
                store = new
            store.data_type = "FLOAT" if src.type == "VALUE" else "FLOAT_VECTOR"
            store.inputs["Name"].default_value = f"nb_input_{index}"
            wire(src, store.inputs["Value"], path)
        return tree
    if strength is not None:
        wire(strength, store.inputs["Value"])
        return tree

    subtract = nodes.new("ShaderNodeMath")
    subtract.operation = "SUBTRACT"
    scale = nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    top = root(mat)
    wire(top.inputs["Height"], subtract.inputs[0])
    wire(top.inputs["Midlevel"], subtract.inputs[1])
    wire(top.inputs["Scale"], scale.inputs[1])
    tree.links.new(subtract.outputs[0], scale.inputs[0])
    tree.links.new(scale.outputs[0], store.inputs["Value"])
    return tree


def snapshot(obj, material, mesh, local, normals, corners, selected, matrix, data, feeds=None):
    """Detach loop-domain inputs before Blender frees the render dependency graph."""
    loops, remap = np.unique(selected, return_inverse=True)
    verts = corners[loops]
    arrays = {}
    for key in leaves(None if feeds is not None else root(material), feeds):
        cat, name, channel = key
        if cat == "pos":
            v = local[verts]
            if name == "Generated":
                v = (v - local.min(axis=0)) / np.maximum(1.0e-12, np.ptp(local, axis=0))
        elif cat == "uv":
            uv = mesh.uv_layers.get(name) if name else mesh.uv_layers.active
            v = np.zeros((len(loops), 3), np.float32)
            if uv:
                v[:, :2] = data(uv.data, "uv", 2)[loops]
        else:
            attr = mesh.attributes.get(name)
            if cat != "GEOMETRY":
                val = np.atleast_1d(obj.get(name, 0.0))
                v = np.broadcast_to(val, (len(loops), len(val)))
            elif not attr:
                v = np.zeros((len(loops), 1), np.float32)
            else:
                require(attr.domain in ("POINT", "CORNER"), "displacement attribute domain")
                fmt = {
                    "FLOAT": ("value", 1),
                    "FLOAT_VECTOR": ("vector", 3),
                    "FLOAT_COLOR": ("color", 4),
                    "BYTE_COLOR": ("color", 4),
                }
                require(attr.data_type in fmt, "displacement attribute type")
                v = data(attr.data, *fmt[attr.data_type])[verts if attr.domain == "POINT" else loops]
            if channel in ("Fac", "Factor"):
                v = v[:, :3].mean(axis=1, keepdims=True)
            elif channel == "Color":
                v = np.column_stack([np.broadcast_to(v[:, :3], (len(loops), 3)), np.ones(len(loops))])
            elif channel == "Alpha":
                v = v[:, 3:4] if v.shape[1] == 4 else np.ones((len(loops), 1))
            elif channel == "Vector":
                v = np.broadcast_to(v[:, :3], (len(loops), 3))
            else:
                raise Unsupported("attribute socket " + channel)
        arrays[key] = np.ascontiguousarray(v, np.float32)
    return arrays, normals[loops], matrix[:3, :3].copy(), remap.reshape(selected.shape), corners[selected]


def evaluate(scene, mat, sample, cache, feeds=None):
    arrays, normals, matrix, remap, indices = sample
    count = len(normals)
    mesh = bpy.data.meshes.new("Field samples")
    mesh.vertices.add(count)
    fields = []
    for i, (k, x) in enumerate(arrays.items()):
        kind, prop = {1: ("FLOAT", "value"), 3: ("FLOAT_VECTOR", "vector"), 4: ("FLOAT_COLOR", "color")}[
            x.shape[1]
        ]
        name = f"nb_attr_{i}"
        attr = mesh.attributes.new(name, kind, "POINT")
        attr.data.foreach_set(prop, x.ravel())
        fields.append((k, name, kind))
    mesh.update()
    obj = bpy.data.objects.new("Sample displacement", mesh)
    scene.collection.objects.link(obj)
    try:
        if mat not in cache:
            cache[mat] = geometry_field(mat, fields, feeds=feeds)
        mod = obj.modifiers.new("Evaluate", "NODES")
        mod.node_group = cache[mat]
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        attrs = obj.evaluated_get(dg).data.attributes
        if feeds is not None:
            values = np.ones((len(feeds), count, 4), np.float32)
            for i, (socket, path) in enumerate(feeds):
                a = attrs.get(f"nb_input_{i}")
                require(a and len(a.data) == count, "missing shader input field")
                scalar = socket.type == "VALUE"
                data = np.empty((count, 1 if scalar else 3), np.float32)
                a.data.foreach_get("value" if scalar else "vector", data.ravel())
                values[i, :, :3] = data
            require(np.isfinite(values).all(), "non-finite shader field")
            return values[:, remap]
        result = attrs.get("nb_displacement")
        require(result and len(result.data) == count, "missing displacement field")
        height = np.empty(count, np.float32)
        result.data.foreach_get("value", height)
        delta = (height[:, None] * normals) @ matrix.T
        return delta[remap], indices
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def patch(out, compressed, queued, source=None, target=None, *, inplace=None):
    """Rewrite just the deferred vertex blocks, preserving original ordering."""
    if not queued:
        return
    original = bpy.context.window.scene
    scene = bpy.data.scenes.new("Displacement only")
    cache = {}
    path = out / "geometry.bin"
    tmp = path.with_suffix(".displaced")
    try:
        bpy.context.window.scene = scene
        if inplace is not None:
            end = 0
            for offset, mat, snapshot, record in queued:
                require(offset >= end, "overlapping displacement spans")
                delta, indices = evaluate(scene, mat, snapshot, cache)
                tris = inplace.edit(offset, len(indices))
                record.update(move(tris, indices, delta, mat.displacement_method == "BOTH"))
                end = offset + 96 * len(indices)
            return
        with (
            gzip.open(path if source is None else source, "rb") if compressed else path.open("rb") as src,
            gzip.open(tmp if target is None else target, "wb", compresslevel=1) if compressed else tmp.open("wb") as dst,
        ):
            for offset, mat, snapshot, record in queued:
                while src.tell() < offset:
                    data = src.read(min(offset - src.tell(), 1 << 20))
                    if not data:
                        raise ValueError("truncated geometry before displacement")
                    dst.write(data)
                require(src.tell() == offset, "displacement offset")
                delta, indices = evaluate(scene, mat, snapshot, cache)
                tris = np.frombuffer(src.read(len(indices) * 96), "<f4").reshape(-1, 3, 8).copy()
                record.update(move(tris, indices, delta, mat.displacement_method == "BOTH"))
                dst.write(memoryview(tris).cast("B"))
            shutil.copyfileobj(src, dst, 1 << 20)
        if target is None:
            tmp.replace(path)
    finally:
        bpy.context.window.scene = original
        bpy.data.scenes.remove(scene)
        for tree in cache.values():
            bpy.data.node_groups.remove(tree)
