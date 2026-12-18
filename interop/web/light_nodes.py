"""What a light's node tree does to it, for the path tracer: Cycles multiplies the light by its shader.

Blender lights can carry a node tree. Cycles' light is then the light's power and colour times what that tree
emits: an Emission node's strength and colour (a Blackbody temperature, an RGB), a Light Falloff node, or a Mix
Shader that fades the light out with the distance it travels (Light Path > Ray Length through Math and Map Range,
the "controlled falloff" rigs of Monster Under the Bed). The lightmaps are baked by Cycles and see all of it; the
browser's path tracer only gets what scene.json says, so the converter folds the tree in here:

- `tint` and `strength` multiply the light's colour and power (Emission colour and strength, Blackbody, Light
  Falloff's Quadratic output, a constant Mix factor);
- `falloff` describes a Ray Length fade: the light's weight goes from `from` (at `start` metres) to `to` (at `end`
  metres and beyond) along `curve` (Map Range's linear, smoothstep or smootherstep);
- `notes` names what the tree does that isn't carried over (the light then keeps the parts that are).

A tree the module doesn't recognise leaves the light as its plain power and colour, as before.
"""

# Blender's Blackbody node (Cycles, scene linear Rec.709, luminance 1) from 800 K to 12000 K in 100 K steps,
# measured from a Cycles render of an emission plane (Blender 5.3).
BLACKBODY_MIN, BLACKBODY_STEP = 800, 100
BLACKBODY = (
    (5.4139, 0.0000, 0.0000), (4.9840, 0.0000, 0.0000), (4.6014, 0.0390, 0.0000), (4.2638, 0.1394, 0.0000),
    (3.9655, 0.2279, 0.0000), (3.7027, 0.3055, 0.0000), (3.4704, 0.3738, 0.0000), (3.2643, 0.4340, 0.0000),
    (3.0810, 0.4873, 0.0000), (2.9177, 0.5343, 0.0000), (2.7711, 0.5761, 0.0000), (2.6386, 0.6136, 0.0000),
    (2.5201, 0.6469, 0.0204), (2.4118, 0.6768, 0.0424), (2.3136, 0.7036, 0.0654), (2.2243, 0.7278, 0.0893),
    (2.1426, 0.7496, 0.1140), (2.0676, 0.7693, 0.1394), (1.9987, 0.7872, 0.1654), (1.9351, 0.8035, 0.1917),
    (1.8762, 0.8184, 0.2184), (1.8216, 0.8319, 0.2453), (1.7708, 0.8443, 0.2722), (1.7235, 0.8556, 0.2991),
    (1.6794, 0.8660, 0.3259), (1.6381, 0.8754, 0.3524), (1.5996, 0.8848, 0.3789), (1.5638, 0.8925, 0.4056),
    (1.5303, 0.8996, 0.4319), (1.4986, 0.9063, 0.4579), (1.4688, 0.9125, 0.4835), (1.4407, 0.9183, 0.5088),
    (1.4141, 0.9236, 0.5337), (1.3890, 0.9286, 0.5582), (1.3652, 0.9333, 0.5824), (1.3426, 0.9376, 0.6061),
    (1.3212, 0.9417, 0.6296), (1.3009, 0.9455, 0.6526), (1.2815, 0.9490, 0.6753), (1.2631, 0.9523, 0.6976),
    (1.2456, 0.9553, 0.7195), (1.2290, 0.9581, 0.7410), (1.2131, 0.9608, 0.7622), (1.1980, 0.9632, 0.7830),
    (1.1835, 0.9655, 0.8034), (1.1697, 0.9676, 0.8235), (1.1565, 0.9695, 0.8431), (1.1439, 0.9713, 0.8624),
    (1.1319, 0.9730, 0.8813), (1.1204, 0.9745, 0.8998), (1.1094, 0.9759, 0.9180), (1.0988, 0.9772, 0.9357),
    (1.0887, 0.9783, 0.9530), (1.0790, 0.9794, 0.9700), (1.0697, 0.9803, 0.9866), (1.0609, 0.9812, 1.0028),
    (1.0507, 0.9833, 1.0197), (1.0426, 0.9840, 1.0353), (1.0347, 0.9848, 1.0506), (1.0270, 0.9854, 1.0656),
    (1.0196, 0.9861, 1.0803), (1.0125, 0.9867, 1.0948), (1.0056, 0.9873, 1.1090), (0.9989, 0.9878, 1.1229),
    (0.9925, 0.9883, 1.1366), (0.9862, 0.9888, 1.1500), (0.9801, 0.9893, 1.1632), (0.9742, 0.9897, 1.1761),
    (0.9685, 0.9901, 1.1888), (0.9630, 0.9905, 1.2012), (0.9576, 0.9909, 1.2134), (0.9524, 0.9913, 1.2254),
    (0.9474, 0.9916, 1.2371), (0.9424, 0.9919, 1.2487), (0.9377, 0.9922, 1.2600), (0.9330, 0.9925, 1.2711),
    (0.9285, 0.9927, 1.2819), (0.9242, 0.9930, 1.2926), (0.9199, 0.9932, 1.3031), (0.9158, 0.9934, 1.3133),
    (0.9118, 0.9936, 1.3234), (0.9079, 0.9938, 1.3333), (0.9041, 0.9940, 1.3430), (0.9004, 0.9941, 1.3525),
    (0.8968, 0.9942, 1.3618), (0.8933, 0.9944, 1.3710), (0.8899, 0.9945, 1.3800), (0.8866, 0.9946, 1.3888),
    (0.8834, 0.9947, 1.3974), (0.8803, 0.9948, 1.4059), (0.8772, 0.9948, 1.4143), (0.8743, 0.9949, 1.4225),
    (0.8714, 0.9949, 1.4305), (0.8686, 0.9950, 1.4384), (0.8658, 0.9950, 1.4462), (0.8632, 0.9950, 1.4538),
    (0.8606, 0.9950, 1.4613), (0.8580, 0.9950, 1.4687), (0.8556, 0.9950, 1.4759), (0.8532, 0.9950, 1.4831),
    (0.8508, 0.9950, 1.4901), (0.8485, 0.9949, 1.4970), (0.8463, 0.9949, 1.5038), (0.8441, 0.9948, 1.5105),
    (0.8420, 0.9948, 1.5171), (0.8400, 0.9947, 1.5236), (0.8380, 0.9946, 1.5300), (0.8360, 0.9946, 1.5363),
    (0.8341, 0.9945, 1.5426), (0.8323, 0.9944, 1.5488), (0.8305, 0.9943, 1.5549), (0.8287, 0.9942, 1.5609),
    (0.8263, 0.9945, 1.5663),
)

CURVES = {"LINEAR": "linear", "SMOOTHSTEP": "smoothstep", "SMOOTHERSTEP": "smootherstep"}


def blackbody(kelvin):
    """Blender's Blackbody colour at `kelvin`, linear between the table's steps."""
    x = (min(max(kelvin, BLACKBODY_MIN), BLACKBODY_MIN + BLACKBODY_STEP * (len(BLACKBODY) - 1)) - BLACKBODY_MIN) / BLACKBODY_STEP
    i = min(int(x), len(BLACKBODY) - 2)
    f = x - i
    return [a + (b - a) * f for a, b in zip(BLACKBODY[i], BLACKBODY[i + 1])]


def curve(name, t):
    """Map Range's interpolation at t in [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    if name == "smoothstep":
        return t * t * (3 - 2 * t)
    if name == "smootherstep":
        return t * t * t * (t * (6 * t - 15) + 10)
    return t


def falloff_weight(f, d):
    """A light's weight `d` metres along a ray, for a `falloff` record (1 without one)."""
    if not f:
        return 1.0
    span = f["end"] - f["start"]
    t = (d - f["start"]) / span if span > 0 else float(d >= f["end"])
    return f["from"] + (f["to"] - f["from"]) * curve(f["curve"], t)


def _input(node, name):
    """The enabled input called `name` (Map Range has one per data type under the same name)."""
    for i in node.inputs:
        if i.name == name and i.enabled:
            return i
    return None


def _source(sock):
    """The node and output feeding `sock`, or (None, None)."""
    if sock is None or not sock.is_linked:
        return None, None
    link = sock.links[0]
    return link.from_node, link.from_socket


def _value(sock):
    """An unlinked float input's value, else None."""
    if sock is None or sock.is_linked:
        return None
    v = sock.default_value
    return None if hasattr(v, "__len__") else float(v)


def _colour(sock, notes):
    """An Emission colour: its own, an RGB node's, or a Blackbody's at a fixed temperature."""
    if not sock.is_linked:
        return list(sock.default_value)[:3]
    node, _ = _source(sock)
    if node.bl_idname == "ShaderNodeBlackbody":
        k = _value(_input(node, "Temperature"))
        if k is not None:
            return blackbody(k)
    if node.bl_idname == "ShaderNodeRGB":
        return list(node.outputs[0].default_value)[:3]
    notes.append(f"colour from {node.bl_idname} left out")
    return [1.0, 1.0, 1.0]


def _strength(sock, notes):
    """An Emission strength: its own, or a Light Falloff's (Quadratic is the light's own fall-off)."""
    if not sock.is_linked:
        return float(sock.default_value)
    node, out = _source(sock)
    if node.bl_idname == "ShaderNodeLightFalloff":
        k = _value(_input(node, "Strength"))
        if k is not None:
            if out.name != "Quadratic":
                notes.append(f"Light Falloff {out.name} taken as Quadratic")
            return k
    notes.append(f"strength from {node.bl_idname} left out")
    return 1.0


def _ray_length(sock):
    """Metres of ray length per unit of `sock` when it is Ray Length, or Ray Length divided or multiplied by a
    constant; else None."""
    node, out = _source(sock)
    if node is None:
        return None
    if node.bl_idname == "ShaderNodeLightPath" and out.name == "Ray Length":
        return 1.0
    if node.bl_idname == "ShaderNodeMath" and node.operation in {"DIVIDE", "MULTIPLY"} and not node.use_clamp:
        a, b = node.inputs[0], node.inputs[1]
        if _ray_length(a) == 1.0 and _value(b):
            return _value(b) if node.operation == "DIVIDE" else 1.0 / _value(b)
        if node.operation == "MULTIPLY" and _ray_length(b) == 1.0 and _value(a):
            return 1.0 / _value(a)
    return None


def _fade(sock):
    """A Mix factor that is Map Range of the ray length: (start, end, curve, at start, at end), else None."""
    node, _ = _source(sock)
    if node is None or node.bl_idname != "ShaderNodeMapRange" or node.data_type != "FLOAT":
        return None
    curve_name = CURVES.get(node.interpolation_type)
    if curve_name is None or (curve_name == "linear" and not node.clamp):
        return None
    metres = _ray_length(_input(node, "Value"))
    vals = [_value(_input(node, n)) for n in ("From Min", "From Max", "To Min", "To Max")]
    if metres is None or None in vals:
        return None
    lo, hi, a, b = vals
    if hi < lo:
        lo, hi, a, b = hi, lo, b, a
    return lo * metres, hi * metres, curve_name, a, b


def light_shader(light):
    """What `light`'s node tree does to it: {"tint", "strength", "falloff", "notes"}."""
    res = {"tint": [1.0, 1.0, 1.0], "strength": 1.0, "falloff": None, "notes": []}
    nt = light.node_tree if light.use_nodes else None
    if nt is None:
        return res
    outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputLight"]
    outs = [n for n in outs if n.is_active_output] or outs
    if not outs or not outs[0].inputs["Surface"].is_linked:
        return res
    node, _ = _source(outs[0].inputs["Surface"])
    weight = None
    if node.bl_idname == "ShaderNodeMixShader":
        fac, a, b = node.inputs[0], node.inputs[1], node.inputs[2]
        if a.is_linked == b.is_linked:
            res["notes"].append("a Mix Shader of two shaders left out")
            return res
        emission_first = a.is_linked
        node, _ = _source(a if emission_first else b)
        k = _value(fac)
        fade = None if k is not None else _fade(fac)
        if k is not None:
            weight = 1.0 - k if emission_first else k
        elif fade:
            lo, hi, curve_name, at_lo, at_hi = fade
            if emission_first:
                at_lo, at_hi = 1.0 - at_lo, 1.0 - at_hi
            res["falloff"] = {"start": lo, "end": hi, "curve": curve_name, "from": at_lo, "to": at_hi}
        else:
            res["notes"].append("a Mix factor that isn't constant or a Ray Length fade left out")
    if node.bl_idname != "ShaderNodeEmission":
        res["notes"].append(f"{node.bl_idname} left out")
        return res
    res["tint"] = _colour(node.inputs["Color"], res["notes"])
    res["strength"] = _strength(node.inputs["Strength"], res["notes"]) * (1.0 if weight is None else weight)
    return res
