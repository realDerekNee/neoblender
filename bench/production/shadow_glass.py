"""A scalar shadow-only Transparent BSDF driven by Normal dot Incoming."""

import math


class _Unsupported(Exception):
    pass


def _input(node, key):
    try:
        return node.inputs[key]
    except (KeyError, IndexError):
        raise _Unsupported from None


def _from(node, key, kind, output=None):
    socket = _input(node, key)
    if len(socket.links) != 1:
        raise _Unsupported
    link = socket.links[0]
    if link.from_node.mute or link.from_node.type != kind or getattr(link, "is_muted", False):
        raise _Unsupported
    if output and link.from_socket.name != output:
        raise _Unsupported
    return link.from_node


def _output(group):
    if group.mute or not group.node_tree:
        raise _Unsupported
    for node in group.node_tree.nodes:
        if node.type == "GROUP_OUTPUT" and node.is_active_output:
            return node
    raise _Unsupported


def _plain(node, key):
    sock = _input(node, key)
    if sock.is_linked:
        raise _Unsupported
    return sock.default_value


def _multiply(node, key):
    link = _input(node, key).links
    if len(link) != 1:
        raise _Unsupported
    if link[0].from_node.type == "MIX":
        # Blender converts legacy MixRGB to a typed Mix on load. Only the
        # RGBA sockets 6 and 7 are in use, despite duplicate A and B names.
        mix = _from(node, key, "MIX", "Result")
        if mix.data_type != "RGBA" or mix.clamp_result:
            raise _Unsupported
        a, b = 6, 7
    else:
        mix = _from(node, key, "MIX_RGB", "Color")
        if mix.use_clamp:
            raise _Unsupported
        a, b = 1, 2
    if mix.blend_type != "MULTIPLY":
        raise _Unsupported
    fac = _plain(mix, 0)
    if not 0 <= fac <= 1:
        raise _Unsupported
    return mix, a, b, fac


def _shadow_curve(group):
    mix = _from(_output(group), 0, "MIX_SHADER")
    _from(mix, 0, "LIGHT_PATH", "Is Shadow Ray")
    _from(mix, 1, "BSDF_GLASS")
    transparent = _from(mix, 2, "BSDF_TRANSPARENT")
    nested = _from(transparent, "Color", "GROUP", "Color")
    _from(nested, "Color", "GROUP_INPUT", "Color")
    _from(nested, "Intensity", "GROUP_INPUT", "Caustics")

    tint, a, b, tint_fac = _multiply(_output(nested), "Color")
    _from(tint, b, "GROUP_INPUT", "Color")
    gain, a, b, gain_fac = _multiply(tint, a)
    _from(gain, b, "GROUP_INPUT", "Intensity")
    ramp = _from(gain, a, "VALTORGB", "Color")
    dot = _from(ramp, 0, "VECT_MATH", "Value")
    if dot.operation != "DOT_PRODUCT":
        raise _Unsupported
    _from(dot, 0, "NEW_GEOMETRY", "Normal")
    _from(dot, 1, "NEW_GEOMETRY", "Incoming")

    # Cycles mixes A with A*B. Shadow transmission may legitimately exceed one.
    color = _plain(group, "Color")[:3]
    if min(color) != max(color):
        raise _Unsupported
    scale = 1 + tint_fac * (color[0] - 1)
    scale *= 1 + gain_fac * (_plain(group, "Caustics") - 1)
    table = []
    for i in range(257):
        rgb = ramp.color_ramp.evaluate(i / 256)[:3]
        v = rgb[0] * scale
        if min(rgb) != max(rgb) or not math.isfinite(v) or v < 0:
            raise _Unsupported
        table.append(v)
    return table


def shadow_curve(group):
    """Recognize the active graph structurally, with no names of scenes or materials."""
    try:
        return _shadow_curve(group)
    except _Unsupported:
        return None
