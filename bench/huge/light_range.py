"""Recognize finite light ranges without baking a distance-dependent shader."""

import math


def lamp_flags(mask, cycles):
    """Pack the Cycles light controls with the six visibility bits, exactly in a float."""
    cap = cycles.max_bounces
    if not (0 <= mask < 64 and 0 <= cap <= 1024):
        raise ValueError("unsupported lamp visibility or bounce limit")
    # A zero upper field keeps existing captures equivalent to the unlimited default.
    limit = 0 if cap == 1024 else cap + 1
    return mask | (int(not cycles.use_multiple_importance_sampling) << 6) | (limit << 7)


def _link(socket, node_type, output=None):
    if not socket.is_linked:
        raise ValueError("unlinked distance graph")
    source = socket.links[0].from_socket
    if source.node.type != node_type or source.node.mute or (output and source.name != output):
        raise ValueError("unsupported distance graph")
    return source.node


def _value(socket):
    if socket.is_linked or not math.isfinite(socket.default_value):
        raise ValueError("non-constant distance control")
    return float(socket.default_value)


def emission_profile(root):
    """Return the emission shader and a Smoother Step weight as a function of ray length."""
    if root is None or root.type == "EMISSION":
        return root, [0., 0., 1., 1.]
    if root.type != "MIX_SHADER" or root.mute:
        raise ValueError("unsupported light surface")
    first, second = root.inputs[1], root.inputs[2]
    if first.is_linked == second.is_linked:
        raise ValueError("expected a single emission branch")
    emission = _link(first if first.is_linked else second, "EMISSION")
    mapping = _link(root.inputs[0], "MAP_RANGE")
    if mapping.data_type != "FLOAT" or mapping.interpolation_type != "SMOOTHERSTEP":
        raise ValueError("unsupported light interpolation")
    ratio = _link(mapping.inputs[0], "MATH")
    if ratio.operation != "DIVIDE":
        raise ValueError("expected normalized ray distance")
    _link(ratio.inputs[0], "LIGHT_PATH", "Ray Length")
    reach = _value(ratio.inputs[1])
    lo, hi, a, b = [_value(mapping.inputs[i]) for i in range(1, 5)]
    if reach <= 0 or lo >= hi or (ratio.use_clamp and (lo < 0 or hi > 1)):
        raise ValueError("unsupported distance limits")
    if first.is_linked:
        a, b = 1. - a, 1. - b
    return emission, [lo * reach, 1. / ((hi - lo) * reach), a, b]

def light_strength(socket, profile, distant):
    """Convert Light Falloff to a power of ray length and optional smoothing."""
    if not socket.is_linked:
        return _value(socket), profile
    node = _link(socket, "LIGHT_FALLOFF")
    strength = _value(node.inputs["Strength"])
    smooth = max(0.0, _value(node.inputs["Smooth"]))
    power = ("Quadratic", "Linear", "Constant").index(socket.links[0].from_socket.name)
    if distant or (not power and not smooth):
        return strength, profile
    if profile[1]:
        raise ValueError("combined light falloff and range")
    # Positive slope is a Smoother Step. Negative tags -1..-3 encode
    # the three Light Falloff outputs in the same four-word record.
    return strength, [smooth, -1.0 - power, 0.0, 0.0]
