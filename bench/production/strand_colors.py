"""Lower a root-UV noise and strand-intercept color graph for Chiang hair."""

import math

from height_fields import linked


def _mix(socket, operation):
    node = linked(socket, "MIX", "Result")
    if not node or node.data_type != "RGBA" or node.blend_type != operation:
        return None
    inputs = [s for s in node.inputs if s.enabled]
    return inputs if len(inputs) == 3 else None


def _fraction(socket):
    return not socket.is_linked and 0 <= socket.default_value <= 1


def _ramp(node):
    return [list(node.color_ramp.evaluate(i / 256))[:3] for i in range(257)]


def strand_colors(socket):
    """Recognize the graph by links, including shared roots and the same intercept."""
    final = _mix(socket, "SOFT_LIGHT")
    if not final or not _fraction(final[0]):
        return None
    gradient = _mix(final[1], "MIX")
    tint = _mix(final[2], "SOFT_LIGHT")
    if not gradient or not tint or not _fraction(tint[0]) or tint[0].default_value != 1:
        return None
    ctrl = linked(gradient[0], "HAIR_INFO", "Intercept")
    if not ctrl or any(s.is_linked for s in gradient[1:]):
        return None
    ends = [list(s.default_value)[:3] for s in gradient[1:]]
    if any(not 0 <= v <= 1 for rgb in ends for v in rgb):
        return None
    blend = _mix(tint[1], "MIX")
    if not blend or not _fraction(blend[0]):
        return None
    ramps = [linked(s, "VALTORGB", "Color") for s in (blend[1], blend[2], tint[2])]
    if any(
        not n
        or n.color_ramp.color_mode != "RGB"
        or n.color_ramp.interpolation == "CONSTANT"
        for n in ramps
    ):
        return None
    if linked(ramps[0].inputs[0], "HAIR_INFO", "Intercept") != ctrl:
        return None
    noise = linked(ramps[1].inputs[0], "TEX_NOISE", "Factor")
    sep = linked(ramps[2].inputs[0], "SEPXYZ", "Y")
    if not noise or not sep or noise.noise_dimensions != "3D" or not noise.normalize:
        return None
    attr = linked(sep.inputs[0], "ATTRIBUTE", "Vector")
    if (
        not attr
        or attr.attribute_type != "GEOMETRY"
        or attr.attribute_name != "surface_uv_coordinate"
        or linked(noise.inputs["Vector"], "ATTRIBUTE", "Vector") != attr
        or noise.noise_type != "FBM"
        or noise.inputs["Distortion"].is_linked
        or noise.inputs["Distortion"].default_value != 0
        or getattr(noise, "texture_mapping", None)
        and not _identity(noise.texture_mapping)
    ):
        return None
    params = [noise.inputs[k] for k in ("Scale", "Detail", "Roughness", "Lacunarity")]
    if any(p.is_linked or not math.isfinite(p.default_value) for p in params):
        return None
    tables = [_ramp(n) for n in ramps]
    if any(not 0 <= c <= 1 for table in tables for sample in table for c in sample):
        return None
    return {
        "noise": [p.default_value for p in params],
        "gradient": ends,
        "factors": [blend[0].default_value, final[0].default_value],
        "ramps": tables,
    }


def _identity(mapping):
    return (
        tuple(mapping.translation) == tuple(mapping.rotation) == (0, 0, 0)
        and tuple(mapping.scale) == (1, 1, 1)
        and not mapping.use_min
        and not mapping.use_max
    )
