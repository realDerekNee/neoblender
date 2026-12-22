"""Materials that glow in one colour all over: the colour goes into the glTF as a factor, not onto the shared
emission page. There a small part is an island of a few texels in black, and lossy WebP keeps one colour for every
four texels: Cozy Kitchen's string of orange bulbs came out white."""

EMISSION, PRINCIPLED = "ShaderNodeEmission", "ShaderNodeBsdfPrincipled"


def _constant(node, colour, strength):
    c, s = node.inputs[colour], node.inputs[strength]
    if c.links or s.links:
        return None
    glow = tuple(float(v) * float(s.default_value) for v in c.default_value[:3])
    return glow if max(glow) > 0 else None


def constant_glow(shader):
    """(r, g, b) of the light a surface shader gives everywhere, linear; None when it doesn't glow, or not evenly."""
    if shader is None:
        return None
    if shader.bl_idname == EMISSION:
        return _constant(shader, "Color", "Strength")
    if shader.bl_idname == PRINCIPLED:
        return _constant(shader, "Emission Color", "Emission Strength")
    return None


def factor(glow):
    """(colour, strength) with the colour's brightest channel at 1, as glTF's emissiveFactor wants it."""
    k = max(glow)
    return tuple(v / k for v in glow), k
