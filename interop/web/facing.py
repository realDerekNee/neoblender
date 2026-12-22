"""Materials that are clear seen head on and a mirror at a slant: window glass, bubbles, a watch's crystal.

Blender files make them by mixing Transparent with a glossy shader by Layer Weight or Fresnel. A bake looks at every
texel head on, so its opacity says "clear" and the web showed nothing there at all: no glass in the shop windows of Rain
After Midnight, no bubbles in Under the Ice. scene.json's `facing` gives a viewer the opacity by the angle:

    opacity = from + (to - from) * (1 - cos^power)^bend

Layer Weight's Facing is exactly that with a power and no bend, a Fresnel nearly so with a bend and no power.

Many crystals multiply that by 1 - Backfacing, so that a pane reflects once and not from its inside as well: `front`
says so, and blend_to_web.py exports such a material one-sided.

Tests: blender -b --factory-startup --python-exit-code 1 -P interop/web/test_facing_glass.py
"""
import math

import numpy as np

COS = np.concatenate([np.linspace(0.02, 0.2, 10), np.linspace(0.25, 1.0, 16)])
ANGLE = {"LAYER_WEIGHT", "FRESNEL"}
MATH = {
    "ADD": lambda a, b, c: a + b, "SUBTRACT": lambda a, b, c: a - b, "MULTIPLY": lambda a, b, c: a * b,
    "DIVIDE": lambda a, b, c: np.where(b == 0, 0.0, a / np.where(b == 0, 1.0, b)),
    "MULTIPLY_ADD": lambda a, b, c: a * b + c,
    "POWER": lambda a, b, c: np.power(np.maximum(a, 0), b), "MINIMUM": lambda a, b, c: np.minimum(a, b),
    "MAXIMUM": lambda a, b, c: np.maximum(a, b), "ABSOLUTE": lambda a, b, c: np.abs(a),
    "SQRT": lambda a, b, c: np.sqrt(np.maximum(a, 0)),
}


class Unknown(Exception):
    """Something other than the angle decides."""


def fresnel(cos, ior):
    g = np.sqrt(np.maximum(ior * ior - 1 + cos * cos, 0))
    a, b = (g - cos) / (g + cos), (cos * (g + cos) - 1) / (cos * (g - cos) + 1)
    return np.where(ior * ior - 1 + cos * cos > 0, 0.5 * a * a * (1 + b * b), 1.0)


def value(sock, back=0.0):
    """What a socket holds at each angle of COS, seen by the camera from outside (`back` 1: from inside)."""
    if not sock.links:
        v = sock.default_value
        return np.full(len(COS), float(v) if isinstance(v, (int, float)) else sum(v[:3]) / 3)
    out = sock.links[0].from_socket
    n = out.node
    if n.type == "REROUTE":
        return value(n.inputs[0], back)
    if n.type == "VALUE":
        return np.full(len(COS), float(n.outputs[0].default_value))
    if n.type == "NEW_GEOMETRY" and out.name == "Backfacing":
        return np.full(len(COS), back)
    if n.type == "LIGHT_PATH" and out.name.startswith("Is "):
        return np.full(len(COS), float(out.name == "Is Camera Ray"))
    if n.type == "LAYER_WEIGHT" and not n.inputs["Normal"].links:
        blend = value(n.inputs["Blend"], back)
        if out.name == "Fresnel":
            return fresnel(COS, 1 / np.maximum(1 - blend, 1e-5))
        blend = np.clip(blend, 0, 1 - 1e-5)
        return 1 - COS ** np.where(blend < 0.5, 2 * blend, 0.5 / (1 - blend))
    if n.type == "FRESNEL" and not n.inputs["Normal"].links:
        return fresnel(COS, np.maximum(value(n.inputs["IOR"], back), 1e-5))
    if n.type == "CLAMP":
        return np.clip(*(value(n.inputs[k], back) for k in ("Value", "Min", "Max")))
    if n.type == "VALTORGB":
        return np.array([sum(n.color_ramp.evaluate(float(x))[:3]) / 3 for x in value(n.inputs[0], back)])
    if n.type == "MATH" and n.operation in MATH:
        a, b, c = (value(i, back) if i.enabled or i.links else np.zeros(len(COS)) for i in n.inputs[:3])
        y = MATH[n.operation](a, b, c)
        return np.clip(y, 0, 1) if n.use_clamp else y
    raise Unknown(n.type)


def by_angle(sock, seen=None):
    seen = set() if seen is None else seen
    for l in sock.links:
        if l.from_node.type in ANGLE:
            return True
        if l.from_node.name not in seen:
            seen.add(l.from_node.name)
            if any(by_angle(i, seen) for i in l.from_node.inputs):
                return True
    return False


def fit(y):
    """The curve's numbers for opacities `y` at COS, or None where they hardly change or no such curve comes near."""
    lo, hi = float(y[-1]), float(np.clip(y[0] + (y[0] - y[1]), 0, 1))
    if hi - lo < 0.02:
        return None
    best = None
    for key, shape in (("power", lambda k: 1 - COS ** k), ("bend", lambda k: (1 - COS) ** k)):
        for k in np.geomspace(0.05, 12, 220):
            s = shape(k)
            amp = float(np.clip(s @ (y - lo) / (s @ s), 0, 1 - lo))
            e = float(np.sqrt(np.mean((lo + amp * s - y) ** 2)))
            if best is None or e < best[0] - 1e-5:
                best = (e, {"from": round(max(lo, 0), 4), "to": round(lo + amp, 4), key: round(float(k), 3)})
    return best[1] if best[0] < 0.05 * (hi - lo) + 0.005 else None


def emission(sock):
    """The light a shader gives off by itself, where it is one colour."""
    if not sock.links:
        return np.zeros(3)
    n = sock.links[0].from_node
    if n.type == "REROUTE":
        return emission(n.inputs[0])
    if n.type == "ADD_SHADER":
        return emission(n.inputs[0]) + emission(n.inputs[1])
    if n.type == "EMISSION" and not n.inputs["Color"].links and not n.inputs["Strength"].links:
        return np.array(n.inputs["Color"].default_value[:3]) * n.inputs["Strength"].default_value
    return np.zeros(3)


def shader(sock):
    n = sock.links[0].from_node if sock.links else None
    return shader(n.inputs[0]) if n and n.type == "REROUTE" else n


def curve(mat):
    """The entry of `facing` for a material, or None."""
    out = mat.node_tree and mat.node_tree.get_output_node("CYCLES")
    todo = [shader(out.inputs["Surface"])] if out else []
    while todo:
        n = todo.pop(0)
        if n is None or n.type not in ("MIX_SHADER", "BSDF_PRINCIPLED"):
            continue
        if n.type == "BSDF_PRINCIPLED":
            if not by_angle(n.inputs["Alpha"]):
                continue
            opaque, glow, flip = n.inputs["Alpha"], None, False
        else:
            a, b = shader(n.inputs[1]), shader(n.inputs[2])
            clear = [s is not None and s.type == "BSDF_TRANSPARENT" for s in (a, b)]
            if not by_angle(n.inputs[0]) or clear[0] == clear[1]:
                todo += [a, b]
                continue
            opaque, glow, flip = n.inputs[0], n.inputs[1 + clear.index(False)], clear[1]
        try:
            y, inside = (np.clip(value(opaque, back), 0, 1) for back in (0.0, 1.0))
        except Unknown:
            continue
        if flip:
            y, inside = 1 - y, 1 - inside
        found = fit(y)
        if found and inside.max() < 0.001:
            found["front"] = True
        if found and glow is not None and emission(glow).max() > 0:
            found["emission"] = [round(float(x), 4) for x in emission(glow)]
        return found
    return None
