"""Evaluate Blender 5.2 compositor graphs in scene-linear, premultiplied float.
No Blender runtime or saved composite is used to evaluate the graph.
"""

from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree


class Unsupported(ValueError):
    pass


def histogram(tree):
    counts = Counter()
    for node in tree.values():
        counts[node["op"]] += 1
        counts.update(histogram(node.get("group", {})))
    return counts


def rgba(a):
    if a.shape[-1] == 4:
        return a
    return np.concatenate([np.broadcast_to(a, (*a.shape[:-1], 3)), np.ones_like(a[..., :1])], axis=-1)


def mix(a, b, f):
    return a + (b - a) * f


def rgb_alpha(rgb, alpha):
    shape = np.broadcast_shapes(rgb.shape[:-1], alpha.shape[:-1])
    return np.concatenate(
        [np.broadcast_to(rgb, (*shape, 3)), np.broadcast_to(alpha, (*shape, 1))],
        axis=-1,
    )


def hsv_adjust(c, hue, sat, val, curves=None):
    r, g, b = np.moveaxis(c[..., :3], -1, 0)
    v = np.maximum(np.maximum(r, g), b)
    span = v - np.minimum(np.minimum(r, g), b)
    s = span / np.where(v != 0, v, 1)
    d = np.where(span != 0, span, 1)
    h = np.where(v == r, (g - b) / d, np.where(v == g, 2 + (b - r) / d, 4 + (r - g) / d)) / 6 % 1
    if curves is not None:
        h = (h + sample_curve(curves[0], h) - 0.5) % 1
        s = np.clip(s * sample_curve(curves[1], h) * 2, 0, 1)
        v = v * sample_curve(curves[2], h) * 2
    else:
        h = (h + hue - 0.5) % 1
        s = np.clip(s * sat, 0, 1)
        v = v * val
    wave = np.abs((h[..., None] * 6 + [0, 4, 2]) % 6 - 3)
    return v[..., None] * mix(1, np.clip(wave - 1, 0, 1), s[..., None])


def lift_gamma_gain(rgb, lift, gamma, gain):
    # Lift and gain apply in display space. The final gamma is scene-linear.
    x = np.maximum(0, rgb)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    x = np.maximum(0, ((x - 1) * (2 - lift) + 1) * gain)
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return x ** (1 / np.maximum(gamma, 1.0e-6))


def bright_contrast(rgb, brightness, contrast):
    c = contrast * 0.005
    scale = np.where(c > 0, 1 / np.maximum(1 - 2 * c, 1.0e-6), 1 + 2 * c)
    offset = np.where(c > 0, scale * (brightness * 0.01 - c), brightness * 0.01 - c)
    return rgb * scale + offset


def horizontal_lens(image, dispersion):
    # Projector mode shifts the red and blue channels, leaving green fixed.
    delta = float(np.ravel(dispersion)[0].clip(0, 1)) * 5
    rgb = image[..., :3].copy()
    for i, shift in ((0, -delta), (2, delta)):
        rgb[..., i] = ndimage.shift(rgb[..., i], (0, shift), order=1, mode="grid-constant")
    return rgb_alpha(rgb, np.ones_like(image[..., 3:4]))


def sample_curve(values, x):
    grid = np.asarray(values, np.float32)
    u = x * (len(grid) - 1)
    i = np.floor(u).astype(int).clip(0, len(grid) - 2)
    return mix(grid[i], grid[i + 1], u - i)


def mask_image(node, w, h, feather):
    if not node.get("mask"):
        raise Unsupported("missing Blender mask")
    canvas = np.zeros((h, w), np.float32)
    scale = max(w, h)
    t = np.linspace(0, 1, 65)[:-1, None]
    for layer in node["mask"]:
        coverage = np.zeros_like(canvas)
        for spline in layer["splines"]:
            if not spline["cyclic"]:
                raise Unsupported("open mask spline")
            points = spline["points"]
            path = []
            for a, b in zip(points, points[1:] + points[:1], strict=True):
                seg = (
                    (1 - t) ** 3 * a[1]
                    + 3 * (1 - t) ** 2 * t * a[2]
                    + 3 * (1 - t) * t**2 * b[0]
                    + t**3 * b[1]
                )
                path.append(np.hstack([seg, mix(a[3], b[3], t)]))
            path = np.concatenate(path)
            xy = (path[:, :2] - 0.5) * [scale, -scale] + [w * 0.5, h * 0.5]
            im = Image.new("L", (w * 4, h * 4))
            ImageDraw.Draw(im).polygon(list(map(tuple, xy * 4)), fill=255)
            v = np.asarray(im).reshape(h, 4, w, 4).mean((1, 3)) / 255
            if feather and path[:, 2].max() > 0:
                # Nearest point on a tessellated cubic with interpolated knot width.
                y, x = np.indices((h, w))
                dist, idx = cKDTree(xy).query(np.stack([x + 0.5, y + 0.5], axis=-1))
                width = path[idx, 2] * scale
                edge = np.clip(1 - dist / np.maximum(width, 1.0e-6), 0, 1)
                v = np.maximum(v, edge)
            coverage = np.maximum(coverage, v)
        if layer["invert"]:
            coverage = 1 - coverage
        if layer["blend"] not in ("MERGE_ADD", "ADD"):
            raise Unsupported("mask blend " + layer["blend"])
        canvas = np.clip(canvas + coverage * layer["alpha"], 0, 1)
    return canvas[..., None]


def blur(image, size):
    for axis, radius in enumerate(np.ravel(size)[:2]):
        if radius <= 0:
            continue
        x = np.arange(-int(np.ceil(radius)), int(np.ceil(radius)) + 1)
        weights = np.exp(-4.5 * (x / radius) ** 2)
        image = ndimage.convolve1d(image, weights / weights.sum(), axis=1 - axis, mode="nearest")
    return image


# Blender 5.2 compositor socket names and multilayer EXR pass names agree
# except for the Combined image and the legacy depth alias.
RLAYERS = {"Image": "Combined", "Z": "Depth"}


def composite(manifest, passes, visited=None, *, inspect_output=None):
    active = [l["name"] for l in manifest["layers"] if l["enabled"]]
    first = passes[active[0] + ".Combined"]
    h, w = first.shape[:2]
    if not manifest["compositing"] or not manifest["graph"]:
        return first
    if visited is None:
        visited = Counter()

    def evaluate(tree, inputs, output=None):
        @lru_cache(None)
        def get(key, socket):
            value = compute(key, socket)
            if inspect_output is not None and tree is manifest["graph"]:
                inspect_output(key, socket, value)
            return value

        def compute(key, socket):
            n = tree[key]
            kind = n["op"]
            op = kind.removeprefix("ShaderNode").removeprefix("CompositorNode")
            props = n["props"]
            visited[kind] += 1
            sockets = n["inputs"]

            def arg(i):
                s = sockets[i] if isinstance(i, int) else next(a for a in sockets if a["identifier"] == i)
                if not s["link"]:
                    if isinstance(s["value"], str):
                        return s["value"]
                    return np.atleast_1d(np.asarray(s["value"], np.float32))
                val = get(*s["link"])
                if s["type"] == "RGBA":
                    return rgba(val)
                if s["type"] == "VALUE" and val.shape[-1] > 1:
                    return (
                        val[..., :3] @ np.array([[0.2126], [0.7152], [0.0722]], np.float32)
                        if val.shape[-1] == 4
                        else val.mean(axis=-1, keepdims=True)
                    )
                if s["type"] == "VECTOR":
                    return val[..., :3]
                return val

            if n["mute"]:
                if socket not in n["bypass"]:
                    raise Unsupported("muted socket " + key)
                return arg(n["bypass"][socket])
            if op == "NodeGroupInput":
                return inputs[socket]()
            if op == "NodeReroute":
                return arg(0)
            if op == "Group":
                return evaluate(
                    n["group"],
                    {s["identifier"]: lambda j=i: arg(j) for i, s in enumerate(sockets)},
                    socket,
                )
            if op == "RLayers":
                if n.get("scene", manifest["scene"]) != manifest["scene"]:
                    raise Unsupported("cross-scene layer " + key)
                layer = props["layer"] or active[0]
                name = n["outputs"][socket][0]
                if name == "Alpha":
                    return passes[layer + ".Combined"][..., 3:4]
                return passes[layer + "." + RLAYERS.get(name, name)]
            if op == "Mask":
                return mask_image(n, w, h, bool(arg(3)))
            if op == "EllipseMask":
                if arg(0) != "Add":
                    raise Unsupported("ellipse operation")
                cy, cx = np.indices((h, w))
                x, y = arg(3)
                sx, sy = arg(4)
                theta = float(arg(5)[0])
                dx, dy = (cx + 0.5) / w - x, ((h - cy - 0.5) - y * h) / w
                u = dx * np.cos(theta) + dy * np.sin(theta)
                v = dy * np.cos(theta) - dx * np.sin(theta)
                return np.where(
                    ((2 * u / sx) ** 2 + (2 * v / sy) ** 2 <= 1)[..., None],
                    arg(2),
                    arg(1),
                )
            if op == "RelativeToPixel":
                dim = props["reference_dimension"]
                return (
                    arg(0)[:2]
                    * (
                        {
                            "X": w,
                            "Y": h,
                            "BOTH": np.array([w, h]),
                            "PER_DIMENSION": np.array([w, h]),
                        }[dim]
                    )
                )
            if op == "VectorMath":
                if props["operation"] == "SCALE":
                    return arg(0) * arg(3)
                if props["operation"] == "DOT_PRODUCT":
                    return (arg(0) * arg(1)).sum(axis=-1, keepdims=True)
            if op == "Math":
                a, b = arg(0), arg(1)
                ops = {
                    "ADD": np.add,
                    "SUBTRACT": np.subtract,
                    "MULTIPLY": np.multiply,
                    "LESS_THAN": np.less,
                    "GREATER_THAN": np.greater,
                    "MAXIMUM": np.maximum,
                    "MINIMUM": np.minimum,
                    "DIVIDE": lambda a, b: np.divide(
                        a,
                        b,
                        out=np.zeros(np.broadcast_shapes(a.shape, b.shape), np.float32),
                        where=b != 0,
                    ),
                    "POWER": np.power,
                    "LOGARITHM": lambda a, b: np.log(a) / np.log(b),
                }
                if props["operation"] not in ops:
                    raise Unsupported("math " + props["operation"])
                with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                    x = ops[props["operation"]](a, b)
                x = np.where(np.isfinite(x), x, 0).astype(np.float32)
                return x.clip(0, 1) if props["use_clamp"] else x
            if op in ("SeparateColor", "CombineColor"):
                if props["mode"] != "RGB":
                    raise Unsupported("color space " + props["mode"])
                if op == "CombineColor":
                    return np.concatenate(np.broadcast_arrays(*[arg(i) for i in range(4)]), axis=-1)
                k = ["Red", "Green", "Blue", "Alpha"].index(socket)
                return arg(0)[..., k : k + 1]
            if op == "Mix" and props["data_type"] == "RGBA":
                f, a, b = arg("Factor_Float"), arg("A_Color"), arg("B_Color")
                if props["clamp_factor"]:
                    f = f.clip(0, 1)
                fn = {
                    "ADD": np.add,
                    "SUBTRACT": np.subtract,
                    "DIFFERENCE": lambda x, y: abs(x - y),
                    "MIX": lambda x, y: y,
                    "MULTIPLY": np.multiply,
                    "SCREEN": lambda x, y: 1 - (1 - x) * (1 - y),
                }
                mode = props["blend_type"]
                if mode == "DODGE":
                    den = 1 - f * b
                    c = np.where(
                        a == 0,
                        0,
                        np.where(den <= 0, 1, np.minimum(1, a / np.maximum(den, 1.0e-8))),
                    )
                elif mode in fn:
                    c = mix(a, fn[mode](a, b), f)
                else:
                    raise Unsupported("mix " + mode)
                c = rgb_alpha(c[..., :3], a[..., 3:4])
                return c.clip(0, 1) if props["clamp_result"] else c
            if op == "AlphaOver":
                a, b, f = arg(0), arg(1), arg(2)
                if arg(3) != "Over":
                    raise Unsupported("alpha over type")
                alpha = b[..., 3:4]
                if bool(arg(4)):
                    b = rgb_alpha(b[..., :3] * alpha, alpha)
                return a * (1 - f * alpha) + b * f
            if op == "PremulKey":
                color = arg(0)
                rgb, alpha = color[..., :3], color[..., 3:4]
                if arg(1) == "To Straight":
                    return rgb_alpha(rgb / np.where(alpha != 0, alpha, 1), alpha)
                if arg(1) == "To Premultiplied":
                    return rgb_alpha(rgb * alpha, alpha)
                raise Unsupported("alpha conversion")
            if op == "BrightContrast":
                image = arg(0)
                return rgb_alpha(bright_contrast(image[..., :3], arg(1), arg(2)), image[..., 3:4])
            if op == "Lensdist" and arg(1) == "Horizontal":
                return horizontal_lens(arg(0), arg(3))
            if op == "SetAlpha":
                if arg(2) == "Replace Alpha":
                    return rgb_alpha(arg(0)[..., :3], arg(1))
                return arg(0) * arg(1)
            if op == "Invert":
                a = arg(0)
                enabled = np.array([bool(arg(2))] * 3 + [bool(arg(3))])
                return mix(a, 1 - a, enabled * arg(1))
            if op == "Flip":
                a = arg(0)
                if bool(arg(1)):
                    a = a[:, ::-1]
                if bool(arg(2)):
                    a = a[::-1]
                return a
            if op == "Blur" and arg(2) == "Gaussian" and not bool(arg(3)):
                return blur(arg(0), arg(1))
            if op == "Filter" and arg(2) == "Box Sharpen":
                a = arg(0)
                rgb = a[..., :3]
                sharpen = 10 * rgb - 9 * ndimage.uniform_filter(rgb, (3, 3, 1), mode="nearest")
                return rgb_alpha(np.maximum(0, mix(rgb, sharpen, arg(1))), a[..., 3:4])
            if op == "DilateErode" and arg(2) == "Feather" and arg(4) == "Sphere":
                a = arg(0)[..., 0]
                d = int(arg(1)[0])
                # A separable maximum with spherical falloff, complemented for erosion.
                u = a if d >= 0 else 1 - a
                for axis in (0, 1):
                    result = u.copy()
                    for i in range(1, abs(d)):
                        weight = np.sqrt(1 - (i / d) ** 2)
                        x, y = [slice(None)] * 2, [slice(None)] * 2
                        x[axis], y[axis] = slice(i, None), slice(None, -i)
                        for j, k in ((tuple(x), tuple(y)), (tuple(y), tuple(x))):
                            result[j] = np.maximum(result[j], u[k] * weight)
                    u = result
                return (u if d >= 0 else 1 - u)[..., None]
            if op in ("ColorBalance", "HueSat", "HueCorrect", "CurveRGB", "Gamma"):
                a = arg(0)
                rgb = a[..., :3]
                f = arg(1)
                if op == "ColorBalance":
                    if arg(2) == "Lift/Gamma/Gain":
                        y = lift_gamma_gain(
                            rgb,
                            arg("Color Lift")[:3] + arg("Base Lift"),
                            arg("Color Gamma")[:3] * arg("Base Gamma"),
                            arg("Color Gain")[:3] * arg("Base Gain"),
                        )
                        return rgb_alpha(mix(rgb, y, f), a[..., 3:4])
                    if not arg(2).startswith("Offset/Power/Slope"):
                        raise Unsupported("color balance type")
                    y = (
                        np.maximum(
                            0,
                            rgb * arg("Color Slope")[:3] + arg("Color Offset")[:3] + arg("Base Offset"),
                        )
                        ** arg("Color Power")[:3]
                    )
                elif op == "HueCorrect":
                    y = hsv_adjust(a, 0, 0, 0, n["curves"])
                elif op == "HueSat":
                    y = hsv_adjust(a, arg(1)[..., 0], arg(2)[..., 0], arg(3)[..., 0])
                    f = arg(4)
                elif op == "Gamma":
                    return rgb_alpha(np.maximum(rgb, 0) ** f, a[..., 3:4])
                else:
                    curves = n["curves"]
                    x = (rgb - arg(2)[..., :3]) / np.maximum(1.0e-6, arg(3)[..., :3] - arg(2)[..., :3])
                    x = sample_curve(curves[3], x)
                    y = np.stack([sample_curve(curves[i], x[..., i]) for i in range(3)], axis=-1)
                return rgb_alpha(mix(rgb, y, f), a[..., 3:4])
            raise Unsupported(f"{key} ({kind}) {props}")

        end = next(
            n for n in tree.values() if n["op"] == "NodeGroupOutput" and n["props"]["is_active_output"]
        )
        target = next(s for s in end["inputs"] if s["identifier"] == output) if output else end["inputs"][0]
        if not target["link"]:
            raise Unsupported("unlinked compositor output")
        return get(*target["link"])

    image = np.broadcast_to(rgba(evaluate(manifest["graph"], {})), (h, w, 4)).astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError("nonfinite composite")
    return image
