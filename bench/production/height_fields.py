"""Lower a supported Bump + scalar Displacement graph to linear texture fields.

Only data from the material images enters the snapshot. The mesh metric and
ray differential belong to the renderer. Unknown graphs keep the chart path.
"""

import math

import numpy as np


def linked(socket, kind, output=None):
    if not socket or not socket.is_linked or len(socket.links) != 1:
        return None
    link = socket.links[0]
    n = link.from_node
    if n.type != kind or n.mute or (output and link.from_socket.name != output):
        return None
    return n


def image(socket, repeat):
    n = linked(socket, "TEX_IMAGE", "Color")
    if (
        not n
        or not n.image
        or n.projection != "FLAT"
        or n.extension != "REPEAT"
        or n.interpolation != "Linear"
    ):
        return None
    uv = n.inputs["Vector"]
    if uv.is_linked and (not repeat or not linked(uv, "MAPPING", "Vector")):
        return None
    im = n.image
    if (
        im.is_float
        or im.depth != 24
        or im.source != "FILE"
        or im.colorspace_settings.name not in ("sRGB", "Non-Color")
        or min(im.size) < 1
        or max(im.size) > 4096
    ):
        return None
    return im


def blue(socket, repeat):
    n = linked(socket, "SEPARATE_COLOR", "Blue")
    if n and n.mode == "RGB":
        return image(n.inputs[0], repeat)


def plan(mat, repeat):
    if mat.displacement_method != "BUMP" or not mat.cycles.use_bump_map_correction:
        return
    output = mat.node_tree.get_output_node("CYCLES")
    if not output:
        return
    bsdf = linked(output.inputs["Surface"], "BSDF_PRINCIPLED")
    scale = linked(output.inputs["Displacement"], "MATH", "Value")
    if not bsdf or not scale or scale.operation != "MULTIPLY" or scale.use_clamp:
        return
    bump = linked(bsdf.inputs["Normal"], "BUMP", "Normal")
    if (
        not bump
        or getattr(bump, "use_object_space", False)
        or any(bump.inputs[k].is_linked for k in ["Strength", "Distance", "Filter Width", "Normal"])
        or bump.inputs["Filter Width"].default_value != 1
    ):
        return
    strength = bump.inputs["Strength"].default_value
    distance = bump.inputs["Distance"].default_value * (-1 if bump.invert else 1)
    h = bump.inputs["Height"]
    primary = image(h, repeat)
    secondary = None
    disp = blue(scale.inputs[1], repeat)
    if not disp:
        return
    if primary and not scale.inputs[0].is_linked:
        gain = scale.inputs[0].default_value
        mode = 2
    elif linked(scale.inputs[0], "BUMP", "Normal") == bump:
        mix = linked(h, "MIX", "Result")
        if not mix or mix.data_type != "RGBA" or mix.blend_type != "MIX":
            return
        enabled = [s for s in mix.inputs if s.enabled]
        if len(enabled) != 3:
            return
        f, a, b = enabled
        if f.is_linked or f.default_value != 0.5:
            return
        primary = image(a, repeat)
        secondary = blue(b, repeat)
        if not primary or not secondary:
            return
        gain = 1.0
        mode = 1
    else:
        return
    if tuple(primary.size) != tuple(disp.size) or not all(map(math.isfinite, (strength, distance, gain))):
        return
    return [strength, distance, gain, mode], primary, secondary, disp


def pixels(im, channel=None):
    w, h = im.size
    a = np.empty((h, w, 4), np.float32)
    im.pixels.foreach_get(a.ravel())
    v = a[::-1, :, :3]
    if channel is not None:
        v = v[:, :, channel]
    if im.colorspace_settings.name == "sRGB":
        v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    # Rec.709 luminance for Color -> Value. Non-color data stays linear.
    return v.copy() if channel is not None else v @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def pack(a, b):
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError("mismatched height fields")
    xy = np.stack([a, b], axis=-1)
    if not np.isfinite(xy).all() or xy.min() < 0 or xy.max() > 1.000001:
        raise ValueError("fields outside the UNORM range")
    return np.rint(xy.clip(0, 1) * 65535).astype(">u2").view(np.uint8)


def stage(out, index, inputs):
    params, primary, secondary, disp = inputs
    a = pixels(primary)
    b = pixels(disp, 2)
    if secondary:
        # Mixed height sockets may have different image resolutions.
        np.save(out / f"field{index}-blue.npy", pixels(secondary, 2), allow_pickle=False)
    np.save(out / f"field{index}.npy", pack(a, b), allow_pickle=False)
    return params


def finish(out, table):
    from PIL import Image

    slots = {m["normal_tile"]: m["height_field"] for m in table.values() if "height_field" in m}
    for i, params in slots.items():
        path = out / f"field{i}.npy"
        data = np.load(path, allow_pickle=False)
        if params[3] == 1:
            second = out / f"field{i}-blue.npy"
            im = Image.fromarray(np.load(second, allow_pickle=False))
            h, w, _ = data.shape
            v = np.asarray(im.resize((w, h), Image.Resampling.BILINEAR))
            a, b = np.moveaxis(data.view(">u2").astype("f") / 65535.0, 2, 0)
            data = pack(0.5 * (a + v), b)
            second.unlink()
        Image.fromarray(data).save(out / f"map{i}.png", compress_level=1)
        path.unlink()
