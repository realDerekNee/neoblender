"""Lower supported image Bump and scalar Displacement graphs to linear fields.

Only data from the material images enters the snapshot. The mesh metric and
ray differential belong to the renderer. Unknown graphs keep the chart path.
"""

import math
from typing import NamedTuple

import numpy as np


def through_reroutes(socket):
    """Follow only unambiguous pass-through links, including shared UV wires."""
    seen = set()
    while socket and socket.is_linked and len(socket.links) == 1:
        node = socket.links[0].from_node
        if node.type != "REROUTE":
            break
        if node in seen or node.mute:
            return None
        seen.add(node)
        socket = node.inputs[0]
    return socket


def linked(socket, kind, output=None):
    socket = through_reroutes(socket)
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


class Product(NamedTuple):
    image: object
    factor: float


class ModulatedBlue(NamedTuple):
    image: object
    factor: float


def blue_modulation(socket, displacement, repeat):
    """Bump uses the displacement channel multiplied by a linear grayscale ramp."""
    mix = linked(socket, "MIX", "Result")
    if not mix or mix.data_type != "RGBA" or mix.blend_type != "MULTIPLY":
        return
    inputs = [s for s in mix.inputs if s.enabled]
    if len(inputs) != 3:
        return
    factor, a, b = inputs
    if factor.is_linked or not 0 <= factor.default_value <= 1:
        return
    sep = linked(displacement, "SEPARATE_COLOR", "Blue")
    if not sep or linked(a, "SEPARATE_COLOR", "Blue") != sep:
        return
    ramp = linked(b, "VALTORGB", "Color")
    if not ramp:
        return
    curve = ramp.color_ramp
    if (
        curve.interpolation != "LINEAR"
        or curve.color_mode != "RGB"
        or [(e.position, tuple(e.color)[:3]) for e in curve.elements]
        != [(0, (0, 0, 0)), (1, (1, 1, 1))]
    ):
        return
    mask = image(ramp.inputs[0], repeat)
    if not mask or mask.colorspace_settings.name != "Non-Color":
        return
    # The two fields share one UV chart. Reject independent mapping nodes.
    base_uv = linked(sep.inputs[0], "TEX_IMAGE").inputs["Vector"]
    mask_uv = linked(ramp.inputs[0], "TEX_IMAGE").inputs["Vector"]
    if linked(base_uv, "MAPPING") != linked(mask_uv, "MAPPING"):
        return
    return ModulatedBlue(mask, factor.default_value)


def product_inputs(socket, repeat):
    mix = linked(socket, "MIX", "Result")
    if not mix or mix.data_type != "RGBA" or mix.blend_type != "MULTIPLY":
        return
    enabled = [s for s in mix.inputs if s.enabled]
    if len(enabled) != 3:
        return
    factor, a, b = enabled
    if factor.is_linked or not 0 <= factor.default_value <= 1:
        return
    x, y = image(a, repeat), image(b, repeat)
    if x and y:
        return x, Product(y, factor.default_value)


def image_bytes(image, limit):
    """Cycles reduces byte images before filtering and sRGB conversion.

    Mip levels average pairs on each axis in file orientation. Blender
    exposes bottom-up rows, so flip only AFTER dropping an odd last row.
    """
    width, height = image.size
    rgba = np.empty((height, width, 4), np.float32)
    image.pixels.foreach_get(rgba.ravel())
    rgb = np.rint(rgba[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
    while limit and max(rgb.shape[:2]) > limit:
        h, w = rgb.shape[:2]
        if min(h, w) < 2:
            return None
        blocks = rgb[: h & ~1, : w & ~1].reshape(h // 2, 2, w // 2, 2, 3)
        rgb = ((blocks.sum(axis=(1, 3), dtype=np.uint16) + 2) // 4).astype(np.uint8)
    return rgb[::-1]


def stage_product(out, base, mask, socket, limit):
    """Keep the two images separate through lookup. Support default UVs only."""
    pair = product_inputs(socket, None)
    if pair is None:
        return
    a, b = pair
    if (
        a.colorspace_settings.name != "sRGB"
        or b.image.colorspace_settings.name != "Non-Color"
    ):
        return
    layer = image_bytes(b.image, limit)
    if layer is None or not np.all(layer == layer[:, :, :1]):
        return
    rgb = image_bytes(a, limit)
    if rgb is None:
        return
    np.save(out / f"native{base}.npy", rgb, allow_pickle=False)
    np.save(out / f"native{mask}.npy", layer, allow_pickle=False)
    return b.factor


def tangent_plan(normal, scale, repeat):
    """Tangent-space Normal Map and independently wired bump-only displacement."""
    if (
        not scale
        or scale.operation != "MULTIPLY"
        or scale.use_clamp
        or scale.inputs[0].is_linked
        or normal.space != "TANGENT"
        or normal.uv_map
        or getattr(normal, "invert_green", False)
        or normal.inputs["Strength"].is_linked
    ):
        return
    strength = normal.inputs["Strength"].default_value
    gain = scale.inputs[0].default_value
    rgb = image(normal.inputs["Color"], repeat)
    disp = blue(scale.inputs[1], repeat)
    channel = 2
    if not disp:
        invert = linked(scale.inputs[1], "INVERT", "Color")
        if not invert or invert.inputs[0].is_linked:
            return
        # The additive constant cancels when differencing heights.
        gain *= 1 - 2 * invert.inputs[0].default_value
        disp = image(invert.inputs[1], repeat)
        channel = None
    if (
        not rgb
        or not disp
        or rgb.colorspace_settings.name != "Non-Color"
        or tuple(rgb.size) != tuple(disp.size)
        or not math.isfinite(gain)
        or not math.isfinite(strength)
        or strength < 0
    ):
        return
    return [strength, 1.0, gain, 3], rgb, channel, disp


def plan(mat, repeat):
    if mat.displacement_method != "BUMP" or not mat.cycles.use_bump_map_correction:
        return
    output = mat.node_tree.get_output_node("CYCLES")
    if not output:
        return
    bsdf = linked(output.inputs["Surface"], "BSDF_PRINCIPLED")
    scale = linked(output.inputs["Displacement"], "MATH", "Value")
    if not bsdf:
        return
    normal = linked(bsdf.inputs["Normal"], "NORMAL_MAP", "Normal")
    if normal:
        return tangent_plan(normal, scale, repeat)
    bump = linked(bsdf.inputs["Normal"], "BUMP", "Normal")
    if (
        not bump
        or getattr(bump, "use_object_space", False)
        or any(
            bump.inputs[k].is_linked
            for k in ["Strength", "Distance", "Filter Width", "Normal"]
        )
        or bump.inputs["Filter Width"].default_value != 1
    ):
        return
    strength = bump.inputs["Strength"].default_value
    distance = bump.inputs["Distance"].default_value * (-1 if bump.invert else 1)
    h = bump.inputs["Height"]
    primary = image(h, repeat)
    secondary = None
    if not output.inputs["Displacement"].is_linked:
        if not primary and (pair := product_inputs(h, repeat)):
            primary, secondary = pair
        if primary and math.isfinite(strength) and math.isfinite(distance):
            # One height channel. The second field has zero gain, so
            # masking uses the smooth mesh normal on the original surface.
            return [strength, distance, 0.0, 2], primary, secondary, None
        return
    if not scale or scale.operation != "MULTIPLY" or scale.use_clamp:
        return
    disp = blue(scale.inputs[1], repeat)
    if not disp:
        return
    if not scale.inputs[0].is_linked:
        if not primary:
            secondary = blue_modulation(h, scale.inputs[1], repeat)
            if not secondary:
                return
            primary = disp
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
    if tuple(primary.size) != tuple(disp.size) or not all(
        map(math.isfinite, (strength, distance, gain))
    ):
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
    return (
        v.copy()
        if channel is not None
        else v @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    )


def shrink(a, limit):
    """Honor integral mip reductions from the render texture limit in linear space."""
    if limit:
        while max(a.shape[:2]) > limit and not (a.shape[0] % 2 or a.shape[1] % 2):
            a = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) * 0.25
    return a


def pack_tangent(rgb, height):
    """RGB remains data. Compand only the fourth channel for dark sRGB height sources."""
    if rgb.shape != height.shape + (3,) or height.ndim != 2 or not height.size:
        raise ValueError("incompatible tangent and displacement images")
    if not np.isfinite(rgb).all() or not np.isfinite(height).all():
        raise ValueError("non-finite tangent or displacement")
    rgba = np.empty(height.shape + (4,), np.uint8)
    rgba[:, :, :3] = np.rint(rgb.clip(0, 1) * 255)
    h = height.clip(0, 1)
    encoded = np.where(h <= 0.0031308, h * 12.92, 1.055 * h ** (1 / 2.4) - 0.055)
    rgba[:, :, 3] = np.rint(encoded * 255)
    return rgba


def resample(a, h, w):
    """Bilinear lookup at the target texel centers with REPEAT at seams."""
    if a.shape[:2] == (h, w):
        return a
    sx = (np.arange(w) + 0.5) * a.shape[1] / w - 0.5
    sy = (np.arange(h) + 0.5) * a.shape[0] / h - 0.5
    ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx = (sx - ix).astype("f")[None, :, None]
    fy = (sy - iy).astype("f")[:, None, None]
    row = a[:, ix] * (1 - fx) + a[:, (ix + 1) % a.shape[1]] * fx
    return row[iy] * (1 - fy) + row[(iy + 1) % a.shape[0]] * fy


def product_pixels(primary, product, limit):
    """Mix in linear RGB before converting the resulting color to height."""
    x = shrink(pixels(primary, slice(None)), limit)
    y = shrink(pixels(product.image, slice(None)), limit)
    h, w = max(x.shape[0], y.shape[0]), max(x.shape[1], y.shape[1])
    rgb = resample(x, h, w) * (1.0 + product.factor * (resample(y, h, w) - 1.0))
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def pack(a, b):
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError("mismatched height fields")
    xy = np.stack([a, b], axis=-1)
    if not np.isfinite(xy).all() or xy.min() < 0 or xy.max() > 1.000001:
        raise ValueError("fields outside the UNORM range")
    return np.rint(xy.clip(0, 1) * 65535).astype(">u2").view(np.uint8)


def stage(out, index, inputs, limit=None, *, pending_blue=None):
    params, primary, secondary, disp = inputs
    if isinstance(secondary, ModulatedBlue):
        # Preserve both height derivatives on the original displacement
        # grid. The Bump strength and displacement gain stay independent.
        src = image_bytes(disp, limit)
        data = image_bytes(secondary.image, limit)
        if src is None or data is None:
            # A render mip would erase the narrow axis. Keep the chart path.
            return None
        blue_bytes = src[:, :, 2].astype("f") / 255
        if disp.colorspace_settings.name == "sRGB":
            b = np.where(
                blue_bytes <= 0.04045, blue_bytes / 12.92, ((blue_bytes + 0.055) / 1.055) ** 2.4
            )
        else:
            b = blue_bytes
        mask = (data.astype("f") / 255) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        mask = resample(mask[:, :, None], *b.shape)[:, :, 0]
        a = b * (1.0 + secondary.factor * (mask - 1.0))
        np.save(out / f"field{index}.npy", pack(a, b), allow_pickle=False)
        return params
    if params[3] == 3:
        h = shrink(pixels(disp, secondary), limit)
        rgb = shrink(pixels(primary, slice(None)), limit)
        np.save(out / f"field{index}.npy", pack_tangent(rgb, h), allow_pickle=False)
        return params
    if isinstance(secondary, Product):
        a = product_pixels(primary, secondary, limit)
        secondary = None
    else:
        a = pixels(primary)
        if not disp:
            a = shrink(a, limit)
    b = pixels(disp, 2) if disp else np.zeros_like(a)
    if secondary and params[3] == 1 and pending_blue is not None:
        # The base color pass may retain this exact image as encoded bytes.
        # Delay both decoding and resampling until we know the final layout.
        pending_blue[index] = secondary
    elif secondary:
        # Mixed height sockets may have different image resolutions.
        np.save(
            out / f"field{index}-blue.npy", pixels(secondary, 2), allow_pickle=False
        )
    np.save(out / f"field{index}.npy", pack(a, b), allow_pickle=False)
    return params


def resolve_blue(out, rec, image, base_image):
    """Reuse the unmodulated sRGB base only when both lookups have identical UVs."""
    params = rec["height_field"]
    if (
        params[3] == 1
        and base_image is not None
        and base_image == image
        and rec.get("encoded_base")
        and not any(rec.get(k) for k in ("base_repeat", "normal_repeat", "uv_repeat"))
    ):
        params[3] = 5
    else:
        np.save(out / f"field{rec['normal_tile']}-blue.npy", pixels(image, 2), allow_pickle=False)


def finish(out, table):
    from PIL import Image

    for i in {idx for rec in table.values() for idx in rec.get("native_tiles", [])}:
        path = out / f"native{i}.npy"
        Image.fromarray(np.load(path, allow_pickle=False)).save(
            out / f"map{i}.png", compress_level=1
        )
        path.unlink()

    for base, mask in {
        (m["base_tile"], m["multiplier_tile"])
        for m in table.values()
        if "multiplier_tile" in m
    }:
        for i in (base, mask):
            path = out / f"native{i}.npy"
            Image.fromarray(np.load(path, allow_pickle=False)).save(
                out / f"map{i}.png", compress_level=1
            )
            path.unlink()
    slots = {
        m["normal_tile"]: m["height_field"]
        for m in table.values()
        # The tiled RGB mix stores a native multiplier in the normal slot.
        if "height_field" in m and m["height_field"][3] != 4
    }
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
