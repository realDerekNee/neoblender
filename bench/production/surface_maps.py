"""Preserve image coordinates and differentiate scalar Bump inputs on the mesh.

No scene lighting, camera-space inputs or reference pixels enter the maps.
Unsupported graphs stay on the original parameter atlas path.
"""

import math

import numpy as np
from height_fields import image_bytes, linked, pack


def box_uv(xyz, normals):
    """Cycles Image Texture BOX projections, before any object transform."""
    axis = np.argmax(np.abs(normals), axis=1)
    uv = np.empty((*xyz.shape[:2], 2), xyz.dtype)
    for face, (s, t) in enumerate(((1, 2), (0, 2), (1, 0))):
        use = axis == face
        signed = normals[use, face]
        flip = signed < 0 if face == 0 else signed > 0
        uv[use, :, 0] = np.where(flip[:, None], 1 - xyz[use, :, s], xyz[use, :, s])
        uv[use, :, 1] = xyz[use, :, t]
    return uv


def box_frame(matrix, mapping, blend):
    """Map world points to texture space, but world normals to object space."""
    matrix = np.asarray(matrix, dtype=np.float64)
    frame = np.zeros((6, 4))
    frame[:3] = np.asarray(mapping) @ np.linalg.inv(matrix)
    frame[3:, :3] = matrix[:3, :3].T
    frame[3, 3] = blend
    return frame.tolist()


def spherical_tangent_uv(points):
    """Fallback tangent chart on an untextured mesh, in object space.

    The box mapping belongs to the three texture lookups. A tangent-space
    normal map without an active UV layer uses a separate spherical chart.
    Keep each longitude near its triangle's first corner at the branch cut.
    """
    x, y, z = np.moveaxis(points, -1, 0)
    radius = np.hypot(x, y)
    u = np.arctan2(y, x) / (2 * np.pi)
    u -= np.rint(u - u[:, :1])
    v = np.arctan2(z, radius) / np.pi + 0.5
    return np.stack((u, v), axis=-1)


def box_tangent_uv(record, local_triangles, normals, has_uv):
    """Return a replacement chart only when the input UVs cannot be used."""
    if "box_blend" in record:
        if has_uv:
            return None
        if "normal_tile" in record:
            return spherical_tangent_uv(local_triangles)
    transform = np.asarray(record["object_box"], dtype=np.float32)
    xyz = local_triangles @ transform[:, :3].T + transform[:, 3]
    return box_uv(xyz, normals.sum(axis=1))


def box_weights(normal, blend):
    """Face weights at displacement vertices. Same regions as box_surface."""
    a = np.abs(normal)
    a = a / a.sum(1, keepdims=True).clip(min=1.0e-18)
    t = 0.5 * (1 + blend)
    weights = np.zeros_like(a)
    left = np.ones(len(a), dtype=bool)
    for k in range(3):
        use = left & (
            a[:, k] > t * (a[:, k] + np.maximum(a[:, (k + 1) % 3], a[:, (k + 2) % 3]))
        )
        weights[use, k] = 1
        left[use] = False
    if blend <= 0:
        weights[left, 0] = 1
        return weights
    for x, y, z in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        total = a[:, x] + a[:, y]
        use = left & (a[:, z] < (1 - t) * total)
        v = ((a[use, x] / total[use] + t - 1) / blend).clip(0, 1)
        weights[use, x], weights[use, y] = v, 1 - v
        left[use] = False
    weights[left] = (((2 - t) * a[left] + t - 1) / blend).clip(min=0)
    return weights


def box_height(field, points, normal, blend):
    """Bilinear, repeated lookup in Blender's bottom-up image buffer."""
    weights = box_weights(normal, blend)
    h, w = field.shape
    result = np.zeros(len(points), dtype=np.float32)
    for i, (s, t) in enumerate(((1, 2), (0, 2), (1, 0))):
        use = weights[:, i] > 0
        flip = normal[use, i] < 0 if i == 0 else normal[use, i] > 0
        u = np.where(flip, 1 - points[use, s], points[use, s]) * w - 0.5
        v = points[use, t] * h - 0.5
        x, y = np.floor(u).astype(int), np.floor(v).astype(int)
        u, v = u - x, v - y
        lo = field[y % h, x % w] * (1 - u) + field[y % h, (x + 1) % w] * u
        hi = field[(y + 1) % h, x % w] * (1 - u) + field[(y + 1) % h, (x + 1) % w] * u
        result[use] += weights[use, i] * (lo * (1 - v) + hi * v)
    return result


def displacement_graph(mat, limit):
    """Return a static scalar BOX displacement. BOTH retains smooth normals.

    Do not change BUMP-only assets or pure displacement (which requires new
    normals). Only the supplied mesh is displaced, without new subdivisions.
    """
    if not mat or not mat.node_tree or mat.displacement_method != "BOTH":
        return
    root = mat.node_tree.get_output_node("CYCLES")
    disp = root and linked(root.inputs["Displacement"], "DISPLACEMENT", "Displacement")
    if (
        not disp
        or disp.space != "OBJECT"
        or any(disp.inputs[k].is_linked for k in ("Normal", "Midlevel", "Scale"))
    ):
        return
    tex = linked(disp.inputs["Height"], "TEX_IMAGE", "Color")
    im = source_image(tex, "Non-Color", "BOX")
    if not im or (limit and max(im.size) > limit):
        return
    transform = linked(tex.inputs["Vector"], "MAPPING", "Vector")
    if (
        not transform
        or transform.vector_type != "POINT"
        or any(transform.inputs[k].is_linked for k in ("Location", "Rotation", "Scale"))
        or any(transform.inputs["Rotation"].default_value)
    ):
        return
    coord = linked(transform.inputs["Vector"], "TEX_COORD", "Object")
    if not coord or coord.object:
        return
    data = np.empty((im.size[1], im.size[0], 4), "f")
    im.pixels.foreach_get(data.ravel())
    if not np.allclose(data[..., :3], data[..., :1], atol=1e-6) or not np.all(
        data[..., 3] == 1
    ):
        return
    return (
        data[..., 0].copy(),
        np.array(transform.inputs["Scale"].default_value, "f"),
        np.array(transform.inputs["Location"].default_value, "f"),
        tex.projection_blend,
        disp.inputs["Midlevel"].default_value,
        disp.inputs["Scale"].default_value,
    )


def displaced_points(points, normal, graph):
    field, scale, offset, blend, midlevel, distance = graph
    values = box_height(field, points * scale + offset, normal, blend)
    return points + normal * ((values - midlevel) * distance)[:, None]


def noise_bump(bsdf):
    """Static, normalized 3D fBM from object coordinates into Bump."""
    bump = linked(bsdf.inputs["Normal"], "BUMP", "Normal")
    if (
        not bump
        or getattr(bump, "use_object_space", False)
        or any(
            bump.inputs[p].is_linked
            for p in ("Strength", "Distance", "Normal", "Filter Width")
        )
        or bump.inputs["Filter Width"].default_value != 1
    ):
        return
    n = linked(bump.inputs["Height"], "TEX_NOISE")
    if (
        not n
        or bump.inputs["Height"].links[0].from_socket.name not in ("Fac", "Factor")
        or n.noise_dimensions != "3D"
        or n.noise_type != "FBM"
        or not n.normalize
        or any(
            n.inputs[p].is_linked
            for p in ("Scale", "Detail", "Roughness", "Lacunarity", "Distortion")
        )
        or n.inputs["Distortion"].default_value != 0
    ):
        return
    mapping = linked(n.inputs["Vector"], "MAPPING", "Vector")
    if (
        not mapping
        or mapping.vector_type not in {"POINT", "VECTOR"}
        or any(mapping.inputs[p].is_linked for p in ("Location", "Rotation", "Scale"))
        or any(any(mapping.inputs[p].default_value) for p in ("Location", "Rotation"))
    ):
        return
    coord = linked(mapping.inputs["Vector"], "TEX_COORD", "Object")
    x, y, z = mapping.inputs["Scale"].default_value
    if not coord or coord.object or x != y or x != z:
        return
    freq = x * n.inputs["Scale"].default_value
    return [
        [
            freq,
            *[n.inputs[p].default_value for p in ("Detail", "Roughness", "Lacunarity")],
        ],
        [
            bump.inputs["Strength"].default_value,
            bump.inputs["Distance"].default_value * (-1 if bump.invert else 1),
            0.0,
            0.0,
        ],
    ]


def metal_frame(matrix, center, size, strength, turns):
    """Map a world point to the generated spherical tangent before projection.

    Generated coordinates are object-local. Their azimuthal vector transforms
    like a normal, including on mirrored and non-uniformly scaled instances.
    Projection and rotation need the interpolated normal at the surface hit.
    """
    inv = np.linalg.inv(np.asarray(matrix, dtype=np.float64))
    scale = 2 * np.asarray(size, dtype=np.float64)[:2]
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        return None
    xy = inv[:2].copy()
    xy[:, 3] -= np.asarray(center)[:2]
    xy /= scale[:, None]
    rows = np.outer(inv[1, :3], xy[0]) - np.outer(inv[0, :3], xy[1])
    angle = float(turns) * (2 * np.pi)
    return rows.tolist() + [[float(strength), float(np.cos(angle)), float(np.sin(angle)), 0.0]]


def assign_frames(blocks, table, audit, frames, field="box_frame"):
    """Share image tiles, not transforms, between instances of one material."""
    variants = {}
    for index, frame in frames.items():
        key = blocks[index][0]
        record = table[key]
        if field in record and record[field] != frame:
            ident = (key, tuple(map(tuple, frame)))
            if ident not in variants:
                label = "BOX" if field == "box_frame" else "tangent"
                name = f"{key} [{label} instance {index}]"
                if name in table:
                    raise ValueError(f"collision with material {name}")
                variants[ident] = name
                table[name] = {**record, field: frame}
                audit[name] = dict(audit[key])
            blocks[index][0] = variants[ident]
        else:
            record[field] = frame


def srgb(linear):
    c = np.clip(linear, 0, 1)
    value = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.rint(255 * value).astype(np.uint8)


def native(out, record, index, data):
    np.save(out / f"native{index}.npy", data, allow_pickle=False)
    record.setdefault("native_tiles", []).append(index)


def quadratic_emitter(plane, scale, location, size):
    """Cycles TEXTURE mapping on a local XY plane, sampled at texel centers."""
    lo, hi = (np.asarray(v, dtype=np.float64) for v in plane)
    scale = np.asarray(scale, dtype=np.float64)
    offset = lo - np.asarray(location, dtype=np.float64)
    if hi[2] != lo[2] or min(hi[:2] - lo[:2]) <= 0 or not np.all(np.isfinite([lo, hi, scale, offset])):
        return None
    if np.any(scale == 0):
        return None
    u = (np.arange(size) + 0.5) / size
    x = (offset[0] + u * (hi[0] - lo[0])) / scale[0]
    y = (offset[1] + u[::-1] * (hi[1] - lo[1])) / scale[1]
    r = np.sqrt(x[None, :] ** 2 + y[:, None] ** 2 + (offset[2] / scale[2]) ** 2)
    return np.repeat(srgb(np.maximum(0.999999 - r, 0) ** 2)[:, :, None], 3, axis=2)


def constant_color(prior, values):
    """Intersect the evidence from every mesh using this color attribute."""
    if prior is None or values is None or not len(values):
        return None
    rgba = tuple(float(v) for v in values[0])
    if (prior and rgba != prior) or not np.all(values == values[0]):
        return None
    return rgba


def static_mix(socket):
    n = linked(socket, "MIX", "Result")
    if not n or n.data_type != "RGBA" or n.blend_type != "MIX":
        return
    values = [p for p in n.inputs if p.enabled]
    if (
        len(values) == 3
        and not values[0].is_linked
        and 0 <= values[0].default_value <= 1
    ):
        return values[0].default_value, values[1], values[2]


def stage_two_scales(out, rec, tiles, limit):
    """Two independently repeated grayscale images feeding color AND roughness.

    Keep all nonlinear operations after texture filtering. Capture transfer
    tables only for a checked graph with a neutral curve and neutral ramp.
    """
    from materials import tiled_uv_scale

    if (
        "height_field" not in rec
        or not rec.get("normal_repeat")
        or not rec.get("roughness_repeat")
        or "base_tile" not in rec
        or "roughness_tile" not in rec
        or rec.get("shadow_source")
        or any(
            k in rec
            for k in (
                "multiplier_tile",
                "uv_repeat",
                "facing_table",
                "overlay",
                "specular_tile",
            )
        )
    ):
        return
    base, rough = rec["base_tile"], rec["roughness_tile"]
    mat, name, ci, field = tiles[base]
    node = mat.node_tree.nodes[name]
    if (
        node.type != "BSDF_PRINCIPLED"
        or field != "Color"
        or tiles[rough][3] != "Roughness"
    ):
        return
    curve = linked(node.inputs[ci], "CURVE_RGB", "Color")
    gamma = linked(node.inputs["Roughness"], "GAMMA", "Color")
    if (
        not curve
        or not gamma
        or gamma.inputs[1].is_linked
        or gamma.inputs[1].default_value <= 0
    ):
        return
    ramp = linked(gamma.inputs[0], "VALTORGB", "Color")
    outer = static_mix(curve.inputs["Color"])
    if not ramp or not outer or outer[2].is_linked:
        return
    g, socket, constant = outer
    inner = static_mix(socket)
    tint = list(constant.default_value)[:3]
    if not inner or min(tint) != max(tint) or not 0 <= tint[0] <= 1:
        return
    f, a, b = inner
    first = linked(a, "TEX_IMAGE", "Color")
    second = linked(b, "TEX_IMAGE", "Color")
    if not first or first != linked(ramp.inputs[0], "TEX_IMAGE", "Color"):
        return
    ra, rb = tiled_uv_scale(mat.node_tree, a), tiled_uv_scale(mat.node_tree, b)
    if ra != rec["roughness_repeat"] or rb != rec["normal_repeat"]:
        return
    m = curve.mapping
    m.initialize()
    if (
        curve.inputs[0].is_linked
        or curve.inputs[0].default_value != 1
        or m.tone != "STANDARD"
        or any(m.black_level)
        or tuple(m.white_level) != (1.0, 1.0, 1.0)
        or any(
            len(c.points) != 2
            or tuple(c.points[0].location) != (0.0, 0.0)
            or tuple(c.points[1].location) != (1.0, 1.0)
            for c in list(m.curves)[:3]
        )
        or ramp.color_ramp.interpolation != "LINEAR"
        or ramp.color_ramp.color_mode != "RGB"
        or any(min(e.color[:3]) != max(e.color[:3]) for e in ramp.color_ramp.elements)
    ):
        return
    x, y = source_image(first, "sRGB", "FLAT"), source_image(second, "sRGB", "FLAT")
    if not x or not y or x.is_float or y.is_float:
        return
    ux, uy = image_bytes(x, limit), image_bytes(y, limit)
    if any(data is None or not np.all(data == data[:, :, :1]) for data in (ux, uy)):
        return
    params = [[(1 - f) * (1 - g), f * (1 - g), g * tint[0], 0.0]]
    for k in range(257):
        q = k / 256.0
        color = m.evaluate(m.curves[3], q)
        gloss = ramp.color_ramp.evaluate(q)[0] ** gamma.inputs[1].default_value
        if not 0 <= color <= 1.000001 or not 0 <= gloss <= 1.000001:
            return
        params.append([color, gloss, 0.0, 0.0])
    native(out, rec, base, uy)
    native(out, rec, rough, ux)
    rec.update(
        encoded_base=True, data_roughness=True, base_repeat=rb, two_scales=params
    )
    for i in (base, rough):
        tiles[i] = (*tiles[i][:3], "Native")
    return True


def inverted_y(socket):
    """Match exactly (R, 1-G, B). Do not flip OpenGL maps a second time."""
    combine = linked(socket, "COMBINE_COLOR", "Color")
    if not combine or combine.mode != "RGB":
        return
    sep = linked(combine.inputs[0], "SEPARATE_COLOR", "Red")
    minus = linked(combine.inputs[1], "MATH", "Value")
    if (
        sep
        and sep.mode == "RGB"
        and linked(combine.inputs[2], "SEPARATE_COLOR", "Blue") == sep
        and minus
        and minus.operation == "SUBTRACT"
        and not minus.inputs[0].is_linked
        and minus.inputs[0].default_value == 1
        and linked(minus.inputs[1], "SEPARATE_COLOR", "Green") == sep
    ):
        return linked(sep.inputs[0], "TEX_IMAGE", "Color")


def source_image(node, space, projection):
    if (
        node
        and node.image
        and node.image.source == "FILE"
        and node.image.depth in (8, 16, 24, 32, 48, 64, 96, 128)
        and node.image.colorspace_settings.name == space
        and node.image.alpha_mode != "PREMUL"
        and max(node.image.size) <= 4096
        and min(node.image.size) > 0
        and node.extension == "REPEAT"
        and node.interpolation == "Linear"
        and node.projection == projection
    ):
        return node.image


def exact_mix_color(socket):
    """Evaluate a Mix of literal RGB inputs without an 8-bit atlas round trip."""
    mix = linked(socket, "MIX", "Result")
    if not mix or mix.data_type != "RGBA" or mix.blend_type != "MIX":
        return
    enabled = [i for i in mix.inputs if i.enabled]
    if len(enabled) != 3 or enabled[0].is_linked:
        return
    f = enabled[0].default_value
    if not math.isfinite(f):
        return
    if mix.clamp_factor:
        f = min(max(f, 0.0), 1.0)
    rgb = []
    for i in enabled[1:]:
        if i.is_linked:
            node = linked(i, "RGB", "Color")
            if not node:
                return
            value = node.outputs[0].default_value
        else:
            value = i.default_value
        rgb.append(value[:3])
    result = [(1 - f) * a + f * b for a, b in zip(*rgb, strict=True)]
    if not all(map(math.isfinite, result)):
        return
    if mix.clamp_result:
        result = [min(max(x, 0.0), 1.0) for x in result]
    if min(result) >= 0 and max(result) <= 1:
        return result


def stage_direct_uv(out, rec, tiles, limit):
    """Keep byte-space bilinear filtering on a directly connected UV color.

    Procedural normal/roughness inputs can still use a separate baked chart.
    The caller checks tile ownership. Exclude remapped or shared UV domains.
    """
    if any(k in rec for k in (
        "object_box", "base_repeat", "uv_repeat", "overlay", "shadow_source",
        "principled_pair", "dielectric_pair", "height_field", "native_tiles",
        "displacement_bump", "alpha_gloss", "encoded_base", "emission_tile",
    )):
        return
    i = rec.get("base_tile")
    if i is None or "normal_tile" not in rec:
        return
    mat, node, index, field = tiles[i]
    n = mat.node_tree.nodes[node]
    if field != "Color" or n.type != "BSDF_PRINCIPLED" or n.inputs[index].name != "Base Color":
        return
    tex = linked(n.inputs[index], "TEX_IMAGE", "Color")
    im = source_image(tex, "sRGB", "FLAT")
    if not im or im.is_float or im.depth != 24 or not linked(tex.inputs["Vector"], "TEX_COORD", "UV"):
        return
    raw = image_bytes(im, limit)
    if raw is not None:
        native(out, rec, i, raw)
        rec["encoded_base"] = True
        tiles[i] = (mat, node, index, "Native")


def associated_rgba(data, linear):
    """Blender float buffers already associate RGB with alpha, byte ones don't."""
    x = np.clip(data, 0.0, 1.0)
    rgba = np.rint(255 * x).astype(np.uint8)
    if linear:
        rgba[..., :3] = srgb(x[..., :3])
    else:
        rgba[..., :3] = np.rint(255 * x[..., :3] * x[..., 3:4]).astype(np.uint8)
    return rgba


def stage_cutout(out, rec, tiles, limit):
    """A white transparent closure mixed with the same image's colored Glossy."""
    if not rec.get("glossy") or "base_tile" not in rec or rec.get("shadow_source"):
        return False
    i = rec["base_tile"]
    mat, node, index, field = tiles[i]
    tree = mat.node_tree
    root = tree.get_output_node("CYCLES")
    mix = root and linked(root.inputs["Surface"], "MIX_SHADER")
    if not mix or field != "Color":
        return False
    clear = linked(mix.inputs[1], "BSDF_TRANSPARENT")
    gloss = linked(mix.inputs[2], "BSDF_GLOSSY")
    tex = linked(mix.inputs[0], "TEX_IMAGE", "Alpha")
    if (
        not clear
        or not gloss
        or not tex
        or gloss.name != node
        or clear.inputs["Color"].is_linked
        or tuple(clear.inputs["Color"].default_value)[:3] != (1, 1, 1)
        or linked(gloss.inputs["Color"], "TEX_IMAGE", "Color") != tex
        or tex.inputs["Vector"].is_linked
        or gloss.inputs["Anisotropy"].is_linked
        or gloss.inputs["Anisotropy"].default_value != 0
        or gloss.distribution not in ("GGX", "BECKMANN")
    ):
        return False
    im = source_image(tex, "sRGB", "FLAT")
    if not im or im.alpha_mode != "STRAIGHT" or (limit and max(im.size) > limit):
        return False
    data = np.empty((im.size[1], im.size[0], 4), "f")
    im.pixels.foreach_get(data.ravel())
    native(out, rec, i, associated_rgba(data[::-1], im.is_float))
    tiles[i] = (mat, node, index, "Native")
    rec.update(encoded_base=not im.is_float, alpha_gloss=True)
    return True


def color_gain(socket):
    """Fold only a uniform value scale. Apply it after texture filtering in linear RGB."""
    node = linked(socket, "HUE_SAT", "Color")
    if not node:
        return None
    for key, expected in [("Hue", 0.5), ("Saturation", 1.0), ("Fac", 1.0)]:
        s = node.inputs[key]
        if s.is_linked or s.default_value != expected:
            return None
    value = node.inputs["Value"]
    if value.is_linked or not 0 <= value.default_value <= 10:
        return None
    return value.default_value, node.inputs["Color"]


def stage_pair(out, rec, tiles, limit):
    """Source texels for a common object BOX / repeated UV Principled layer."""
    if not (rec.get("dielectric_pair") or rec.get("principled_pair")) or rec.get("shadow_source"):
        return
    if "object_box" in rec:
        projection = "BOX"
    elif rec.get("uv_repeat"):
        projection = "FLAT"
    else:
        return
    cache = {}
    for slot, space in (
        ("base_tile", "sRGB"),
        ("roughness_tile", "Non-Color"),
        ("metallic_tile", "Non-Color"),
        ("normal_tile", "Non-Color"),
    ):
        if slot not in rec:
            continue
        i = rec[slot]
        mat, node, index, field = tiles[i]
        socket = mat.node_tree.nodes[node].inputs[index]
        if field not in ("Color", "Roughness", "Metallic", "Normal"):
            continue
        gain = 1.0
        if field == "Color" and (scaled := color_gain(socket)):
            gain, socket = scaled
        flip = field == "Normal" and inverted_y(socket)
        curve = field == "Color" and linked(socket, "CURVE_RGB", "Color")
        if curve:
            mapping = curve.mapping
            if (
                mapping.tone != "STANDARD"
                or curve.inputs[0].is_linked
                or curve.inputs[0].default_value != 1
                or tuple(mapping.black_level) != (0, 0, 0)
                or tuple(mapping.white_level) != (1, 1, 1)
            ):
                continue
            socket = curve.inputs["Color"]
        source = flip or linked(socket, "TEX_IMAGE", "Color")
        im = source_image(source, space, projection)
        if not im:
            continue
        raw = image_bytes(im, limit)
        if raw is None:
            continue
        if field == "Color":
            if curve:
                # Cycles applies the combined curve and then the RGB curves.
                # Tabulate byte inputs once instead of evaluating per pixel.
                mapping.initialize()
                rgb = np.arange(256, dtype=np.float64) / 255
                # Blender's float buffer is scene-linear, including 16-bit PNGs.
                lin = (
                    rgb
                    if im.is_float
                    else np.where(
                        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
                    )
                )
                for k in range(3):
                    lut = np.array(
                        [
                            mapping.evaluate(
                                mapping.curves[k],
                                mapping.evaluate(mapping.curves[3], x),
                            )
                            for x in lin
                        ]
                    )
                    if lut.min() < -1.0e-6 or lut.max() > 1.000001:
                        break
                    cache[k] = srgb(lut)
                if len(cache) != 3:
                    continue
                for k in range(3):
                    raw[:, :, k] = cache[k][raw[:, :, k]]
            elif im.is_float:
                raw = srgb(raw.astype("f") / 255)
            rec["encoded_base"] = not im.is_float
            if gain != 1.0:
                rec["base_color"] = [v * gain for v in rec["base_color"]]
        elif field == "Normal":
            if flip:
                raw[:, :, 1] = 255 - raw[:, :, 1]
            rec["data_normal"] = True
        else:
            # The renderer reads roughness from G and metalness from B.
            channel = 1 if field == "Roughness" else 2
            if not np.all(raw == raw[:, :, :1]):
                raw[:, :, channel] = np.rint(
                    raw @ np.array([0.2126, 0.7152, 0.0722], "f")
                ).astype(np.uint8)
            rec["data_" + field.lower()] = True
        native(out, rec, i, raw)
        tiles[i] = (mat, node, index, "Native")


def static_uv(socket):
    """Require unambiguous, view-independent UV inputs. Return source images."""
    pending = [socket]
    seen = set()
    images = set()
    while pending:
        s = pending.pop()
        if not s.is_linked:
            continue
        link = s.links[0]
        n = link.from_node
        if n.type == "TEX_COORD" and link.from_socket.name != "UV":
            return
        if n in seen:
            continue
        seen.add(n)
        if n.mute:
            return
        if n.type == "TEX_IMAGE":
            if (
                not n.image
                or n.projection != "FLAT"
                or n.extension != "REPEAT"
                or min(n.image.size) <= 0
            ):
                return
            images.add(n.image)
        elif n.type == "TEX_NOISE":
            if not n.inputs["Vector"].is_linked:
                return
        elif n.type not in {
            "MAPPING",
            "MATH",
            "MIX",
            "INVERT",
            "HUE_SAT",
            "CURVE_RGB",
            "TEX_COORD",
            "VALTORGB",
            "RGB",
            "VALUE",
            "REROUTE",
        }:
            return
        pending.extend(i for i in n.inputs if i.enabled and i.is_linked)
    return images


def generated_sheet(original, evaluated, center, radius):
    """Keep the original texture space only for intact planar layers.

    Blender may append a node modifier for legacy normal smoothing. Check
    each evaluated vertex instead of inferring topology from the name.
    """
    n = len(original)
    if (
        not n
        or len(evaluated) not in (n, 2 * n)
        or np.ptp(original[:, 2]) >= 1.0e-6
        or np.any(np.asarray(radius) <= 0)
    ):
        return
    layers = evaluated.reshape(-1, n, 3)
    if not np.allclose(layers[:, :, :2], original[:, :2], rtol=0, atol=1.0e-6):
        return
    if np.any(np.ptp(layers[:, :, 2], axis=1) >= 1.0e-6):
        return
    z = float(original[0, 2])
    if not np.any(np.abs(layers[:, 0, 2] - z) < 1.0e-6):
        return
    return (
        tuple(evaluated.min(0)),
        tuple(evaluated.max(0)),
        tuple(center),
        tuple(radius),
        z,
    )


def split_sheets(blocks, depth, sheet, pending):
    """Split contiguous material ranges without reordering any triangles.

    Side faces and failed charts retain the original material. Only rewrite
    a range's key after the corresponding map successfully bakes.
    """
    key, count = blocks.pop()
    assert depth.shape == (count, 3)
    current = object()
    for tri in depth:
        z = None
        if np.ptp(tri) < 1.0e-6:
            z = float(tri[0])
            if abs(z - sheet[-1]) < 1.0e-6:
                z = sheet[-1]
        if current != z:
            block = [key, 0]
            blocks.append(block)
            current = z
            if z is not None:
                pending.setdefault((key, (*sheet[:-1], z)), []).append(block)
        block[1] += 1


def plane_coords(plane):
    """Object and Generated coordinates as affine maps of a single layer."""
    lo, hi, center, radius, z = plane
    offset = np.array([*lo[:2], z], dtype=float)
    scale = np.array([*(np.subtract(hi, lo)[:2]), 0], dtype=float)
    diameter = 2 * np.asarray(radius, dtype=float)
    return (scale, offset), (scale / diameter, 0.5 + (offset - center) / diameter)


def link_plane(tree, plane):
    from materials import replace_output

    uv = tree.nodes.new("ShaderNodeTexCoord").outputs["UV"]
    coords = []
    for scale, offset in plane_coords(plane):
        apply = tree.nodes.new("ShaderNodeVectorMath")
        apply.operation = "MULTIPLY_ADD"
        tree.links.new(uv, apply.inputs[0])
        apply.inputs[1].default_value = tuple(scale)
        apply.inputs[2].default_value = tuple(offset)
        coords.append(apply.outputs[0])
    for n in list(tree.nodes):
        if n.type == "TEX_COORD":
            replace_output(tree, n.outputs["Object"], coords[0])
            replace_output(tree, n.outputs["Generated"], coords[1])
        if n.type == "TEX_NOISE" and not n.inputs["Vector"].is_linked:
            tree.links.new(coords[1], n.inputs["Vector"])


def chart(out, mat, base, bump, rough, width, height, plane=None, modulation=None):
    """Unlit linear EXR. Left panel is RGB. Right panel is (height, roughness, 0)."""
    import bpy
    import OpenEXR
    from materials import blank, destroy

    sc = blank("UV inputs")
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = max(2, height / width)
    sc.camera.location = (1, 0.5 * height / width, 2)
    sc.render.resolution_x = 2 * width
    sc.render.resolution_y = height
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"
    sc.render.image_settings.color_mode = "RGB"
    path = out / "surface-inputs.exr"
    sc.render.filepath = str(path)
    copies = []
    try:
        for x in (0, 1):
            material = mat.copy()
            copies.append(material)
            tree = material.node_tree
            if plane is not None:
                link_plane(tree, plane)
            for n in list(tree.nodes):
                if n.type == "OUTPUT_MATERIAL":
                    tree.nodes.remove(n)
            if x == 0 and modulation:
                # Keep only the multiplier. Unlink the two-image blend in
                # this temporary graph, leaving the mask and tint intact.
                mix = tree.nodes[modulation]
                a = [s for s in mix.inputs if s.enabled][1]
                tree.links.remove(a.links[0])
                a.default_value = (1, 1, 1, 1)
                source = next(s for s in mix.outputs if s.enabled)
            elif x == 0:
                source = tree.nodes[base[1]].inputs[base[2]].links[0].from_socket
            else:
                fields = tree.nodes.new("ShaderNodeCombineXYZ")
                tree.links.new(
                    tree.nodes[bump.name].inputs["Height"].links[0].from_socket,
                    fields.inputs[0],
                )
                if rough:
                    tree.links.new(
                        tree.nodes[rough[1]].inputs[rough[2]].links[0].from_socket,
                        fields.inputs[1],
                    )
                source = fields.outputs[0]
            emit = tree.nodes.new("ShaderNodeEmission")
            tree.links.new(source, emit.inputs["Color"])
            tree.links.new(
                emit.outputs[0], tree.nodes.new("ShaderNodeOutputMaterial").inputs[0]
            )
            mesh = bpy.data.meshes.new("chart")
            mesh.from_pydata(
                [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)]
            )
            layer = mesh.uv_layers.new(name="UVMap")
            for k, vertex in enumerate(mesh.vertices):
                layer.data[k].uv = vertex.co.xy
            mesh.materials.append(material)
            obj = bpy.data.objects.new("chart", mesh)
            sc.collection.objects.link(obj)
            obj.location = (x, 0, 0)
            obj.scale.y = height / width
        bpy.ops.render.render(scene=sc.name, write_still=True)
        with OpenEXR.File(str(path)) as exr:
            return exr.channels()["RGB"].pixels.copy()
    finally:
        destroy(sc)
        for m in copies:
            bpy.data.materials.remove(m)
        path.unlink(missing_ok=True)


def stage_plane(out, rec, tiles, limit, plane):
    """Sample a static gradient and procedural scalar field on a flat sheet."""
    if (
        "base_tile" not in rec
        or "roughness_tile" not in rec
        or any(
            k in rec
            for k in (
                "height_field",
                "noise_bump",
                "normal_tile",
                "overlay",
                "shadow_source",
                "uv_repeat",
            )
        )
    ):
        return
    j, k = rec["base_tile"], rec["roughness_tile"]
    base, rough = tiles[j], tiles[k]
    mat = base[0]
    tree = mat.node_tree
    allowed = {
        "OUTPUT_MATERIAL",
        "BSDF_PRINCIPLED",
        "MIX",
        "TEX_GRADIENT",
        "TEX_NOISE",
        "TEX_COORD",
        "BUMP",
        "MAPPING",
        "INVERT",
        "FRAME",
        "REROUTE",
    }
    if any(
        n.type not in allowed
        or n.mute
        or (
            n.type == "TEX_COORD"
            and (
                n.object
                or any(
                    p.is_linked and p.name not in {"Object", "Generated"}
                    for p in n.outputs
                )
            )
        )
        for n in tree.nodes
    ):
        return
    root = tree.get_output_node("CYCLES")
    bsdf = root and linked(root.inputs["Surface"], "BSDF_PRINCIPLED")
    if (
        not bsdf
        or bsdf.name != base[1]
        or rough[:2] != base[:2]
        or base[3] != "Color"
        or rough[3] != "Roughness"
    ):
        return
    bump = linked(bsdf.inputs["Normal"], "BUMP", "Normal")
    if (
        not bump
        or not bump.inputs["Height"].is_linked
        or getattr(bump, "use_object_space", False)
        or any(
            bump.inputs[key].is_linked
            for key in ("Normal", "Strength", "Distance", "Filter Width")
        )
        or bump.inputs["Filter Width"].default_value != 1
    ):
        return
    size = min(limit or 2048, 2048)
    if size < 64:
        return
    values = chart(out, mat, base, bump, rough, size, size, plane)
    rgb, height, r = values[:, :size], values[:, size:, 0], values[:, size:, 1]
    if not np.isfinite(values).all() or rgb.min() < -1.0e-5 or rgb.max() > 1.00001:
        return
    # Only gradients enter Bump. Keep signed or unbounded noise by changing
    # its origin and compensating the chart range in the derivative scale.
    span = float(np.ptp(height))
    if span < 1.0e-6:
        return
    d = span * bump.inputs["Distance"].default_value * (-1 if bump.invert else 1)
    strength = bump.inputs["Strength"].default_value
    # A single material can be shared by opposite sides and several meshes.
    # Keep the source and each layer's chart slots independent.
    j, k = len(tiles), len(tiles) + 1
    rec.update(base_tile=j, roughness_tile=k)
    tiles.extend((base, rough))
    i = len(tiles)
    h = (height - height.min()) / span
    np.save(out / f"field{i}.npy", pack(h, np.zeros_like(h)), allow_pickle=False)
    rec.update(
        normal_tile=i,
        normal_strength=1.0,
        height_field=[strength, d, 0.0, 2],
        data_roughness=True,
    )
    native(out, rec, j, srgb(rgb))
    native(
        out,
        rec,
        k,
        np.repeat(np.rint(r.clip(0, 1) * 255).astype(np.uint8)[:, :, None], 3, axis=2),
    )
    tiles[j], tiles[k] = (*base[:3], "Native"), (*rough[:3], "Native")
    tiles.append(tiles[j])
    return True


def texture_repeat(mapping):
    """Uniform texture-space scale, including Blender's inverse Texture mode."""
    if not mapping or mapping.vector_type not in {"POINT", "VECTOR", "TEXTURE"}:
        return
    if any(mapping.inputs[k].is_linked for k in ("Location", "Rotation", "Scale")):
        return
    if any(any(mapping.inputs[k].default_value) for k in ("Location", "Rotation")):
        return
    x, y, _ = mapping.inputs["Scale"].default_value
    if x != y or not math.isfinite(x) or x <= 0:
        return
    return 1 / x if mapping.vector_type == "TEXTURE" else x


def repeated_bump(out, rec, tiles, limit, base, bump, w, h, strength, distance):
    """Separate a high-frequency RGB mix shared by diffuse color and height.

    Both source images must be repeatable byte textures. The remaining
    UV graph is a component-wise multiplier. The color socket may add
    saturation after the multiply, while height uses the original RGB.
    """
    mat, node, index, _ = base
    bsdf = mat.node_tree.nodes[node]
    if bsdf.type != "BSDF_DIFFUSE" or any(
        k in rec for k in ("roughness_tile", "multiplier_tile", "metallic_tile", "base_repeat")
    ):
        return
    sat = linked(bsdf.inputs[index], "HUE_SAT", "Color")
    if not sat or any(sock.is_linked for sock in list(sat.inputs)[:4]):
        return
    hue, saturation, value, factor = (sock.default_value for sock in list(sat.inputs)[:4])
    if (hue, value, factor) != (0.5, 1.0, 1.0) or not 0 <= saturation <= 2:
        return
    product = linked(sat.inputs["Color"], "MIX", "Result")
    if (
        not product
        or product != linked(bump.inputs["Height"], "MIX", "Result")
        or product.data_type != "RGBA"
        or product.blend_type != "MULTIPLY"
    ):
        return
    sockets = [s for s in product.inputs if s.enabled]
    if len(sockets) != 3:
        return
    inputs = static_mix(sockets[1])
    if not inputs:
        return
    amount, left, right = inputs
    a, b = (linked(s, "TEX_IMAGE", "Color") for s in (left, right))
    if not a or not b or a.inputs["Vector"].is_linked:
        return
    if any(
        n.interpolation != "Linear"
        or n.image.source != "FILE"
        or n.image.is_float
        or n.image.colorspace_settings.name != "sRGB"
        or n.image.depth != 24
        for n in (a, b)
    ):
        return
    mapping = linked(b.inputs["Vector"], "MAPPING", "Vector")
    scale = texture_repeat(mapping)
    if not scale or not linked(mapping.inputs["Vector"], "TEX_COORD", "UV"):
        return
    if scale * max(b.image.size) <= max(w, h):
        return
    first, detail = image_bytes(a.image, limit), image_bytes(b.image, limit)
    if first is None or detail is None:
        return
    rgb = chart(out, mat, base, bump, None, w, h, modulation=product.name)[:, :w]
    if not np.isfinite(rgb).all() or rgb.min() < -1e-5 or rgb.max() > 1.00001:
        return
    i, j, k = rec["normal_tile"], rec["base_tile"], len(tiles)
    tiles.append((*base[:3], "Native"))
    rec.update(
        height_field=[strength, distance, scale, 4],
        encoded_base=True,
        detail_mix=dict(tile=k, factor=amount, saturation=saturation),
    )
    native(out, rec, i, np.rint(255 * np.clip(rgb, 0, 1)).astype(np.uint8))
    native(out, rec, j, first)
    native(out, rec, k, detail)
    for idx in (i, j):
        tiles[idx] = (*tiles[idx][:3], "Native")
    return True


def stage_bump(out, rec, tiles, limit):
    """Plain diffuse/gloss closures whose height input is a static UV graph."""
    if (
        "normal_tile" not in rec
        or "base_tile" not in rec
        or any(
            k in rec
            for k in (
                "shadow_source",
                "height_field",
                "displacement_bump",
                "overlay",
                "voronoi",
                "uv_repeat",
                "normal_repeat",
                "object_box",
                "ray_glass",
            )
        )
    ):
        return
    i, j = rec["normal_tile"], rec["base_tile"]
    mat, node, index, field = tiles[i]
    if field != "Bump" or tiles[j][3] != "Color":
        return
    bsdf = mat.node_tree.nodes[node]
    if bsdf.type not in {"BSDF_DIFFUSE", "BSDF_GLOSSY"} or any(
        n.type == "OUTPUT_MATERIAL"
        and n.is_active_output
        and n.inputs["Displacement"].is_linked
        for n in mat.node_tree.nodes
    ):
        return
    bump = linked(bsdf.inputs[index], "BUMP", "Normal")
    if (
        not bump
        or getattr(bump, "use_object_space", False)
        or any(
            bump.inputs[k].is_linked
            for k in ("Normal", "Strength", "Distance", "Filter Width")
        )
        or bump.inputs["Filter Width"].default_value != 1
    ):
        return
    strength = bump.inputs["Strength"].default_value
    distance = bump.inputs["Distance"].default_value * (-1 if bump.invert else 1)
    if not all(map(math.isfinite, (strength, distance))):
        return
    base = tiles[j]
    rough = tiles[rec["roughness_tile"]] if "roughness_tile" in rec else None
    inputs = [bump.inputs["Height"], mat.node_tree.nodes[base[1]].inputs[base[2]]]
    if rough:
        inputs.append(mat.node_tree.nodes[rough[1]].inputs[rough[2]])
    sources = [static_uv(s) for s in inputs]
    if not all(sources):
        return
    images = set.union(*sources)
    w, h = (max(im.size[k] for im in images) for k in (0, 1))
    if max(w, h) > min(limit or 2048, 2048) or min(w, h) < 32:
        return
    if repeated_bump(out, rec, tiles, limit, base, bump, w, h, strength, distance):
        return True
    chart_rgb = chart(out, mat, base, bump, rough, w, h)
    if (
        not np.isfinite(chart_rgb).all()
        or chart_rgb.min() < -1.0e-5
        or chart_rgb.max() > 1.00001
    ):
        return
    rgb = chart_rgb[:, :w]
    field = chart_rgb[:, w:, 0].clip(0, 1)
    np.save(
        out / f"field{i}.npy", pack(field, np.zeros_like(field)), allow_pickle=False
    )
    rec["height_field"] = [strength, distance, 0.0, 2]
    native(out, rec, j, srgb(rgb))
    # Keep direct image bytes encoded through bilinear interpolation.
    if linked(inputs[1], "TEX_IMAGE", "Color"):
        rec["encoded_base"] = True
    if rough:
        k = rec["roughness_tile"]
        raw = np.rint(chart_rgb[:, w:, 1].clip(0, 1) * 255).astype(np.uint8)
        native(out, rec, k, np.repeat(raw[:, :, None], 3, axis=2))
        rec["data_roughness"] = True
    for idx in (i, *rec["native_tiles"]):
        tiles[idx] = (*tiles[idx][:3], "Native")
    return True
