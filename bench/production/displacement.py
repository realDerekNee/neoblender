"""Displace the evaluated render mesh before writing geometry or building the BVH."""

import numpy as np
from node_graph import Unsupported, require


def image(n, uv, normals):
    im = n.image
    require(
        im and im.source in ("FILE", "GENERATED") and n.projection in ("FLAT", "BOX"),
        "displacement projection",
    )
    require(n.interpolation in ("Linear", "Closest"), "displacement filtering")
    w, h = im.size
    require(0 < w * h <= 4096**2, "missing or oversized displacement image")
    a = np.empty((h, w, 4), np.float32)
    im.pixels.foreach_get(a.ravel())

    def texel(x, y):
        if n.extension == "REPEAT":
            return a[y % h, x % w]
        require(n.extension in ("CLIP", "EXTEND"), "displacement wrap")
        v = a[y.clip(0, h - 1), x.clip(0, w - 1)]
        return v if n.extension == "EXTEND" else v * ((x >= 0) & (x < w) & (y >= 0) & (y < h))[:, None]

    def filtered(uv):
        xy = uv[:, :2] * [w, h]
        if n.interpolation == "Closest":
            v = texel(*np.floor(xy).astype(int).T)
        else:
            xy -= 0.5
            indices = np.floor(xy).astype(int)
            x, y = indices.T
            dx, dy = (j[:, None] for j in (xy - indices).T)
            v = (texel(x, y) * (1 - dx) + texel(x + 1, y) * dx) * (1 - dy) + (
                texel(x, y + 1) * (1 - dx) + texel(x + 1, y + 1) * dx
            ) * dy
        return v

    if n.projection == "FLAT":
        v = filtered(uv)
    else:
        # Object-space triplanar mapping. Blend at edge and corner regions
        # using the normalized absolute normal components, as in node_box_weights.
        x, y, z = uv.T
        nx, ny, nz = normals.T
        coords = [
            np.column_stack([np.where(nx < 0, 1 - y, y), z]),
            np.column_stack([np.where(ny > 0, 1 - x, x), z]),
            np.column_stack([np.where(nz > 0, 1 - y, y), x]),
        ]
        a3 = np.abs(normals)
        a3 /= np.maximum(a3.sum(axis=1, keepdims=True), 1.0e-12)
        blend = n.projection_blend
        limit = 0.5 * (1 + blend)
        weight = np.zeros_like(a3)
        active = np.ones(len(x), bool)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            use = active & (a3[:, i] > limit * (a3[:, i] + np.maximum(a3[:, j], a3[:, k])))
            weight[use, i] = 1
            active[use] = False
        if blend > 0:
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                use = active & (a3[:, k] < (1 - limit) * (a3[:, i] + a3[:, j]))
                value = (a3[use, i] / (a3[use, i] + a3[use, j]) + limit - 1) / blend
                weight[use, i] = np.clip(value, 0, 1)
                weight[use, j] = 1 - weight[use, i]
                active[use] = False
            weight[active] = ((2 - limit) * a3[active] + limit - 1) / (2 * limit - 1)
        else:
            weight[active, 0] = 1
        v = sum(filtered(co) * weight[:, i : i + 1] for i, co in enumerate(coords))
    rgb = v[:, :3]
    if not im.is_float and im.colorspace_settings.name == "sRGB":
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return rgb, v[:, 3:4]


def offsets(node, positions, normals, uv, matrix, lo, hi, attribute=None, scene=None):
    from mathutils import Euler

    npoints = len(positions)
    generated = np.divide(positions - lo, hi - lo, out=np.full_like(positions, 0.5), where=hi != lo)
    tex = np.column_stack([uv, np.zeros(npoints)])

    groups = []

    def eval_socket(socket, depth=0):
        value = evaluate(socket, depth)
        if socket.type in ("VALUE", "INT") and value.shape[1] > 1:
            src = socket.links[0].from_socket if socket.is_linked else socket
            if src.type == "VECTOR":
                return value[:, :3].mean(axis=1, keepdims=True)
            return value[:, :3] @ np.array([[0.2126], [0.7152], [0.0722]])
        if socket.type in ("RGBA", "VECTOR"):
            return np.broadcast_to(value[:, :3], (npoints, 3))
        return value

    def evaluate(socket, depth):
        require(depth < 48, "recursive displacement")
        if not socket.is_linked:
            return np.broadcast_to(
                np.atleast_1d(socket.default_value), (npoints, np.size(socket.default_value))
            )
        out = socket.links[0].from_socket
        n = out.node

        def get(key):
            return eval_socket(n.inputs[key], depth + 1)

        require(not n.mute, "muted displacement node")
        if n.type == "GROUP":
            require(n.node_tree and len(groups) < 8, "displacement group depth")
            end = next(
                (e for e in n.node_tree.nodes if e.type == "GROUP_OUTPUT" and e.is_active_output), None
            )
            require(end, "displacement group output")
            groups.append(n)
            try:
                return eval_socket(end.inputs[list(n.outputs).index(out)], depth + 1)
            finally:
                groups.pop()
        if n.type == "GROUP_INPUT" and groups:
            group = groups.pop()
            try:
                return eval_socket(group.inputs[list(n.outputs).index(out)], depth + 1)
            finally:
                groups.append(group)
        if n.type == "ATTRIBUTE" and n.attribute_type == "VIEW_LAYER":
            require(
                scene and n.attribute_name in ("frame_current", "render.fps") and out.type == "VALUE",
                "displacement view layer attribute",
            )
            value = scene.frame_current if n.attribute_name == "frame_current" else scene.render.fps
            return np.broadcast_to(np.float32(value), (npoints, 1))
        if n.type == "ATTRIBUTE":
            require(attribute and n.attribute_type == "GEOMETRY", "displacement attribute type")
            return attribute(n.attribute_name, out.name)
        if n.type == "INVERT":
            return get(1) + get(0) * (1 - 2 * get(1))
        if n.type == "BRIGHTCONTRAST":
            return np.maximum(0, get(0) * (1 + get(2)) + get(1) - 0.5 * get(2))
        if n.type == "GAMMA":
            a, g = get(0), get(1)
            return np.where(g == 0, 1, np.power(a, g, out=a.astype(float), where=a > 0))
        if n.type in ("MIX", "MIX_RGB"):
            if n.type == "MIX":
                require(
                    n.data_type in ("FLOAT", "RGBA", "VECTOR") and n.factor_mode == "UNIFORM",
                    "displacement mix type",
                )
            f, a, b = [get(i) for i, s in enumerate(n.inputs) if s.enabled]
            if n.type == "MIX_RGB" or n.clamp_factor:
                f = f.clip(0, 1)
            mode = n.blend_type if n.type == "MIX_RGB" or n.data_type == "RGBA" else "MIX"
            if mode == "OVERLAY":
                b = np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
            elif mode == "MULTIPLY":
                b = a * b
            elif mode != "MIX":
                raise Unsupported("displacement blend " + mode)
            mixed = a + f * (b - a)
            clamp = n.use_clamp if n.type == "MIX_RGB" else n.clamp_result
            return mixed.clip(0, 1) if clamp else mixed
        if n.type == "TEX_COORD":
            require(not n.object and out.name in ("Generated", "Object", "UV"), "displacement coordinates")
            return {"Generated": generated, "Object": positions, "UV": tex}[out.name]
        if n.type == "UVMAP" and not n.uv_map:
            return tex
        if n.type == "REROUTE":
            return get(0)
        if n.type == "VALUE":
            return np.full((npoints, 1), out.default_value)
        if n.type == "MAPPING":
            require(n.vector_type == "POINT" and not n.inputs[2].is_linked, "displacement mapping")
            return (get(0) * get(3)) @ np.array(Euler(n.inputs[2].default_value).to_matrix()).T + get(1)
        if n.type == "TEX_IMAGE":
            rgb, alpha = image(n, get(0) if n.inputs[0].is_linked else tex, normals)
            return alpha if out.name == "Alpha" else rgb
        if n.type == "TEX_NOISE":
            from displacement_noise import fbm

            require(
                n.noise_dimensions in ("3D", "4D")
                and n.noise_type == "FBM"
                and out.type == "VALUE"
                and all(
                    not n.inputs[k].is_linked for k in ("Detail", "Roughness", "Lacunarity", "Distortion")
                )
                and n.inputs["Distortion"].default_value == 0,
                "displacement noise requires undistorted 3D or 4D fBM Factor with fixed octaves",
            )
            coords = get("Vector") if n.inputs["Vector"].is_linked else generated
            if n.noise_dimensions == "4D":
                coords = np.column_stack((coords, get("W")))
            return fbm(
                np.float32(coords) * np.float32(get("Scale")),
                n.inputs["Detail"].default_value,
                n.inputs["Roughness"].default_value,
                n.inputs["Lacunarity"].default_value,
                n.normalize,
            )
        if n.type == "TEX_WAVE":
            require(
                n.wave_type == "BANDS"
                and n.bands_direction in "XYZ"
                and n.wave_profile == "SIN"
                and not np.any(get("Distortion")),
                "displacement wave",
            )
            p = get(0) if n.inputs[0].is_linked else generated
            a = "XYZ".index(n.bands_direction)
            phase = (p[:, a : a + 1] * get("Scale") + 1e-6) * 0.999999 * 20 + get("Phase Offset")
            return 0.5 - 0.5 * np.cos(phase)
        if n.type == "MATH":
            if n.operation == "DIVIDE":
                a, b = get(0), get(1)
                value = np.divide(a, b, out=np.zeros_like(a, dtype=np.float32), where=b != 0)
                return np.clip(value, 0, 1) if n.use_clamp else value
            operations = {
                "ADD": np.add,
                "SUBTRACT": np.subtract,
                "MULTIPLY": np.multiply,
                "MAXIMUM": np.maximum,
                "MINIMUM": np.minimum,
            }
            require(n.operation in operations, "displacement math " + n.operation)
            value = operations[n.operation](get(0), get(1))
            return np.clip(value, 0, 1) if n.use_clamp else value
        if n.type == "SEPXYZ":
            i = list(n.outputs).index(out)
            return get(0)[:, i : i + 1]
        raise Unsupported("displacement source " + n.type)

    require(node.type == "DISPLACEMENT" and not node.inputs["Normal"].is_linked, "displacement normal")
    h = eval_socket(node.inputs["Height"])
    if h.shape[1] > 1:
        h = h[:, :3] @ np.array([[0.2126], [0.7152], [0.0722]])
    height = (h - eval_socket(node.inputs["Midlevel"])) * eval_socket(node.inputs["Scale"])
    if node.space == "OBJECT":
        return (height * normals) @ matrix.T
    n = normals @ np.linalg.inv(matrix)
    return height * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def move(tris, indices, delta, keep_smooth=False):
    """Average incident offsets at UV seams. Preserve sharp and smooth normals."""
    size = int(indices.max()) + 1

    def weighted(vec):
        return np.stack(
            [np.bincount(indices.ravel(), v, minlength=size) for v in vec.reshape(-1, 3).T], axis=-1
        )

    def normal(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-15)

    def faces():
        a, b, c = tris[:, :, :3].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    dv = weighted(delta) / np.maximum(1, np.bincount(indices.ravel()))[:, None]
    require(np.isfinite(dv).all(), "non-finite displacement")
    old = faces()
    tris[:, :, :3] += dv[indices]
    new = faces()
    n = tris[:, :, 3:6]
    flat = np.max(np.abs(n - n[:, 0:1, :]), axis=(1, 2)) < 1.0e-5
    # Cycles accumulates unit faces. Area-weighted sums shift highlights
    # toward the long triangles on a steep displaced surface. BOTH starts
    # its smooth bump shading from the original vertex normals.
    smooth = n if keep_smooth else normal(weighted(np.repeat(normal(new)[:, None, :], 3, axis=1)))[indices]
    n[:] = np.where(flat[:, None, None], normal(new)[:, None, :], smooth)
    return dict(
        vertices=int((np.linalg.norm(dv, axis=1) > 1.0e-8).sum()),
        max_distance=float(np.linalg.norm(dv, axis=1).max()),
        changed_faces=int((np.linalg.norm(new - old, axis=1) > 1.0e-9).sum()),
    )


def apply(mat, local, selected, corners, normals, matrix, tris, mesh, data, scene=None):
    if not mat or getattr(mat, "displacement_method", "BUMP") == "BUMP" or not mat.node_tree:
        return
    socket = next(
        (
            n.inputs["Displacement"]
            for n in mat.node_tree.nodes
            if n.type == "OUTPUT_MATERIAL" and n.is_active_output and n.target in ("ALL", "CYCLES")
        ),
        None,
    )
    if not socket or not socket.is_linked:
        return
    indices = corners[selected]

    def attribute(name, channel):
        a = mesh.attributes.get(name)
        if not a:
            return np.zeros((indices.size, 1))
        require(
            a.domain in ("POINT", "CORNER")
            and a.data_type in ("FLOAT", "FLOAT_VECTOR", "FLOAT_COLOR", "BYTE_COLOR"),
            "displacement attribute " + name,
        )
        field, width = {"FLOAT": ("value", 1), "FLOAT_VECTOR": ("vector", 3)}.get(a.data_type, ("color", 4))
        v = data(a.data, field, width)[(indices if a.domain == "POINT" else selected).ravel()]
        if channel == "Alpha":
            return v[:, 3:] if width == 4 else np.ones((len(v), 1))
        if channel in ("Fac", "Factor"):
            return v[:, :3].mean(axis=1, keepdims=True)
        return v[:, :3]

    delta = offsets(
        socket.links[0].from_node,
        local[indices.ravel()],
        normals[selected.ravel()],
        tris[:, :, 6:].reshape(-1, 2),
        matrix[:3, :3],
        local.min(axis=0),
        local.max(axis=0),
        attribute,
        scene,
    )
    return move(tris, indices, delta, mat.displacement_method == "BOTH")
