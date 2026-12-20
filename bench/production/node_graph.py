"""Lower a Blender surface DAG to typed, topologically ordered register operations.

The snapshot contains data only. No generated code and no camera-space bake.
Unrepresentable graphs go through the pre-existing audited fallback as a unit.
"""

import os
import shutil

import numpy as np


class Unsupported(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Unsupported(message)


def enum(value, names):
    options = names.split()
    require(value in options, "unsupported " + value)
    return options.index(value)


def vec(x):
    if isinstance(x, (float, int)):
        return [float(x)] * 4
    return [*map(float, x), *([1.0] * (4 - len(x)))]


# CIE 1931 2-degree samples at 5 nm intervals, transformed to linear Rec.709
# and normalized by Cycles' 2.52 scale. Source of XYZ data: Blender Foundation,
# intern/cycles/kernel/tables.h (Apache-2.0). Interpolate before clamping.
SPECTRUM = np.array(
    [
        [0.0005144, -0.0004313, 0.0027579],
        [0.0006908, -0.0005986, 0.0044456],
        [0.0013634, -0.0012095, 0.0085173],
        [0.0024894, -0.0021773, 0.0153387],
        [0.0047117, -0.0040827, 0.0287697],
        [0.0076659, -0.0066595, 0.0466963],
        [0.0141745, -0.0124179, 0.0878746],
        [0.0249893, -0.0220865, 0.1573082],
        [0.0426654, -0.0380701, 0.2734948],
        [0.0661924, -0.0600487, 0.4400894],
        [0.0838768, -0.0777115, 0.5866354],
        [0.091091, -0.08708, 0.6867965],
        [0.0882192, -0.0880336, 0.7387959],
        [0.0767912, -0.082309, 0.7531344],
        [0.0585645, -0.0718006, 0.7478026],
        [0.0355008, -0.0580868, 0.7348596],
        [0.0071221, -0.0396574, 0.701849],
        [-0.0244928, -0.0163666, 0.6406508],
        [-0.0589696, 0.0138214, 0.5371386],
        [-0.0920765, 0.0463505, 0.4311334],
        [-0.1226907, 0.0801146, 0.331938],
        [-0.1505897, 0.1138881, 0.2460904],
        [-0.1777567, 0.1502086, 0.1790334],
        [-0.2087303, 0.1926865, 0.1276089],
        [-0.244531, 0.2430577, 0.0880704],
        [-0.2873563, 0.3057918, 0.0561439],
        [-0.3261557, 0.3734895, 0.0258513],
        [-0.3556653, 0.443423, -0.0017371],
        [-0.367156, 0.5055012, -0.0232783],
        [-0.3542344, 0.5492863, -0.0377603],
        [-0.321332, 0.5787546, -0.0484312],
        [-0.2737358, 0.5947768, -0.0565871],
        [-0.2125091, 0.5988426, -0.0623097],
        [-0.138074, 0.591653, -0.0658036],
        [-0.0513404, 0.5741717, -0.0673382],
        [0.0474031, 0.5475741, -0.0672639],
        [0.1567668, 0.5121287, -0.0657948],
        [0.2748943, 0.4676296, -0.0631179],
        [0.3988678, 0.4156239, -0.0593679],
        [0.5246381, 0.3574479, -0.0547552],
        [0.6472498, 0.2952626, -0.0494919],
        [0.7601761, 0.2313184, -0.0438945],
        [0.8577442, 0.1688208, -0.038166],
        [0.9347347, 0.1108961, -0.0325089],
        [0.9808241, 0.0612071, -0.0272979],
        [0.9986783, 0.019795, -0.0225505],
        [0.9823606, -0.0111667, -0.0184604],
        [0.9375225, -0.0324821, -0.0149164],
        [0.8662279, -0.044989, -0.0118973],
        [0.7703991, -0.0500408, -0.0093557],
        [0.664415, -0.049807, -0.0072706],
        [0.5644615, -0.0468853, -0.0056035],
        [0.4692064, -0.041997, -0.0042786],
        [0.3796521, -0.0358914, -0.0032224],
        [0.2992837, -0.0293864, -0.0024032],
        [0.2314511, -0.0233714, -0.0017775],
        [0.1748355, -0.018014, -0.0012976],
        [0.1286455, -0.0134147, -0.0009348],
        [0.0928679, -0.0097942, -0.000661],
        [0.0676314, -0.0071912, -0.000474],
        [0.0498103, -0.005345, -0.000343],
        [0.0350472, -0.0037954, -0.000237],
        [0.024188, -0.0026266, -0.0001627],
        [0.0168403, -0.0018338, -0.0001126],
        [0.0121583, -0.0013325, -0.0000802],
        [0.0086468, -0.0009566, -0.0000559],
        [0.0061772, -0.0006675, -0.000042],
        [0.0043572, -0.0004603, -0.0000309],
        [0.0031191, -0.000371, -0.0000169],
        [0.0021448, -0.0002481, -0.0000125],
        [0.0014953, -0.0001663, -0.0000096],
        [0.0010419, -0.0000868, -0.0000103],
        [0.0007781, -0.0001204, -7e-7],
        [0.000521, -0.0000434, -0.0000052],
        [0.0003248, -0.0000409, -0.0000015],
        [0.0001962, -0.0000025, -0.0000037],
        [0.0001962, -0.0000025, -0.0000037],
        [0.0001286, -0.0000385, 0.0000022],
        [0.0001286, -0.0000385, 0.0000022],
        [0.0001286, -0.0000385, 0.0000022],
        [0, 0, 0],
    ]
)


def spectrum(black):
    from materials import blackbody

    if black:
        return [[*blackbody(t), 1] for t in np.linspace(800, 12000, 257)]
    wavelengths = np.linspace(0, 80, 257)
    xyz = np.stack([np.interp(wavelengths, np.arange(81), col) for col in SPECTRUM.T], axis=-1)
    return [[*v, 1.0] for v in xyz]


def ies_profile(n):
    require(n.mode == "INTERNAL" and n.ies, "only embedded IES profiles")
    lines = n.ies.as_string().replace(",", " ").splitlines()
    start = next((i + 1 for i, l in enumerate(lines) if l.strip().upper() == "TILT=NONE"), None)
    require(start, "IES tilt or missing header")
    try:
        fields = list(map(float, " ".join(lines[start:]).split()))
    except ValueError as exc:
        raise Unsupported("IES number") from exc
    require(len(fields) >= 13 and fields[4:6] == [1, 1], "IES requires rotational type C")
    count = int(fields[3])
    require(2 <= count <= 4096 and len(fields) >= 14 + 2 * count, "incomplete IES samples")
    angles = fields[13 : 13 + count]
    values = (
        np.array(fields[14 + count : 14 + count * 2]) * fields[2] * fields[10] * fields[11] * 0.0706650768394
    )
    require(np.all(np.diff(angles) > 0) and np.isfinite(values).all(), "non-monotonic IES angles")
    return [[v, v, v, 1] for v in np.interp(np.linspace(0, 180, 257), angles, values, left=0, right=0)]


class Compiler:
    def __init__(self, out, images):
        self.out, self.images = out, images
        self.ops, self.leaves = [], []
        self.emitted = {}
        self.seen, self.const = {}, {}
        self.attribute = None
        self.needs = set()
        self.groups = []
        self.uv_names = set()
        self.issues = []
        self.meta = dict(base_color=[0.8] * 3, roughness=0.5, metallic=0.0, ior=1.5, alpha=1.0)
        self.lobes = 0
        self.zero = self.literal(0)
        self.one = self.literal(1)

    def emit(self, op, args=(), mode=0, rows=()):
        # Fold arithmetic before register allocation and CSE. Keep the same
        # precision and zero-divisor behavior as node_math in the Metal VM.
        if op == "math" and (mode & 127) <= 3 and all(self.ops[i][0] == "constant" for i in args):
            a, b = (np.float32(self.ops[i][3][0][0]) for i in args[:2])
            with np.errstate(all="ignore"):
                v = (a + b, a - b, a * b, a / b if b else 0.0)[mode & 127]
            if np.isfinite(v):
                return self.literal(float(np.clip(v, 0, 1) if mode & 128 else v))
        key = (op, mode, tuple(args), tuple(map(tuple, rows)))
        if key in self.emitted:
            return self.emitted[key]
        require(len(self.ops) < 512, "over 512 node operations")
        self.emitted[key] = len(self.ops)
        self.ops.append([op, mode, list(args), list(rows)])
        return len(self.ops) - 1

    def literal(self, value):
        v = tuple(vec(value))
        if v not in self.const:
            self.const[v] = self.emit("constant", rows=[v])
        return self.const[v]

    def input(self, socket, shift=0):
        if not socket.is_linked:
            return self.literal(socket.default_value)
        out = socket.links[0].from_socket
        key = (out.as_pointer(), shift, tuple(x.as_pointer() for x in self.groups))
        if key not in self.seen:
            self.seen[key] = self.output(out, shift)
        i = self.seen[key]
        if socket.type == "VALUE" and out.type in ("VECTOR", "RGBA"):
            return self.emit("scalar", [i], int(out.type == "RGBA"))
        return i

    def bump_base(self, normal, shift=0):
        # An unconnected group Vector becomes (0,0,0,1). The fourth
        # component is padding, so comparing it with the scalar zero ID
        # loses the implicit smooth normal at a group boundary.
        op, _, _, rows = self.ops[normal]
        if op == "constant" and not any(rows[0][:3]):
            return self.coord("Normal", shift)
        return normal

    def coord(self, name, shift=0):
        self.needs.add(name)
        names = "Generated Object UV Position Normal TrueNormal Incoming Backfacing Tangent Reflection Location Color Alpha Index Material Random ObjectNormal ParticleRandom ParticleIndex"
        return self.emit("coord", mode=enum(name, names) + 32 * shift)

    def image(self, n, uv, alpha):
        im = n.image
        # Cycles renders an unassigned Image Texture as opaque magenta.
        # Preserve the other branches in a partially populated tile group.
        if im is None:
            if "unassigned Image Texture" not in self.issues:
                self.issues.append("unassigned Image Texture")
            return self.one if alpha else self.literal((1.0, 0.0, 1.0, 1.0))
        require(im.source in ("FILE", "GENERATED"), "animated/UDIM texture")
        # Legacy packed files can have an empty color-space name until the
        # image buffer is read. Query dimensions before inspecting metadata.
        w, h = im.size
        if im.source == "FILE" and w == h == 0 and not im.has_data:
            # An unresolved image is a constant in Cycles. Do not discard the
            # surrounding normal map, glass or other Add Shader branches.
            issue = f"missing Image Texture {im.name}"
            if issue not in self.issues:
                self.issues.append(issue)
            return self.one if alpha else self.literal((1.0, 0.0, 1.0, 1.0))
        space = im.colorspace_settings.name
        require(space in ("sRGB", "Non-Color", "Linear Rec.709", "Raw"), "image space " + space)
        # The VM stores width and height separately and computes the texel
        # index with integers. A 4097 x 4097 image is legal. Keep the atlas
        # limit below and bound Blender's temporary RGBA float allocation.
        require(0 < w <= 65536 and 0 < h <= 65536 and w * h <= 8192**2, "invalid image size")
        packed = not im.is_float and os.environ.get("NB_PACK_IMAGES", "0") == "1"
        pixels = w * h
        key = im.as_pointer(), packed
        if key not in self.images:
            capacity = 2 if os.environ.get("NB_LARGE_ATLAS") == "1" else 1
            budget = capacity * (1 << 26) - sum(length for _, length, _ in self.images.values())

            def check_rows(rows):
                padded = ((rows + 255) // 256) * 256
                require(padded < budget, f"image atlas exceeds {capacity} GiB")
                if shutil.disk_usage(self.out).free < rows * 16 + 450 * 1024 * 1024:
                    raise RuntimeError("insufficient space for material atlas")
                return padded

            # Reject impossible requests before pulling the Blender float buffer.
            check_rows((pixels + 15) // 16 if packed else pixels)
            rgba = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(rgba)
            rgba = rgba.reshape(-1, 4)
            # RNA exposes byte images as normalized file values, float images in scene space.
            rgb = rgba[:, :3]
            if im.alpha_mode == "NONE":
                rgba[:, 3] = 1.0
            if not im.is_float and space not in ("Non-Color", "Raw") and im.alpha_mode == "STRAIGHT":
                rgb[:] = np.rint(rgb * rgba[:, 3:] * 255.0) / 255.0
            require(np.isfinite(rgba).all(), "non-finite image")
            index = len(self.images)
            if packed:
                # Byte sources already live on the 1/255 lattice. Preserve
                # resolution, filtering order and straight-alpha semantics.
                raw = np.empty((pixels, 4), np.uint8)
                for start in range(0, pixels, 1 << 18):
                    stop = min(start + (1 << 18), pixels)
                    raw[start:stop] = np.rint(rgba[start:stop].clip(0, 1) * 255)
                # Decide from the exact bytes used by image8. Reconstruct
                # the full texel on the GPU before filtering, including
                # opaque alpha on an in-bounds lookup with CLIP wrapping.
                channels = 4
                if np.all(raw[:, 3] == 255):
                    channels = 3
                    if np.array_equal(raw[:, 0], raw[:, 1]) and np.array_equal(raw[:, 0], raw[:, 2]):
                        channels = 1
                op = {1: "gray8", 3: "rgb8", 4: "image8"}[channels]
                count = (pixels * channels + 15) // 16
                padded = check_rows(count)
                raw = raw[:, :channels]
            else:
                op = "image"
                count = pixels
                padded = check_rows(count)
                raw = rgba.astype("<f4", copy=False)
            with (self.out / f"node{index}.rgba").open("wb") as stream:
                for start in range(0, pixels, 1 << 18):
                    np.ascontiguousarray(raw[start : start + (1 << 18)]).tofile(stream)
                stream.write(bytes(count * 16 - raw.nbytes))
            self.images[key] = index, padded, op
        index, _, op = self.images[key]
        flags = enum(n.extension, "REPEAT EXTEND MIRROR CLIP")
        flags += 4 * enum(n.interpolation, "Linear Closest")
        flags += 8 * enum(n.projection, "FLAT BOX")
        flags += 16 * alpha
        flags += 32 * int(
            n.outputs["Alpha"].is_linked
            and im.alpha_mode not in ("NONE", "CHANNEL_PACKED")
            and space not in ("Non-Color", "Raw")
        )
        flags += 64 * int(space == "sRGB" and not im.is_float)
        return self.emit(op, [uv], flags, [[index, w, h, n.projection_blend]])

    def output(self, out, shift):
        n = out.node
        if n.mute:
            # Blender supplies a specific bypass per output. In particular a
            # muted Mix may use A, not the first enabled socket (Factor).
            links = [link.from_socket for link in n.internal_links if link.to_socket == out]
            require(
                len(links) == 1 and links[0].type == out.type and out.type in ("VALUE", "RGBA", "VECTOR"),
                "muted output without an unambiguous typed bypass",
            )
            return self.input(links[0], shift)
        t = n.type

        def get(k):
            return self.input(n.inputs[k], shift)

        def normal():
            return get("Normal") if n.inputs["Normal"].is_linked else self.coord("Normal", shift)

        if t in ("VALUE", "RGB"):
            return self.literal(out.default_value)
        if t == "BLACKBODY" and not n.inputs[0].is_linked:
            from materials import blackbody

            return self.literal(blackbody(n.inputs[0].default_value))
        if t in ("WAVELENGTH", "BLACKBODY"):
            return self.emit("spectrum", [get(0)], int(t == "BLACKBODY"), spectrum(t == "BLACKBODY"))
        if t == "BRIGHTCONTRAST":
            return self.emit("brightness", [get(i) for i in range(3)])
        if t == "GAMMA":
            return self.emit("gamma", [get(0), get(1)])
        if t == "MAP_RANGE":
            vector = n.data_type == "FLOAT_VECTOR"
            mode = enum(n.interpolation_type, "LINEAR STEPPED SMOOTHSTEP SMOOTHERSTEP")
            inputs = [get(i + (6 if vector else 0)) for i in range(6)]
            return self.emit("range", inputs, mode + 4 * int(n.clamp))
        if t == "CLAMP":
            return self.emit("clamp", [get(i) for i in range(3)], int(n.clamp_type == "RANGE"))
        if t == "CAMERA":
            return self.emit(
                "camera", mode=enum(out.name.replace(" ", ""), "ViewVector ViewZDepth ViewDistance")
            )
        if t == "LIGHT_FALLOFF":
            return self.emit("falloff", [get(0), get(1)], enum(out.name, "Quadratic Linear Constant"))
        if t == "LIGHT_PATH":
            return self.emit(
                "path",
                mode=enum(
                    out.name.replace(" ", ""),
                    "IsCameraRay IsShadowRay IsDiffuseRay IsGlossyRay IsSingularRay IsReflectionRay IsTransmissionRay IsVolumeScatterRay RayLength RayDepth DiffuseDepth GlossyDepth TransparentDepth TransmissionDepth PortalDepth",
                ),
            )
        if t == "TANGENT":
            if n.direction_type == "UV_MAP":
                self.needs.add("MikkTSpace")
                if n.uv_map:
                    self.uv_names.add(n.uv_map)
                return self.emit("tangent")
            return self.emit("tangent", mode=1 + enum(n.axis, "X Y Z"))
        if t == "WIREFRAME":
            return self.emit("wire", [get(0)], int(n.use_pixel_size))
        if t in ("AMBIENT_OCCLUSION", "BEVEL"):
            require(not any(op[0] == "occlusion" for op in self.ops), "multiple geometric queries")
            bevel = t == "BEVEL"
            mode = 2
            if not bevel:
                require(1 <= n.samples <= 128, "invalid AO samples")
                # Old graphs omit the upper bits and retain one probe.
                mode = int(out.name == "AO") | (int(n.inside) << 2) | (int(n.only_local) << 3)
                mode |= (n.samples - 1) << 4
            return self.emit(
                "occlusion",
                [
                    get("Radius" if bevel else "Distance"),
                    normal(),
                    self.literal(n.samples) if bevel else get("Color"),
                ],
                mode,
            )
        if t == "TEX_GABOR":
            uv = get(0) if n.inputs[0].is_linked else self.coord("Generated", shift)
            direction = next(i for i, a in enumerate(n.inputs) if a.enabled and a.name == "Orientation")
            return self.emit(
                "gabor",
                [uv, get("Scale"), get("Frequency"), get("Anisotropy"), get(direction)],
                enum(out.name, "Value Phase Intensity") + 4 * int(n.gabor_type == "3D"),
            )
        if t == "TEX_IES":
            return self.emit(
                "ies",
                [get(0) if n.inputs[0].is_linked else self.coord("Incoming", shift), get("Strength")],
                rows=ies_profile(n),
            )
        if t == "CURVE_RGB":
            # Preserve the mapping, including the combined curve, as a compact
            # uniformly spaced LUT. The hit shader interpolates in scene linear.
            m = n.mapping
            m.initialize()
            require(m.tone == "STANDARD", "filmlike RGB curves")
            rows = []
            for i in range(257):
                x = m.evaluate(m.curves[3], i / 256.0)
                rows.append([*[m.evaluate(m.curves[k], x) for k in range(3)], 1.0])
            self.issues.append("RGB curve LUT over [0,1]")
            return self.emit("curves", [get(0), get(1)], rows=rows)
        if t == "HUE_SAT":
            return self.emit("hue_sat", [get(i) for i in range(5)])
        if t == "INVERT":
            rgb = get(1)
            inv = self.emit("vector", [self.one, rgb, self.zero, self.zero], 1)
            return self.emit("mix", [get(0), rgb, inv], 0)
        if t == "GROUP":
            require(len(self.groups) < 8 and n.node_tree, "unsupported group")
            end = next(
                (e for e in n.node_tree.nodes if e.type == "GROUP_OUTPUT" and e.is_active_output), None
            )
            require(end, "group output missing")
            self.groups.append(n)
            try:
                return self.input(end.inputs[list(n.outputs).index(out)], shift)
            finally:
                self.groups.pop()
        if t == "GROUP_INPUT" and self.groups:
            group = self.groups.pop()
            try:
                return self.input(group.inputs[list(n.outputs).index(out)], shift)
            finally:
                self.groups.append(group)
        if t == "REROUTE":
            return get(0)
        if t == "TEX_COORD":
            require(not n.object and not n.from_instancer, "external texture space")
            return self.coord("ObjectNormal" if out.name == "Normal" else out.name, shift)
        if t == "VERTEX_COLOR":
            name = n.layer_name or "__ACTIVE_COLOR__"
            require(self.attribute in (None, name), "multiple attributes")
            self.attribute = name
            return self.emit("attribute", mode=3 if out.name == "Alpha" else 0)
        if t == "UVMAP":
            require(not n.from_instancer, "instancer UV")
            if n.uv_map:
                self.uv_names.add(n.uv_map)
            return self.coord("UV", shift)
        if t == "PARTICLE_INFO" and out.name in ("Random", "Index"):
            return self.coord("Particle" + out.name)
        if t == "NEW_GEOMETRY":
            if out.name.replace(" ", "") == "RandomPerIsland":
                require(self.attribute in (None, "__ISLAND__"), "multiple attributes")
                self.attribute = "__ISLAND__"
                return self.emit("attribute", mode=5)
            if out.name == "Pointiness":
                # Keep it distinct from a named Fac until all uses of the
                # attribute alpha channel are known, including nested groups.
                self.issues.append("pointiness welds exactly coincident vertices")
                return self.emit("pointiness")
            return self.coord(out.name.replace(" ", ""), shift)
        if t == "OBJECT_INFO":
            if out.name == "Random":
                self.issues.append("random uses depsgraph instance ID")
            return self.coord(
                {"Object Index": "Index", "Material Index": "Material"}.get(out.name, out.name), shift
            )
        if t == "ATTRIBUTE":
            require(
                n.attribute_type == "GEOMETRY" and self.attribute in (None, n.attribute_name),
                "multiple attributes or non-geometry domain",
            )
            require(bool(n.attribute_name), "empty attribute name")
            self.attribute = n.attribute_name
            return self.emit("attribute", mode=enum(out.name, "Color Vector Fac Alpha Factor"))
        if t == "MAPPING":
            return self.emit(
                "mapping", [get(i) for i in range(4)], enum(n.vector_type, "POINT TEXTURE VECTOR NORMAL")
            )
        if t == "VALTORGB":
            ramp = n.color_ramp
            if ramp.color_mode != "RGB" or ramp.interpolation in ("B_SPLINE", "CARDINAL"):
                # Cycles samples interpolating spline ramps as a table.
                # The Fac input is scalar, so each lookup uses the same abscissa.
                rows = [list(ramp.evaluate(i / 256.0)) for i in range(257)]
                if out.name == "Alpha":
                    rows = [[r[3]] * 4 for r in rows]
                self.issues.append("ColorRamp 257-sample LUT " + ramp.interpolation + " " + ramp.color_mode)
                return self.emit("curves", [self.one, get(0)], rows=rows)
            mode = enum(ramp.interpolation, "LINEAR CONSTANT EASE")
            rows = []
            for e in ramp.elements:
                rows.extend(([e.position, 0, 0, 0], list(e.color)))
            return self.emit("ramp", [get(0)], mode + 4 * int(out.name == "Alpha"), rows)
        if t == "MATH":
            mode = enum(
                n.operation,
                "ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD POWER LOGARITHM SQRT INVERSE_SQRT ABSOLUTE EXPONENT MINIMUM MAXIMUM LESS_THAN GREATER_THAN SIGN COMPARE ROUND FLOOR CEIL TRUNC FRACT MODULO FLOORED_MODULO SNAP WRAP PINGPONG SINE COSINE TANGENT ARCSINE ARCCOSINE ARCTANGENT ARCTAN2 SINH COSH TANH RADIANS DEGREES SMOOTH_MIN SMOOTH_MAX",
            )
            return self.emit("math", [get(i) for i in range(3)], mode + 128 * int(n.use_clamp))
        if t == "VECT_MATH":
            mode = enum(
                n.operation,
                "ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD CROSS_PRODUCT PROJECT REFLECT DOT_PRODUCT DISTANCE LENGTH SCALE NORMALIZE ABSOLUTE MINIMUM MAXIMUM FLOOR CEIL FRACTION MODULO SNAP SINE COSINE TANGENT WRAP FACEFORWARD REFRACT",
            )
            return self.emit("vector", [get(i) for i in range(4)], mode)
        if t in ("MIX_RGB", "MIX"):
            if t == "MIX":
                require(
                    n.data_type in ("FLOAT", "RGBA", "VECTOR") and n.factor_mode == "UNIFORM",
                    "nonuniform mix",
                )
            sockets = [self.input(s, shift) for s in n.inputs if s.enabled]
            mode = enum(
                n.blend_type,
                "MIX ADD MULTIPLY SUBTRACT SCREEN DIVIDE DIFFERENCE DARKEN LIGHTEN OVERLAY DODGE BURN LINEAR_LIGHT SOFT_LIGHT VALUE COLOR HUE SATURATION",
            )
            mode += 32 * int(t == "MIX_RGB" or n.clamp_factor)
            mode += 64 * int(n.use_clamp if t == "MIX_RGB" else n.clamp_result)
            return self.emit("mix", sockets, mode)
        if t in ("SEPXYZ", "SEPARATE_COLOR", "COMBXYZ", "COMBINE_COLOR"):
            require(getattr(n, "mode", "RGB") == "RGB", "non-RGB separate/combine")
            if t.startswith("COM"):
                return self.emit("combine", [get(i) for i in range(3)])
            return self.emit("channel", [get(0)], list(n.outputs).index(out))
        if t == "FRESNEL":
            return self.emit("fresnel", [get(0), normal()])
        if t == "LAYER_WEIGHT":
            return self.emit("fresnel", [get(0), normal()], 1 + int(out.name == "Facing"))
        if t == "NORMAL_MAP":
            if n.uv_map:
                self.uv_names.add(n.uv_map)
            if n.space == "TANGENT":
                self.needs.add("MikkTSpace")
            return self.emit("normal", [get("Color"), get("Strength")], enum(n.space, "TANGENT WORLD OBJECT"))
        if t == "BUMP":
            require(not shift, "nested bump")
            a = [self.input(n.inputs["Height"], axis) for axis in range(3)]
            return self.emit("bump", [*a, self.bump_base(normal()), get("Strength"), get("Distance")], int(n.invert))
        if t.startswith("TEX_"):
            uv = (
                get("Vector")
                if n.inputs["Vector"].is_linked
                else self.coord("UV" if t == "TEX_IMAGE" else "Generated", shift)
            )
            if t == "TEX_IMAGE":
                return self.image(n, uv, int(out.name == "Alpha"))
            if t == "TEX_GRADIENT":
                return self.emit(
                    "gradient",
                    [uv],
                    enum(
                        n.gradient_type, "LINEAR QUADRATIC EASING DIAGONAL RADIAL QUADRATIC_SPHERE SPHERICAL"
                    ),
                )
            color = int(out.name == "Color")
            if t == "TEX_WHITE_NOISE":
                require(n.noise_dimensions == "3D", "white noise dimension")
                return self.emit("white", [uv], color)
            scale = get("Scale")
            if t == "TEX_CHECKER":
                return self.emit("checker", [uv, scale, get(1), get(2)], color)
            if t == "TEX_NOISE":
                require(n.noise_dimensions == "3D", "non-3D noise")
                require(n.noise_type in ("FBM", "HETERO_TERRAIN"), "unsupported noise type")
                args = [uv, scale, get("Detail"), get("Roughness"), get("Lacunarity"), get("Distortion")]
                if n.noise_type == "HETERO_TERRAIN":
                    return self.emit("hetero_terrain", [*args, get("Offset")], color)
                return self.emit("noise", args, color + 2 * int(not n.normalize))
            if t == "TEX_VORONOI":
                require(
                    n.voronoi_dimensions == "3D"
                    and n.feature in ("F1", "F2", "SMOOTH_F1")
                    and n.distance == "EUCLIDEAN"
                    and not n.inputs["Detail"].is_linked
                    and not n.inputs["Detail"].default_value
                    and not n.normalize,
                    "unsupported Voronoi feature",
                )
                channel = enum(out.name, "Distance Color Position")
                args = [uv, scale, get("Randomness")]
                if n.feature == "SMOOTH_F1":
                    return self.emit("voronoi_smooth", [*args, get("Smoothness")], channel)
                return self.emit("voronoi", args, channel + 4 * int(n.feature == "F2"))
            if t == "TEX_WAVE":
                direction = (
                    enum(n.bands_direction, "X Y Z DIAGONAL")
                    if n.wave_type == "BANDS"
                    else 4 + enum(n.rings_direction, "X Y Z SPHERICAL")
                )
                return self.emit(
                    "wave",
                    [
                        uv,
                        scale,
                        *[
                            get(k)
                            for k in (
                                "Distortion",
                                "Detail",
                                "Detail Scale",
                                "Detail Roughness",
                                "Phase Offset",
                            )
                        ],
                    ],
                    direction + 8 * enum(n.wave_profile, "SIN SAW TRI"),
                )
            if t == "TEX_MAGIC":
                return self.emit("magic", [uv, scale, get("Distortion")], n.turbulence_depth + 16 * color)
            if t == "TEX_BRICK":
                return self.emit(
                    "brick",
                    [uv, *[get(i) for i in range(1, 10)]],
                    color,
                    [[n.offset, n.offset_frequency, n.squash, n.squash_frequency]],
                )
        raise Unsupported(t + "." + out.name)

    def shader_link(self, socket, weight, depth):
        require(depth < 24 and socket.is_linked, "missing shader link")
        out = socket.links[0].from_socket
        n = out.node
        if n.type == "REROUTE":
            return self.shader_link(n.inputs[0], weight, depth + 1)
        if n.type == "GROUP":
            require(n.node_tree and len(self.groups) < 8, "recursive shader group")
            target = next(
                (x for x in n.node_tree.nodes if x.type == "GROUP_OUTPUT" and x.is_active_output), None
            )
            require(target, "missing shader group output")
            self.groups.append(n)
            try:
                return self.shader_link(target.inputs[list(n.outputs).index(out)], weight, depth + 1)
            finally:
                self.groups.pop()
        if n.type == "GROUP_INPUT" and self.groups:
            group = self.groups.pop()
            try:
                return self.shader_link(group.inputs[list(n.outputs).index(out)], weight, depth + 1)
            finally:
                self.groups.append(group)
        return self.shader(n, weight, depth)

    def shader(self, n, weight, depth=0):
        require(n and not n.mute and depth < 16, "empty, muted or recursive shader")
        t = n.type
        if t in ("ADD_SHADER", "MIX_SHADER"):
            weights = [weight, weight]
            if t == "MIX_SHADER":
                f = self.input(n.inputs[0])
                weights = [self.emit("weight", [weight, f], i) for i in (0, 1)]
            for socket, w in zip(list(n.inputs)[-2:], weights):
                require(socket.is_linked, "missing shader branch")
                self.shader_link(socket, w, depth + 1)
            return
        if t == "SUBSURFACE_SCATTERING" and n.falloff == "BURLEY":
            # Keep the other Add/Mix closures. Use the local limit of the
            # normalized profile until standalone spatial diffusion is available.
            require(len(self.leaves) < 8 and self.lobes < 8, "excess diffuse lobes")
            args = [self.zero] * 28
            args[0] = weight
            args[1] = self.input(n.inputs["Color"])
            if n.inputs["Normal"].is_linked:
                args[2] = self.input(n.inputs["Normal"])
            args[4] = self.literal(1.5)
            args[7] = self.one
            self.leaves.append([1, 0, args])
            self.lobes += 1
            self.issues.append("standalone Burley uses the local diffuse limit")
            return
        kind = enum(
            t,
            "BSDF_PRINCIPLED BSDF_DIFFUSE BSDF_GLOSSY BSDF_GLASS BSDF_REFRACTION BSDF_TRANSLUCENT BSDF_TRANSPARENT EMISSION BSDF_SHEEN BSDF_TOON HOLDOUT VOLUME_ABSORPTION VOLUME_SCATTER PRINCIPLED_VOLUME",
        )
        require(len(self.leaves) < 8, "over eight closure leaves")

        def val(key, default=0.0):
            s = n.inputs.get(key)
            return (
                self.input(s)
                if s and (s.is_linked or key not in ("Tangent", "Normal", "Coat Normal"))
                else self.literal(default)
            )

        def fixed(key, default=0.0):
            s = n.inputs.get(key)
            return s.default_value if s and not s.is_linked else default

        def used(k):
            s = n.inputs.get(k)
            return s and (s.is_linked or s.default_value != 0)

        if kind in (0, 2, 3, 4):
            require(
                n.distribution in ("GGX", "MULTI_GGX")
                or (kind in (2, 3, 4) and n.distribution == "BECKMANN"),
                "non-GGX microfacet",
            )
        scatter, settings = self.zero, self.zero
        if kind == 0:
            require(not n.inputs["Thin Wall"].is_linked, "linked thin wall toggle")
            thin = bool(fixed("Thin Wall"))
            if used("Subsurface Weight") or thin:
                require(thin or not depth, "mixed subsurface")
                method = n.subsurface_method
                mode = 4 if thin else 1 + enum(method, "RANDOM_WALK_LEGACY RANDOM_WALK RANDOM_WALK_SKIN")
                scatter = self.emit(
                    "scatter", [val("Subsurface Radius"), val("Subsurface Scale"), val("Subsurface Weight")]
                )
                settings = self.emit(
                    "combine", [self.literal(mode), val("Subsurface Anisotropy"), val("Subsurface IOR", 1.4)]
                )
                if thin:
                    self.lobes += int(used("Transmission Weight")) + int(used("Subsurface Weight"))
                else:
                    # Compatibility hints only. V2 evaluates the actual sockets per hit.
                    self.meta.update(
                        subsurface_weight=max(0.0001, fixed("Subsurface Weight", 1.0)),
                        subsurface_radius=[
                            max(1.0e-6, v * fixed("Subsurface Scale", 1.0))
                            for v in fixed("Subsurface Radius", [1.0] * 3)
                        ],
                        refract_entry=True,
                    )
                    if used("Subsurface Anisotropy") and mode != 2:
                        self.issues.append("legacy coefficient fit uses isotropic albedo")
            self.lobes += 2 + sum(
                bool(used(k)) for k in ("Coat Weight", "Sheen Weight", "Metallic", "Transmission Weight")
            )
        elif kind < 6 or kind in (8, 9):
            self.lobes += 1
        require(self.lobes <= 8, "over eight scattering lobes")
        color = "Base Color" if kind == 0 else "Color"
        if kind in (3, 4) or used("Transmission Weight"):
            self.meta["transmission"] = 1.0
        if kind == 6 or (kind == 0 and (n.inputs["Alpha"].is_linked or fixed("Alpha") < 1)):
            self.meta["node_transparent"] = True
        if kind == 7 or (kind == 0 and used("Emission Strength")):
            # Positive sampling proxy only. Actual radiance is evaluated at the sampled point.
            self.meta.update(
                emission=list(fixed("Color" if kind == 7 else "Emission Color", [1] * 3))[:3],
                emission_strength=max(0.001, fixed("Strength" if kind == 7 else "Emission Strength", 1)),
            )
        args = [
            weight,
            val(color),
            val("Normal"),
            val("Roughness"),
            val("IOR", 1.5),
            val("Metallic"),
            val("Transmission Weight"),
            val("Alpha", 1),
            val("Coat Weight"),
            val("Coat Roughness"),
            val("Coat IOR", 1.5),
            val("Coat Tint", 1),
            val("Coat Normal"),
            val("Sheen Weight"),
            val("Sheen Roughness"),
            val("Sheen Tint", 1),
            val("Specular IOR Level", 0.5),
            val("Specular Tint", 1),
            val("Anisotropy" if kind == 2 else "Anisotropic"),
            val("Rotation" if kind == 2 else "Anisotropic Rotation"),
            val("Tangent"),
            val("Thin Film Thickness"),
            val("Thin Film IOR", 1.33),
            val("Emission Color"),
            val("Strength" if kind == 7 else "Emission Strength"),
            val("Diffuse Roughness"),
            scatter,
            settings,
        ]
        multi = int(getattr(n, "distribution", None) == "MULTI_GGX")
        if kind in (2, 3, 4) and n.distribution == "BECKMANN":
            # Keep the distribution even at zero roughness. Cycles can
            # broaden it after a diffuse bounce via Filter Glossy.
            multi = 2
        if kind == 9:
            args[3:5] = [val("Size"), val("Smooth")]
            multi = int(n.component == "GLOSSY")
        if kind == 8:
            multi = enum(getattr(n, "distribution", "MICROFIBER"), "MICROFIBER ASHIKHMIN")
        if kind >= 11:
            require(not depth and not used("Blackbody Intensity"), "mixed volume or blackbody volume")
            require(not any(i.is_linked for i in n.inputs), "heterogeneous volume")
            if kind == 13:
                require(
                    not fixed("Density Attribute", "") and not fixed("Color Attribute", ""),
                    "volume grid attribute",
                )
            args[3:6] = [val("Density"), val("Anisotropy"), val("Absorption Color")]
            self.meta["node_transparent"] = True
        self.leaves.append([kind, multi, args])

    def lower_fixed(self):
        """Match just the lossless fixed Principled subset, including nested groups."""
        if len(self.leaves) != 1 or self.leaves[0][:2] != [0, 1] or self.issues:
            return None
        if any(op[0] != "constant" for op in self.ops):
            return None
        a = [self.ops[i][3][0] for i in self.leaves[0][2]]
        if any(a[i][0] != expected for i, expected in {0: 1, 7: 1, 10: 1.5, 16: 0.5}.items()):
            return None
        if any(tuple(a[i][:3]) != (1.0, 1.0, 1.0) for i in (11, 17)):
            return None
        if any(any(a[i][:3]) for i in (2, 12, 13, 18, 20, 21, 24, 25, 26, 27)):
            return None
        if any(not (0 <= a[i][0] <= 1) for i in (3, 5, 6, 8, 9)) or a[4][0] < 1:
            return None
        return dict(
            base_color=list(a[1][:3]),
            roughness=a[3][0],
            metallic=a[5][0],
            ior=a[4][0],
            alpha=1.0,
            transmission=a[6][0],
            clearcoat=a[8][0],
            clearcoat_roughness=a[9][0],
        )

    def check_pressure(self):
        """Mirror the reader's live register limit before exporting a long program."""
        count = len(self.ops)
        if count <= 64:
            return
        last = list(range(count))
        # Unspecified operands read the zero register. Query operands are
        # consumed again after node_eval, just like the closure parameters.
        last[0] = count
        for i, (op, _, args, _) in enumerate(self.ops):
            for reg in args:
                last[reg] = max(last[reg], count if op == "occlusion" else i)
        for _, _, args in self.leaves:
            for reg in args:
                last[reg] = count
        changes = [0] * (count + 2)
        for i, end in enumerate(last):
            changes[i] += 1
            changes[end + 1] -= 1
        require(max(np.cumsum(changes)) <= 64, "over 64 live registers")

    def stabilize_wave_phases(self):
        # The exporter interns literal zero and one. Crossing either value
        # would remove a Wave phase register and change the Metal program.
        # Restore a buffer-backed literal just before its use. Larger graphs
        # use the interpreter, and must keep their existing register budget.
        if len(self.ops) >= 40:
            return
        split = {i for i, (op, _, args, _) in enumerate(self.ops)
                 if op == "wave" and args[6] in (self.zero, self.one)}
        if not split or len(self.ops) + len(split) > 40:
            return
        ops, registers = [], []
        for i, (op, mode, args, rows) in enumerate(self.ops):
            inputs = [registers[k] for k in args]
            if i in split:
                inputs[6] = len(ops)
                ops.append(["constant", 1, [], self.ops[args[6]][3]])
            registers.append(len(ops))
            ops.append([op, mode, inputs, rows])
        self.ops = ops
        self.leaves = [[kind, mode, [registers[k] for k in args]] for kind, mode, args in self.leaves]

    def lower_pointiness(self):
        """Use a spare corner channel only when it has no other reader."""
        probe = next((op for op in self.ops if op[0] == "pointiness"), None)
        if probe is None:
            return False
        packed = self.attribute is not None
        if packed:
            require(
                self.attribute not in ("__ISLAND__", "__POINTINESS__")
                and not any(op[0] == "attribute" and op[1] == 3 for op in self.ops),
                "no spare attribute channel for pointiness",
            )
        else:
            self.attribute = "__POINTINESS__"
        probe[:2] = ["attribute", 3 if packed else 2]
        return packed

    def compile(self, n, mat):
        # A failed traversal can have already written images. They have
        # no consumer and must not count against the next material's atlas
        # budget. The serial exporter assigns consecutive IDs in dict order.
        checkpoint = len(self.images)
        try:
            return self._compile(n, mat)
        except Unsupported:
            while len(self.images) > checkpoint:
                _, (index, _, _) = self.images.popitem()
                (self.out / f"node{index}.rgba").unlink(missing_ok=True)
            raise

    def _compile(self, n, mat):
        output = next(
            (
                o
                for o in mat.node_tree.nodes
                if o.type == "OUTPUT_MATERIAL"
                and o.is_active_output
                and o.target in ("ALL", "CYCLES")
                and any(s.is_linked and s.links[0].from_node == n for s in o.inputs[:2])
            ),
            None,
        )
        require(output, "missing active material output")
        require(not (output.inputs[0].is_linked and output.inputs[1].is_linked), "mixed volume and surface")
        self.shader_link(output.inputs[0] if output.inputs[0].is_linked else output.inputs[1], self.one, 0)
        if output.inputs[1].is_linked:
            require(len(self.leaves) == 1, "mixed volume")
            kind, _, args = self.leaves[0]
            if kind == 7:
                # The same Emission closure connected to Volume radiates
                # along the segment, not on the boundary. Keep camera-ray
                # modulation, e.g. the fog in the official barbershop file.
                require(
                    all(
                        code in ("constant", "math", "scalar") or (code == "path" and mode == 0)
                        for code, mode, _, _ in self.ops
                    ),
                    "nonuniform volume emission",
                )
                self.leaves[0][0] = 13
                args[23] = args[1]
                args[1] = args[3] = args[4] = args[5] = self.zero
                self.meta.pop("emission", None)
                self.meta.pop("emission_strength", None)
                self.meta["node_transparent"] = True
            else:
                require(kind >= 11, "surface shader on volume socket")
        disp = next(
            (
                o.inputs["Displacement"].links[0].from_node
                for o in mat.node_tree.nodes
                if o.type == "OUTPUT_MATERIAL" and o.is_active_output and o.inputs["Displacement"].is_linked
            ),
            None,
        )
        if not disp:
            fixed = self.lower_fixed()
            if fixed is not None:
                return fixed
        if disp and mat.displacement_method != "DISPLACEMENT":
            require(
                disp.type == "DISPLACEMENT"
                and not disp.inputs["Normal"].is_linked
                and not disp.inputs["Midlevel"].is_linked
                and not disp.inputs["Scale"].is_linked
                and mat.displacement_method in ("BUMP", "BOTH")
                and all(kind < 11 for kind, _, _ in self.leaves),
                "unsupported material displacement",
            )
            # The material-output bump belongs to the surface as a whole.
            # Share height probes across all closures in a Mix/Add tree.
            # BOTH still displaces actual vertices in displacement.py.
            heights = [self.input(disp.inputs["Height"], shift) for shift in range(3)]
            scale = self.input(disp.inputs["Scale"])
            for kind, _, args in self.leaves:
                if kind in (6, 7):
                    continue
                normal = self.bump_base(args[2])
                args[2] = self.emit(
                    "bump",
                    [*heights, normal, self.one, scale],
                    2 if disp.space == "OBJECT" else 0,
                )
        self.check_pressure()
        packed_pointiness = self.lower_pointiness()
        # Cycles generates ORCO on the undisplaced surface. Evaluating it
        # from the displaced hit position makes textures slide on animation.
        original_coordinates = bool(disp and mat.displacement_method != "BUMP" and "Generated" in self.needs)
        if original_coordinates:
            require(not self.attribute, "generated coordinates and attribute after displacement")
            for op in self.ops:
                if op[0] == "coord" and op[1] % 32 == 0:
                    if op[1] != 0:
                        self.issues.append("displaced coordinate derivatives use the local tangent frame")
                    else:
                        op[0:2] = ["attribute", 1]
            if "MikkTSpace" in self.needs:
                self.issues.append("UV derivative tangent frame alongside original coordinates")
        if self.attribute and "MikkTSpace" in self.needs:
            self.issues.append("UV derivative tangent frame alongside named attribute")
        require(len(self.uv_names) <= 1, "multiple named UV sets")
        # This metadata is the sampling proxy only. Camera/BSDF hits
        # always evaluate the original graph, even for unsampled emission.
        sampling = getattr(getattr(mat, "cycles", None), "emission_sampling", None)
        if "emission" in self.meta:
            estimate = max(self.meta["emission"]) * self.meta["emission_strength"]
            if sampling == "NONE" or (sampling == "AUTO" and estimate <= 0.5):
                self.meta.pop("emission")
                self.meta.pop("emission_strength")
        self.stabilize_wave_phases()
        self.meta["node_graph"] = dict(
            uv_name=next(iter(self.uv_names), ""),
            version=2,
            ops=self.ops,
            leaves=self.leaves,
            attribute=self.attribute,
            original_coordinates=original_coordinates,
            needs=sorted(self.needs),
            limits=list(self.issues),
        )
        if packed_pointiness:
            self.meta["node_graph"]["pointiness_in_alpha"] = True
        if not getattr(getattr(mat, "cycles", None), "use_bump_map_correction", True):
            self.meta["node_graph"]["bump_map_correction"] = False
        return self.meta


def fixed_surface(n):
    """Leave ordinary constant Principled inputs on the original path."""
    if n.type != "BSDF_PRINCIPLED" or any(s.is_linked for s in n.inputs) or n.distribution != "MULTI_GGX":
        return False
    if n.inputs["Alpha"].default_value < 1 or n.inputs["Emission Strength"].default_value > 0:
        return False
    for name in (
        "Anisotropic",
        "Thin Film Thickness",
        "Sheen Weight",
        "Subsurface Weight",
        "Diffuse Roughness",
        "Thin Wall",
    ):
        if n.inputs.get(name) and n.inputs[name].default_value:
            return False
    return (
        n.inputs["Coat IOR"].default_value == 1.5
        and n.inputs["Specular IOR Level"].default_value == 0.5
        and all(
            min(n.inputs[k].default_value[:3]) == max(n.inputs[k].default_value[:3]) == 1
            for k in ("Coat Tint", "Specular Tint")
        )
    )


def island_roots(count, edges):
    """Match the ordered union-by-rank forest in Cycles blender/mesh.cpp.

    The identity of the representative matters. Unordered traversals or
    welding coincident vertices change the value on an entire mesh island.
    """
    parents = list(range(count))
    ranks = bytearray(count)

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for x, y in edges:
        a, b = root(int(x)), root(int(y))
        if a == b:
            continue
        if ranks[a] < ranks[b]:
            a, b = b, a
        parents[b] = a
        if ranks[a] == ranks[b]:
            ranks[a] += 1
    return np.fromiter((root(i) for i in range(count)), dtype=np.int32, count=count)


def pointiness(points, normals, edges):
    """Cycles mesh pointiness, evaluated on a welded one-ring per vertex."""

    def normalized(x):
        return x / np.maximum(1.0e-15, np.linalg.norm(x, axis=1, keepdims=True))

    vertices, index = np.unique(points, axis=0, return_inverse=True)
    index = index.ravel()
    n = len(vertices)
    a, b = np.unique(np.sort(index[edges], axis=1), axis=0).T
    mask = a != b
    a, b = a[mask], b[mask]

    def accum(ids, values):
        return np.stack([np.bincount(ids, c, minlength=n) for c in values.T], axis=1)

    axis = normalized(accum(index, normals))
    direction = normalized(vertices[b] - vertices[a])
    degree = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    mean = (accum(a, direction) - accum(b, direction)) / np.maximum(1, degree[:, None])
    angle = np.arccos(np.clip(np.sum(axis * mean, axis=1), -1.0, 1.0)) / np.pi
    angle[degree == 0] = 0.0
    blurred = (angle + np.bincount(a, angle[b], minlength=n) + np.bincount(b, angle[a], minlength=n)) / (
        1 + degree
    )
    return blurred[index]


def strand_offsets(hair, read):
    # Empty evaluated Curves can expose an offset sentinel of length one
    # while RNA foreach_get expects a buffer of length zero.
    count = len(hair.curves)
    if not count:
        return None
    if len(hair.curve_offset_data) != count + 1:
        raise ValueError(f"{hair.name}: inconsistent evaluated curve count")
    offsets = read(hair.curve_offset_data, "value", 1, np.int32).ravel()
    if offsets[0] != 0 or offsets[-1] != len(hair.points):
        raise ValueError(f"{hair.name}: inconsistent evaluated curve offsets")
    return offsets


def corner_uv(layer, count, data):
    if layer is None:
        return None
    # MeshUVLoopLayer.data can be empty on evaluated geometry. Read the
    # corner-domain float2 attribute first and never broadcast a short array.
    vectors = getattr(layer, "uv", None)
    if vectors is not None and len(vectors) == count:
        return data(vectors, "vector", 2)
    if len(getattr(layer, "data", ())) == count:
        return data(layer.data, "uv", 2)
    return None


def generated_bounds(obj, local, data):
    """Recover the undeformed texture space of a displaced planar mesh."""
    bounds = local.min(axis=0), local.max(axis=0)
    if obj.type != "MESH":
        return bounds
    mods = [m for m in obj.modifiers if m.show_render]
    if not mods or mods[-1].type != "DISPLACE" or any(m.type != "SUBSURF" for m in mods[:-1]):
        return bounds
    src = obj.original.data
    if not src.use_auto_texspace or src.texco_mesh or src.shape_keys or not len(src.vertices):
        return bounds
    coords = data(src.vertices, "co", 3)
    low, high = coords.min(axis=0), coords.max(axis=0)
    flat = np.flatnonzero(low == high)
    if len(flat) != 1:
        return bounds
    mod = mods[-1]
    if mod.direction != "NORMAL" and not (
        mod.direction == "XYZ"[flat[0]] and mod.space == "LOCAL"
    ):
        return bounds
    # Subdivision stays in the source plane. A displacement perpendicular
    # to it leaves both in-plane coordinates unchanged. A zero span encodes
    # 0.5 in node_coordinate, even at the displaced vertices.
    return low, high


def bind_instance(materials, key, o, mat, matrix, local, mesh, selected, corners, rand, out, data):
    """Bind object inputs after node compilation, preserving material sharing when possible."""
    desc = materials.table[key]
    graph = desc["node_graph"]

    # A particle index travels with geometry, not the shader table. Reuse
    # the program for simple ramps without any transform-dependent sockets.
    if "node_instance" in desc and not graph["attribute"] and not graph.get("original_coordinates"):
        needs = set(graph["needs"])
        if (
            needs & {"ParticleRandom", "ParticleIndex"}
            and needs <= {"ParticleRandom", "ParticleIndex", "UV", "Normal", "Backfacing", "Incoming"}
            and all(
                op[0] in ("constant", "coord", "ramp", "weight", "scalar", "math", "mix", "hue_sat")
                for op in graph["ops"]
            )
        ):
            return key

    # An unconnected tangent uses generated coordinates.
    inv = np.linalg.inv(matrix)[:3]
    if "Generated" in graph["needs"]:
        lo, hi = generated_bounds(o, local, data)
    else:
        lo, hi = local.min(axis=0), local.max(axis=0)
    scale = np.divide(1.0, hi - lo, out=np.zeros(3), where=hi != lo)
    rows = [
        *inv.tolist(),
        [*lo.tolist(), 0],
        [*scale.tolist(), 0],
        list(o.color),
        [*matrix[:3, 3].tolist(), o.pass_index],
        [mat.pass_index, rand, 0, 0],
        *matrix[:3, :3].T.tolist(),
    ]
    rows = [[*r, 0.0] if len(r) == 3 else r for r in rows]
    attr = graph["attribute"]
    original = graph.get("original_coordinates", False)
    tangent = "MikkTSpace" in graph["needs"] and not (attr or original)
    if "node_instance" in desc and (attr or original or tangent or desc["node_instance"] != rows):
        variant = f"{key} [node instance {len(materials.table)}]"
        materials.table[variant] = dict(desc)
        materials.audit[variant] = dict(materials.audit[key], approximations=list(graph.get("limits", [])))
        key = variant
        desc = materials.table[key]
    desc["node_instance"] = rows
    if original:
        orco = (local[corners[selected]] - lo) * scale + np.where(hi == lo, 0.5, 0.0)
        values = np.concatenate((orco, np.ones((*selected.shape, 1))), axis=-1)
    elif tangent:
        desc.pop("node_attr", None)
        uv = (
            mesh.uv_layers.get(graph["uv_name"])
            if graph["uv_name"]
            else next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
        )
        try:
            if not uv:
                raise RuntimeError("no UV")
            mesh.calc_tangents(uvmap=uv.name)
            xyz = data(mesh.loops, "tangent", 3)[selected]
            sign = data(mesh.loops, "bitangent_sign", 1)[selected]
            values = np.concatenate([xyz, sign], axis=-1)
            rows[10][3] = 1.0
        except RuntimeError:
            materials.audit[key]["approximations"].append(
                "no render UV, geometric tangent frame"
                if not uv
                else "mesh tangents unavailable, UV derivative frame"
            )
            return key
    elif attr == "__ISLAND__":
        require(len(local) <= 1 << 24, "mesh island vertex index exceeds exact float range")
        ids = island_roots(len(local), data(mesh.edges, "vertices", 2, np.int32))
        values = np.zeros((*selected.shape, 4), np.float32)
        values[:, :, 0] = ids[corners[selected]]
    elif attr == "__POINTINESS__":
        q = pointiness(local, data(mesh.vertices, "normal", 3), data(mesh.edges, "vertices", 2, np.int32))
        values = np.ones((*selected.shape, 4), np.float32)
        values[:, :, :3] = q[corners[selected], None]
    elif attr:
        layer = (
            mesh.color_attributes.active_color if attr == "__ACTIVE_COLOR__" else mesh.attributes.get(attr)
        )
        if (
            layer
            and layer.domain in ("POINT", "CORNER")
            and layer.data_type in ("FLOAT_COLOR", "BYTE_COLOR", "FLOAT", "FLOAT_VECTOR")
        ):
            field, width = {"FLOAT": ("value", 1), "FLOAT_VECTOR": ("vector", 3)}.get(
                layer.data_type, ("color", 4)
            )
            values = data(layer.data, field, width)[
                corners[selected] if layer.domain == "POINT" else selected
            ]
            if width == 1:
                values = np.repeat(values, 3, axis=-1)
            if width != 4:
                values = np.concatenate([values, np.ones((*values.shape[:2], 1), np.float32)], axis=-1)
        else:
            values = np.zeros((*selected.shape, 4), np.float32)
            materials.audit[key]["approximations"].append("missing or unsupported attribute " + attr)
    if graph.get("pointiness_in_alpha"):
        q = pointiness(local, data(mesh.vertices, "normal", 3), data(mesh.edges, "vertices", 2, np.int32))
        values[:, :, 3] = q[corners[selected]]
    if attr or tangent or original:
        desc["node_attr"] = materials.attr_count
        materials.attr_count += 1
        values.astype("<f4", copy=False).tofile(out / f"attr{desc['node_attr']}.rgba")
    return key
