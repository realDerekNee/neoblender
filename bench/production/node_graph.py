"""Lower a Blender surface DAG to typed, topologically ordered register operations.

The snapshot contains data only. No generated code and no camera-space bake.
Unrepresentable graphs go through the pre-existing audited fallback as a unit.
"""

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


class Compiler:
    def __init__(self, out, images):
        self.out, self.images = out, images
        self.ops, self.leaves = [], []
        self.emitted = {}
        self.seen, self.const = {}, {}
        self.attribute = None
        self.needs = set()
        self.groups = []
        self.issues = []
        self.meta = dict(base_color=[0.8] * 3, roughness=0.5, metallic=0.0, ior=1.5, alpha=1.0)
        self.lobes = 0
        self.zero = self.literal(0)
        self.one = self.literal(1)

    def emit(self, op, args=(), mode=0, rows=()):
        key = (op, mode, tuple(args), tuple(map(tuple, rows)))
        if key in self.emitted:
            return self.emitted[key]
        require(len(self.ops) < 64, "over 64 registers")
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

    def coord(self, name, shift=0):
        self.needs.add(name)
        names = "Generated Object UV Position Normal TrueNormal Incoming Backfacing Tangent Reflection Location Color Alpha Index Material Random ObjectNormal"
        return self.emit("coord", mode=enum(name, names) + 32 * shift)

    def image(self, n, uv, alpha):
        im = n.image
        require(im and im.source in ("FILE", "GENERATED"), "missing image or animated/UDIM texture")
        space = im.colorspace_settings.name
        require(space in ("sRGB", "Non-Color", "Linear Rec.709", "Raw"), "image space " + space)
        w, h = im.size
        require(0 < w * h <= 4096**2, "invalid image size")
        key = im.as_pointer()
        if key not in self.images:
            require(
                sum(count for _, count in self.images.values()) + ((w * h + 255) // 256) * 256 < 1 << 26,
                "image atlas exceeds 1 GiB",
            )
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
            rgba.astype("<f4", copy=False).tofile(self.out / f"node{index}.rgba")
            self.images[key] = index, ((w * h + 255) // 256) * 256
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
        return self.emit("image", [uv], flags, [[self.images[key][0], w, h, n.projection_blend]])

    def output(self, out, shift):
        n = out.node
        require(not n.mute, "muted node")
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
        if t == "UVMAP" and not n.uv_map:
            return self.coord("UV", shift)
        if t == "NEW_GEOMETRY":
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
            require(ramp.color_mode == "RGB", "non-RGB ramp")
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
                "MIX ADD MULTIPLY SUBTRACT SCREEN DIVIDE DIFFERENCE DARKEN LIGHTEN OVERLAY DODGE BURN LINEAR_LIGHT SOFT_LIGHT",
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
            require(not n.uv_map, "secondary tangent UV")
            if n.space == "TANGENT":
                self.needs.add("MikkTSpace")
            return self.emit("normal", [get("Color"), get("Strength")], enum(n.space, "TANGENT WORLD OBJECT"))
        if t == "BUMP":
            require(not shift, "nested bump")
            a = [self.input(n.inputs["Height"], axis) for axis in range(3)]
            return self.emit("bump", [*a, normal(), get("Strength"), get("Distance")], int(n.invert))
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
                require(n.noise_dimensions == "3D" and n.noise_type == "FBM", "non-3D fBM")
                return self.emit(
                    "noise",
                    [uv, scale, get("Detail"), get("Roughness"), get("Lacunarity"), get("Distortion")],
                    color + 2 * int(not n.normalize),
                )
            if t == "TEX_VORONOI":
                require(
                    n.voronoi_dimensions == "3D"
                    and n.feature in ("F1", "F2")
                    and n.distance == "EUCLIDEAN"
                    and not n.inputs["Detail"].is_linked
                    and not n.inputs["Detail"].default_value
                    and not n.normalize,
                    "unsupported Voronoi feature",
                )
                return self.emit(
                    "voronoi",
                    [uv, scale, get("Randomness")],
                    enum(out.name, "Distance Color Position") + 4 * int(n.feature == "F2"),
                )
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
                self.shader(socket.links[0].from_node, w, depth + 1)
            return
        kind = enum(
            t,
            "BSDF_PRINCIPLED BSDF_DIFFUSE BSDF_GLOSSY BSDF_GLASS BSDF_REFRACTION BSDF_TRANSLUCENT BSDF_TRANSPARENT EMISSION",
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
                n.distribution in ("GGX", "MULTI_GGX") or (kind == 4 and not used("Roughness")),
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
        elif kind < 6:
            self.lobes += 1
        require(self.lobes <= 8, "over eight scattering lobes")
        color = "Base Color" if kind == 0 else "Color"
        if kind in (3, 4) or used("Transmission Weight"):
            self.meta["transmission"] = 1.0
        if kind == 6 or (kind == 0 and (n.inputs["Alpha"].is_linked or fixed("Alpha") < 1)):
            self.meta["node_transparent"] = True
        if kind == 7 or used("Emission Strength"):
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
        self.leaves.append([kind, int(getattr(n, "distribution", None) == "MULTI_GGX"), args])

    def compile(self, n, mat):
        self.shader(n, self.one)
        disp = next(
            (
                o.inputs["Displacement"].links[0].from_node
                for o in mat.node_tree.nodes
                if o.type == "OUTPUT_MATERIAL" and o.is_active_output and o.inputs["Displacement"].is_linked
            ),
            None,
        )
        if disp:
            require(
                disp.type == "DISPLACEMENT"
                and not disp.inputs["Normal"].is_linked
                and not disp.inputs["Midlevel"].is_linked
                and not disp.inputs["Scale"].is_linked
                and mat.displacement_method in ("BUMP", "BOTH")
                and len(self.leaves) == 1,
                "unsupported material displacement",
            )
            args = self.leaves[0][2]
            heights = [self.input(disp.inputs["Height"], shift) for shift in range(3)]
            normal = args[2] if args[2] != self.zero else self.coord("Normal")
            args[2] = self.emit(
                "bump",
                [*heights, normal, self.one, self.input(disp.inputs["Scale"])],
                2 if disp.space == "OBJECT" else 0,
            )
            if mat.displacement_method == "BOTH":
                self.issues.append("displacement evaluated as bump only, no geometry change")
        if self.attribute and "MikkTSpace" in self.needs:
            self.issues.append("UV derivative tangent frame alongside named attribute")
        self.meta["node_graph"] = dict(
            version=2,
            ops=self.ops,
            leaves=self.leaves,
            attribute=self.attribute,
            needs=sorted(self.needs),
            limits=list(self.issues),
        )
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


def bind_instance(materials, key, o, mat, matrix, local, mesh, selected, corners, rand, out, data):
    """Bind object inputs after node compilation, preserving material sharing when possible."""
    desc = materials.table[key]
    graph = desc["node_graph"]

    # An unconnected tangent uses generated coordinates.
    inv = np.linalg.inv(matrix)[:3]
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
    tangent = "MikkTSpace" in graph["needs"] and not attr
    if "node_instance" in desc and (attr or tangent or desc["node_instance"] != rows):
        variant = f"{key} [node instance {len(materials.table)}]"
        materials.table[variant] = dict(desc)
        materials.audit[variant] = dict(materials.audit[key], approximations=list(graph.get("limits", [])))
        key = variant
        desc = materials.table[key]
    desc["node_instance"] = rows
    if tangent:
        desc.pop("node_attr", None)
        uv = next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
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
    elif attr:
        layer = mesh.attributes.get(attr)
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
    if attr or tangent:
        desc["node_attr"] = materials.attr_count
        materials.attr_count += 1
        values.astype("<f4", copy=False).tofile(out / f"attr{desc['node_attr']}.rgba")
    return key
