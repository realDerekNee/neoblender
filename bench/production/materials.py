"""Translate active Cycles closures. Evaluate connected appearance inputs on unlit UV tiles.
No camera-space shading, irradiance, shadow or beauty pass enters this conversion.
"""

import math
import time

import bpy
from config import out


def source(sock):
    return sock.links[0].from_node if sock and sock.is_linked else None


def active(tree, kind):
    if tree:
        outputs = [n for n in tree.nodes if n.type == kind and n.is_active_output]
        for n in sorted(outputs, key=lambda x: x.target != "CYCLES"):
            if n.target in ("ALL", "CYCLES"):
                return source(n.inputs[0])


def value(n, key, default):
    socket = n.inputs.get(key)
    return default if socket is None or socket.is_linked else float(socket.default_value)


def descendants(n):
    seen = set()
    stack = [n] if n else []
    while stack:
        a = stack.pop()
        if a not in seen:
            seen.add(a)
            yield a
            stack.extend(source(i) for i in a.inputs if i.is_linked and i.enabled)


def tiled_uv_scale(tree, socket=None):
    """Factor out one uniform UV repeat shared by the material or one input."""
    from height_fields import linked

    if socket:
        nodes = set(descendants(source(socket)))
    else:
        nodes = set()
        for output in tree.nodes:
            if output.type == "OUTPUT_MATERIAL" and output.is_active_output:
                nodes.update(descendants(output))
    maps = [n for n in nodes if n.type == "MAPPING"]
    images = [n for n in nodes if n.type == "TEX_IMAGE"]
    if len(maps) != 1 or not images:
        return
    mapping = maps[0]
    vector = mapping.inputs["Vector"]
    uv = source(vector)
    if (
        not uv
        or uv.type != "TEX_COORD"
        or vector.links[0].from_socket.name != "UV"
        or mapping.vector_type not in {"POINT", "VECTOR"}
        or any(mapping.inputs[k].is_linked for k in ("Location", "Rotation", "Scale"))
        or any(any(mapping.inputs[k].default_value) for k in ("Location", "Rotation"))
        or any(
            n.type in {"GROUP", "UVMAP", "ATTRIBUTE", "NEW_GEOMETRY"}
            or (n.type.startswith("TEX_") and n.type not in {"TEX_IMAGE", "TEX_COORD"})
            for n in nodes
        )
        or any(
            link.to_node != mapping and (socket is None or link.to_node in nodes)
            for n in nodes
            if n.type == "TEX_COORD"
            for o in n.outputs
            for link in o.links
        )
        or any(
            link.to_node not in images
            and link.to_node.type != "REROUTE"
            and (socket is None or link.to_node in nodes)
            for n in nodes
            if n.type in {"MAPPING", "REROUTE"}
            for link in n.outputs[0].links
        )
        or any(
            linked(n.inputs["Vector"], "MAPPING", "Vector") != mapping
            or n.extension != "REPEAT"
            or n.projection != "FLAT"
            for n in images
        )
    ):
        return
    x, y, _ = mapping.inputs["Scale"].default_value
    if x == y and 2 <= x <= 64 and x == int(x):
        return int(x)


def voronoi_bump(n):
    """Recognize an F1 height field driving both Principled roughness inputs."""
    bump = source(n.inputs.get("Normal"))
    if (
        not bump
        or bump.type != "BUMP"
        or n.inputs["Coat Normal"].is_linked
        or bump.inputs["Normal"].is_linked
        or getattr(bump, "use_object_space", False)
    ):
        return
    tex = source(bump.inputs["Height"])
    if (
        not tex
        or tex.type != "TEX_VORONOI"
        or tex.feature != "F1"
        or tex.voronoi_dimensions != "3D"
        or tex.distance != "EUCLIDEAN"
        or tex.normalize
        or value(tex, "Detail", None) != 0
        or value(tex, "Randomness", None) != 1
        or bump.inputs["Height"].links[0].from_socket.name != "Distance"
    ):
        return
    coord = source(tex.inputs["Vector"])
    if (
        not coord
        or coord.type != "TEX_COORD"
        or coord.object
        or tex.inputs["Vector"].links[0].from_socket.name != "Object"
    ):
        return

    def linear(socket):
        # Only lower an affine function of this exact Distance output.
        if not socket.is_linked:
            v = socket.default_value
            if socket.type == "RGBA":
                if max(v[:3]) - min(v[:3]) > 1e-6:
                    return
                v = v[0]
            return 0.0, float(v)
        link = socket.links[0]
        node = link.from_node
        if node == tex and link.from_socket.name == "Distance":
            return 1.0, 0.0
        if node.type == "MATH" and node.operation == "ADD" and not node.use_clamp:
            a, b = map(linear, node.inputs[:2])
            if a and b:
                return a[0] + b[0], a[1] + b[1]
        if (
            node.type == "MIX"
            and node.data_type == "RGBA"
            and node.blend_type == "MIX"
            and not node.clamp_result
        ):
            fac, x, y = [i for i in node.inputs if i.enabled]
            if fac.is_linked:
                return
            f = fac.default_value
            if node.clamp_factor:
                f = min(1.0, max(0.0, f))
            a, b = linear(x), linear(y)
            if a and b:
                return tuple((1 - f) * u + f * v for u, v in zip(a, b, strict=True))

    rough = linear(n.inputs["Roughness"])
    coat = linear(n.inputs["Coat Roughness"])
    params = [value(tex, "Scale", None), value(bump, "Strength", None), value(bump, "Distance", None)]
    if not rough or not coat or None in params or not rough[0] or not coat[0]:
        return
    if bump.invert:
        params[2] *= -1
    blend, gain = layer_fresnel(n) or (0.0, 0.0)
    return [params + [blend], [*rough, *coat], [gain, 0.0, 0.0, 0.0]]


def layer_fresnel(n):
    """Recognize Layer Weight/Fresnel multiplied by a positive scalar."""
    spec = source(n.inputs.get("Specular IOR Level"))
    if spec and spec.type == "MATH" and spec.operation == "MULTIPLY" and not spec.use_clamp:
        layer = source(spec.inputs[0])
        if (
            layer
            and layer.type == "LAYER_WEIGHT"
            and not layer.inputs["Normal"].is_linked
            and spec.inputs[0].links[0].from_socket.name == "Fresnel"
            and not spec.inputs[1].is_linked
            and not layer.inputs["Blend"].is_linked
        ):
            blend, gain = layer.inputs["Blend"].default_value, spec.inputs[1].default_value
            if 0.0 <= blend < 1.0 and gain > 0 and math.isfinite(gain):
                return [blend, gain]


def principled_pair(root):
    """Static mix of a textured material and a Fresnel-driven Principled shader."""
    if root.type != "MIX_SHADER" or root.inputs[0].is_linked:
        return
    a, b = (source(i) for i in list(root.inputs)[1:3])
    if not (a and b and a.type == b.type == "BSDF_PRINCIPLED"):
        return
    if any(
        n.distribution != "MULTI_GGX"
        or any(value(n, k, None) != 0 for k in ("Transmission Weight", "Subsurface Weight"))
        or value(n, "Alpha", None) != 1
        or n.inputs["Emission Color"].is_linked
        or any(color(n.inputs["Emission Color"]))
        for n in (a, b)
    ):
        return
    metal = value(b, "Metallic", None)
    if (
        metal is None
        or not 0 <= metal <= 1
        or (not metal and value(a, "Metallic", None) != 0)
        or value(a, "Sheen Weight", None) != 0
        or (value(b, "Sheen Weight", 0) and value(b, "Coat Weight", 0))
        or value(a, "Coat Weight", None) != 0
        or value(a, "Specular IOR Level", None) != 0.5
        or value(a, "IOR", None) is None
        or value(a, "IOR", None) != value(b, "IOR", None)
        or any(i.is_linked and i.name != "Specular IOR Level" for i in b.inputs)
        or value(b, "Coat IOR", None) != 1.5
        or min(color(b.inputs["Coat Tint"])) != 1
    ):
        return
    layer = layer_fresnel(b)
    if layer:
        return [
            *color(b.inputs["Base Color"]),
            float(root.inputs[0].default_value),
            *layer,
            value(b, "Roughness", 0.5),
            value(b, "Coat Weight", 0),
            value(b, "Coat Roughness", 0.03),
            *color(b.inputs["Sheen Tint"]),
            value(b, "Sheen Weight", 0),
            value(b, "Sheen Roughness", 0.5),
            metal,
        ]


def object_box(nodes):
    """Only fold a shared, static object-space mapping into the mesh."""
    images = [n for n in nodes if n.type == "TEX_IMAGE"]
    if not images or any(
        n.type in ("ATTRIBUTE", "UVMAP", "GROUP", "NEW_GEOMETRY")
        or n.type.startswith("TEX_")
        and n.type not in ("TEX_IMAGE", "TEX_COORD")
        for n in nodes
    ):
        return
    mapping = source(images[0].inputs["Vector"])
    if (
        not mapping
        or mapping.type != "MAPPING"
        or mapping.vector_type != "POINT"
        or any(mapping.inputs[k].is_linked for k in ("Scale", "Location", "Rotation"))
        or any(
            n.extension != "REPEAT" or n.projection != "BOX" or source(n.inputs["Vector"]) != mapping
            for n in images
        )
    ):
        return
    coord = source(mapping.inputs["Vector"])
    if (
        not coord
        or coord.type != "TEX_COORD"
        or coord.object
        or mapping.inputs["Vector"].links[0].from_socket.name != "Object"
    ):
        return
    from mathutils import Euler, Matrix

    scale, rotation, location = (mapping.inputs[k].default_value for k in ("Scale", "Rotation", "Location"))
    transform = Euler(rotation).to_matrix() @ Matrix.Diagonal(scale)
    return [list(row) + [x] for row, x in zip(transform, location)]


def facing_ramp(node):
    """Evaluate a direct Layer Weight.Facing -> ColorRamp as a function of |N.I|."""
    ramp = source(node.inputs["Base Color"])
    if not ramp or ramp.type != "VALTORGB" or node.inputs["Base Color"].links[0].from_socket.name != "Color":
        return
    f = ramp.inputs[0]
    layer = source(f)
    if (
        not layer
        or layer.type != "LAYER_WEIGHT"
        or f.links[0].from_socket.name != "Facing"
        or layer.inputs["Normal"].is_linked
        or layer.inputs["Blend"].is_linked
    ):
        return
    blend = min(0.99999, max(0.00001, value(layer, "Blend", 0.5)))
    power = 2 * blend if blend <= 0.5 else 0.5 / (1 - blend)
    return [list(ramp.color_ramp.evaluate(1 - (k / 256) ** power)) for k in range(257)]


def ray_glass(group):
    """Lower the active diffuse/shadow bypass plus a Facing-driven GGX reflection."""
    if any(i.is_linked for i in group.inputs):
        return

    def node(n, i, kind):
        if n:
            v = source(n.inputs[i])
            if v and v.type == kind:
                return v

    def linked(n, i, socket):
        return n and n.inputs[i].is_linked and n.inputs[i].links[0].from_socket.name == socket

    root = next(
        (
            source(o.inputs[0])
            for o in group.node_tree.nodes
            if o.type == "GROUP_OUTPUT" and o.is_active_output and o.inputs
        ),
        None,
    )
    if not root or root.type != "MIX_SHADER":
        return
    switch = node(root, 1, "MIX_SHADER")
    gloss = node(root, 2, "BSDF_GLOSSY")
    factor = node(root, 0, "MATH")
    select = node(switch, 0, "MATH")
    glass = node(switch, 1, "BSDF_GLASS")
    tr = node(switch, 2, "BSDF_TRANSPARENT")
    curve = node(factor, 0, "CURVE_RGB")
    layer = node(curve, "Color", "LAYER_WEIGHT")
    power = node(gloss, "Roughness", "MATH")
    scale = node(power, 0, "MATH")
    refract = node(glass, "Roughness", "MATH")
    if (
        not all((switch, gloss, factor, select, glass, tr, curve, layer, power, scale, refract))
        or gloss.distribution != "GGX"
        or glass.distribution != "GGX"
        or any(v.inputs["Normal"].is_linked or value(v, "Anisotropy", None) != 0 for v in (gloss, glass))
        or gloss.inputs["Color"].is_linked
        or select.operation != "ADD"
        or not all(node(select, i, "LIGHT_PATH") for i in (0, 1))
        or {select.inputs[i].links[0].from_socket.name for i in (0, 1)} != {"Is Diffuse Ray", "Is Shadow Ray"}
        or layer.inputs["Normal"].is_linked
        or value(layer, "Blend", None) != 0.5
        or not linked(curve, "Color", "Facing")
        or value(curve, "Fac", value(curve, "Factor", None)) != 1
        or factor.operation != "MULTIPLY"
        or not linked(factor, 1, "Reflection_Strength")
        or not linked(tr, "Color", "Color: Shadow")
        or not linked(glass, "Color", "Color: Main")
        or not linked(glass, "IOR", "Glass_IOR")
        or not linked(refract, 0, "Glass_Glossiness")
        or not linked(scale, 0, "Reflection_Glossiness")
        or any(
            v.operation != "POWER" or v.inputs[1].is_linked or v.inputs[1].default_value != 0.5
            for v in (power, refract)
        )
        or scale.operation != "MULTIPLY"
        or scale.inputs[1].is_linked
        or scale.inputs[1].default_value < 0
    ):
        return
    shadow = color(group.inputs["Color: Shadow"])
    if max(shadow) - min(shadow) > 1.0e-6:
        return
    cm = curve.mapping
    cm.initialize()
    # This path only recognizes an unmodified RGB response with a master curve.
    if (
        any(
            len(c.points) != 2
            or tuple(c.points[0].location) != (0.0, 0.0)
            or tuple(c.points[1].location) != (1.0, 1.0)
            for c in list(cm.curves)[:3]
        )
        or any(cm.black_level)
        or min(cm.white_level) != 1
        or max(cm.white_level) != 1
    ):
        return
    gain = value(group, "Reflection_Strength", 1)
    tint = color(gloss.inputs["Color"])
    rough = math.sqrt(max(0, value(group, "Reflection_Glossiness", 0) * scale.inputs[1].default_value))
    return [shadow[0], rough], [
        tint + [min(1.0, max(0.0, gain * cm.evaluate(cm.curves[3], 1 - k / 256)))] for k in range(257)
    ]


def blackbody(k):
    # Planckian locus in xyY, converted to linear Rec.709, Y=1.
    t = min(25000, max(1667, k))
    if t < 4000:
        x = -0.2661239e9 / t**3 - 0.234358e6 / t**2 + 0.8776956e3 / t + 0.17991
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.24039
        y = 3.081758 * x**3 - 5.8733867 * x**2 + 3.75112997 * x - 0.37001483
    X, Z = x / y, (1 - x - y) / y
    return [
        max(0, v)
        for v in (
            3.2406 * X - 1.5372 - 0.4986 * Z,
            -0.9689 * X + 1.8758 + 0.0415 * Z,
            0.0557 * X - 0.204 + 1.057 * Z,
        )
    ]


def color(sock):
    n = source(sock)
    if not n:
        return list(sock.default_value)[:3]
    if n.type == "RGB":
        return list(n.outputs[0].default_value)[:3]
    if n.type == "BLACKBODY":
        return blackbody(n.inputs[0].default_value)
    return [1.0, 1.0, 1.0]


def gradient_coords(mat, xyz):
    """Use the actual local domain for a planar Texture Coordinate -> Mapping -> Gradient."""
    if not mat or not mat.node_tree or not len(xyz):
        return None
    root = active(mat.node_tree, "OUTPUT_MATERIAL")
    if not root or root.type not in ("EMISSION", "BSDF_PRINCIPLED"):
        return None
    for n in descendants(root):
        if n.type != "TEX_GRADIENT":
            continue
        mapping = source(n.inputs[0])
        tex = source(mapping.inputs[0]) if mapping and mapping.type == "MAPPING" else None
        if (
            tex
            and tex.type == "TEX_COORD"
            and not tex.object
            and mapping.inputs[0].links[0].from_socket.name == "Object"
        ):
            lo, hi = xyz.min(0), xyz.max(0)
            extent = hi - lo
            if min(extent[:2]) > 0 and extent[2] < 0.05 * max(extent[:2]):
                return (lo, hi)
    return None


def hair_grid(mesh):
    # Eight independent UV charts, one per segment. Supply both real strand
    # root UV and an intercept at the center of that segment to the shader.
    corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
    verts = [((i % 4 + x) / 4, (i // 4 + y) / 2, 0) for i in range(8) for x, y in corners]
    mesh.from_pydata(verts, [], [tuple(range(i, i + 4)) for i in range(0, 32, 4)])
    roots = mesh.uv_layers.new(name="nbRoot")
    for k in range(32):
        roots.data[k].uv = corners[k % 4]
    lengths = mesh.uv_layers.new(name="nbLength")
    for k in range(32):
        lengths.data[k].uv = ((k // 4 + 0.5) / 8, 0)


def replace_output(nt, original, value):
    for link in list(original.links):
        nt.links.new(value, link.to_socket)


class Materials:
    def __init__(self):
        self.table = {}
        self.tiles = []
        self.specular_tiles = []
        self.overlays = {}
        self.attribute_colors = {}
        self.instance_tiles = {}
        self.audit = {}
        self.planes = {}
        self.generated_metals = {}
        self.emitter_planes = {}
        self.generated_planes = {}
        self.hair_grid = set()

    def tile(self, mat, sock, field):
        i = len(self.tiles)
        self.tiles.append((mat.original, sock.node.name, list(sock.node.inputs).index(sock), field))
        return i

    def corner_overlay(self, mat):
        """Hold out a final constant-strength Overlay for per-corner evaluation."""
        if mat.name_full in self.overlays:
            return self.overlays[mat.name_full]
        self.overlays[mat.name_full] = None
        name = self.lookup(mat)
        rec = self.table[name]
        if "base_tile" not in rec:
            return
        _, node, index, _ = self.tiles[rec["base_tile"]]
        mix = source(mat.node_tree.nodes[node].inputs[index])
        if not mix or mix.type != "MIX" or mix.blend_type != "OVERLAY" or mix.data_type != "RGBA":
            return
        f, a, b = [x for x in mix.inputs if x.enabled]
        gamma = 1.0
        attr = source(b)
        if attr and attr.type == "GAMMA":
            gamma = value(attr, "Gamma", None)
            if gamma is None or not 0 < gamma <= 10:
                return
            b = attr.inputs["Color"]
            attr = source(b)
        if (
            f.is_linked
            or not a.is_linked
            or not attr
            or attr.type != "ATTRIBUTE"
            or attr.attribute_type != "GEOMETRY"
            or b.links[0].from_socket.name != "Color"
        ):
            return
        # A threshold graph has a finite number of charts. Disallow
        # continuous random inputs instead of quantizing general shaders.
        cuts = set()
        for obj in descendants(source(a)):
            if obj.type != "OBJECT_INFO":
                continue
            for link in obj.outputs["Random"].links:
                test = link.to_node
                if (
                    test.type != "MATH"
                    or test.operation not in ("GREATER_THAN", "LESS_THAN")
                    or link.to_socket != test.inputs[0]
                    or test.inputs[1].is_linked
                ):
                    return
                cuts.add(float(test.inputs[1].default_value))
        if len(cuts) > 4:
            return
        record = (attr.attribute_name, float(f.default_value), a, sorted(cuts), gamma)
        self.overlays[name] = record
        return record

    def overlay_variant(self, mat, socket, cuts, random):
        key = mat.name_full
        chart = sum(random > v for v in cuts)
        if (key, chart) not in self.instance_tiles:
            levels = [0.0, *cuts, 1.0]
            test = (levels[chart] + levels[chart + 1]) * 0.5
            name = f"{key} [corner chart {chart}]"
            tile = self.tile(mat, socket, "Overlay/" + repr(test))
            self.table[name] = dict(self.table[key], base_tile=tile, overlay=True)
            self.audit[name] = dict(
                self.audit[key], corner_overlay=True, instance_interval=levels[chart : chart + 2]
            )
            self.instance_tiles[key, chart] = name
        return self.instance_tiles[key, chart]

    def lookup(self, mat):
        from height_fields import plan

        if not mat:
            self.table.setdefault("default", dict(base_color=[0.8] * 3, roughness=0.5))
            self.audit.setdefault("default", dict(nodes=[], approximations=["empty material slot"]))
            return "default"
        key = mat.name_full
        if key in self.table:
            return key
        n = active(mat.node_tree, "OUTPUT_MATERIAL")
        nodes = list(descendants(n))
        issues = []
        rec = self.table[key] = dict(
            base_color=list(mat.diffuse_color[:3]),
            roughness=mat.roughness,
            metallic=mat.metallic,
            ior=1.5,
            alpha=1.0,
        )
        self.audit[key] = dict(nodes=sorted({a.type for a in nodes}), approximations=issues)
        if not n:
            issues.append("viewport fallback")
            return key
        # Cycles has no closure for Eevee Specular. An active surface
        # output with just this node still blocks both camera and shadow
        # rays. Neither its viewport color nor a dielectric lobe survives.
        if n.type == "EEVEE_SPECULAR" and not n.mute:
            rec.update(base_color=[0.0] * 3, metallic=0.0, roughness=0.0, ior=1.0)
            self.audit[key]["path"] = "cycles-empty-surface"
            return key
        translucent = None
        if n.type == "MIX_SHADER" and not n.inputs[0].is_linked:
            first, second = (source(n.inputs[i]) for i in (1, 2))
            if first and second and first.type == "BSDF_PRINCIPLED" and second.type == "BSDF_TRANSLUCENT":
                axis = second.inputs["Normal"]
                tint = second.inputs["Color"]
                if (
                    axis.is_linked
                    and source(axis).type == "NEW_GEOMETRY"
                    and axis.links[0].from_socket.name == "Incoming"
                    and (not tint.is_linked or source(tint).type in ("RGB", "BLACKBODY"))
                    and all(
                        not first.inputs[k].is_linked and value(first, k, 0) == 0
                        for k in (
                            "Metallic",
                            "Transmission Weight",
                            "Coat Weight",
                            "Sheen Weight",
                            "Subsurface Weight",
                        )
                    )
                ):
                    translucent = [*color(tint), max(0.0, min(1.0, n.inputs[0].default_value))]
                    rec["incoming_translucent"] = translucent
        # An empty Mix Shader input is a zero closure, not white paint
        # and not transmission. Keep the socket order even with a texture.
        pair = principled_pair(n)
        if pair:
            if pair[-1]:
                rec["principled_pair"] = pair
            else:
                rec["dielectric_pair"] = pair[:-1]
            n = source(n.inputs[1])
            if mapping := object_box(nodes):
                rec["object_box"] = mapping
                blends = {v.projection_blend for v in nodes if v.type == "TEX_IMAGE"}
                if len(blends) == 1:
                    rec["box_blend"] = blends.pop()
                    issues.append("object-space BOX with triangle tangent approximation")
                else:
                    issues.append("dominant box face per triangle, no seam blending")
            elif repeat := tiled_uv_scale(mat.node_tree):
                rec["uv_repeat"] = repeat
        diffuse_gain = None
        fixed_gloss = False
        if n.type == "MIX_SHADER" and not n.inputs[0].is_linked:
            diffuse, glossy = source(n.inputs[1]), source(n.inputs[2])
            only = diffuse or glossy
            if (
                bool(diffuse) != bool(glossy)
                and only.type == "BSDF_DIFFUSE"
                and value(only, "Roughness", None) == 0
            ):
                factor = min(1.0, max(0.0, float(n.inputs[0].default_value)))
                diffuse_gain = (1.0 - factor) if diffuse else factor
            if (
                diffuse
                and glossy
                and diffuse.type == "BSDF_DIFFUSE"
                and glossy.type == "BSDF_GLOSSY"
                and glossy.distribution in {"GGX", "BECKMANN"}
                and (
                    not glossy.inputs["Color"].is_linked
                    or (
                        diffuse.inputs["Color"].is_linked
                        and diffuse.inputs["Color"].links[0].from_socket
                        == glossy.inputs["Color"].links[0].from_socket
                    )
                )
                and value(glossy, "Anisotropy", None) == 0
                and not glossy.inputs["Roughness"].is_linked
                and value(diffuse, "Roughness", None) == 0
                and (
                    source(diffuse.inputs["Normal"]) == source(glossy.inputs["Normal"])
                    or not glossy.inputs["Normal"].is_linked
                )
            ):
                rec["fixed_gloss"] = [
                    *color(glossy.inputs["Color"]),
                    min(1.0, max(0.0, float(n.inputs[0].default_value))),
                ]
                rec["ior"] = 1.0
                if glossy.inputs["Color"].is_linked:
                    rec["tinted_gloss"] = True
                if glossy.distribution == "BECKMANN":
                    rec["beckmann"] = True
                if diffuse.inputs["Normal"].is_linked and not glossy.inputs["Normal"].is_linked:
                    rec["smooth_gloss"] = True
                fixed_gloss = True
        if n.type in ("ADD_SHADER", "MIX_SHADER"):
            if not translucent and not fixed_gloss and diffuse_gain is None:
                issues.append("layered shader collapsed")
            closures = [a for a in reversed(nodes) if a.type.startswith("BSDF_")]
            order = [
                "BSDF_PRINCIPLED",
                "BSDF_DIFFUSE",
                "BSDF_GLASS",
                "BSDF_GLOSSY",
                "BSDF_TRANSLUCENT",
                "BSDF_TRANSPARENT",
            ]
            n = min(closures, key=lambda a: order.index(a.type) if a.type in order else 99, default=n)
            gloss = next((a for a in closures if a.type == "BSDF_GLOSSY"), None)
            if gloss and n.type == "BSDF_DIFFUSE":
                rec.update(roughness=value(gloss, "Roughness", 0.35))
        if n.type == "GROUP":
            issues.append("group approximated")
            if any(a.type in ("BSDF_GLASS", "BSDF_TRANSPARENT") for a in n.node_tree.nodes):
                tint = n.inputs.get("Color: Main") or n.inputs.get("Color")
                rough = value(n, "Rough", 0.02)
                glass = next((a for a in n.node_tree.nodes if a.type == "BSDF_GLASS"), None)
                if glass and n.inputs.get("Glass_Glossiness"):
                    # Older files insert one or two explicit sqrt conversions.
                    socket = glass.inputs["Roughness"]
                    exponent = 1.0
                    for _ in range(4):
                        a = source(socket)
                        if not a or a.type != "MATH" or a.operation != "POWER" or a.inputs[1].is_linked:
                            break
                        exponent *= a.inputs[1].default_value
                        socket = a.inputs[0]
                    if (
                        socket.is_linked
                        and socket.links[0].from_socket.name == "Glass_Glossiness"
                        and exponent > 0
                    ):
                        rough = max(0.0, value(n, "Glass_Glossiness", 0.0)) ** exponent
                rec.update(
                    transmission=1.0,
                    metallic=0.0,
                    base_color=color(tint) if tint else [1.0] * 3,
                    roughness=rough,
                    ior=value(n, "Glass_IOR", value(n, "IOR", 1.45)),
                )
                if v := ray_glass(n):
                    # Preserve the ray switch on this exact group topology.
                    # capture.emit filters repeated identical interfaces before
                    # the transparent path can apply the same tint repeatedly.
                    rec.update(ray_glass=v[0], facing_table=v[1])
                    issues.append("sampled Facing reflection curve, volumetric absorption omitted")
                else:
                    issues.append("glass ray switches and absorption omitted")
        if n.type == "BSDF_PRINCIPLED":
            if ramp := facing_ramp(n):
                rec["facing_table"] = ramp
                issues.append("interpolated Facing ramp")
            weight = value(n, "Subsurface Weight", 0)
            if weight > 0:
                scale = value(n, "Subsurface Scale", 0)
                if scale > 0 and not n.inputs["Subsurface Radius"].is_linked:
                    rec.update(
                        subsurface_radius=[v * scale for v in n.inputs["Subsurface Radius"].default_value],
                        subsurface_weight=weight,
                        refract_entry=n.subsurface_method == "RANDOM_WALK_LEGACY",
                    )
                    if n.subsurface_method != "RANDOM_WALK_LEGACY" or value(n, "Subsurface Anisotropy", 0):
                        issues.append("using isotropic legacy random walk")
                else:
                    issues.append("subsurface replaced with diffuse")
            rec.update(
                roughness=value(n, "Roughness", 0.5),
                metallic=value(n, "Metallic", 0),
                transmission=value(n, "Transmission Weight", 0),
                clearcoat=value(n, "Coat Weight", 0),
                clearcoat_roughness=value(n, "Coat Roughness", 0.03),
                ior=value(n, "IOR", 1.5),
                alpha=value(n, "Alpha", 1),
            )
            # A disconnected Tangent on Principled uses Generated, not UV.
            # Only lower the constant, opaque conductor here. A linked direction
            # or a mixture with dielectric lobes needs a different frame.
            anisotropy = n.inputs.get("Anisotropic") or n.inputs.get("Anisotropic IOR Level")
            rotation = n.inputs.get("Anisotropic Rotation")
            if anisotropy and (anisotropy.is_linked or anisotropy.default_value > 0):
                if (
                    rec["metallic"] == 1.0
                    and rec["transmission"] == 0.0
                    and rec["alpha"] == 1.0
                    and not n.inputs["Alpha"].is_linked
                    and not n.inputs["Transmission Weight"].is_linked
                    and rotation is not None
                    and not any(s.is_linked for s in (anisotropy, rotation, n.inputs["Metallic"], n.inputs["Tangent"]))
                    and not n.inputs["Normal"].is_linked
                ):
                    self.generated_metals[key] = (float(anisotropy.default_value), float(rotation.default_value))
                else:
                    issues.append("linked or mixed anisotropy omitted")
            cell = voronoi_bump(n)
            if cell:
                rec["voronoi"] = cell
                issues.append("object F1 with primary footprint bump")
            elif n.inputs["Coat Roughness"].is_linked:
                issues.append("linked coat roughness omitted")
            # Unresolved displacement can amplify grazing sheen and linked
            # specular errors. Keep these layers when both fields are available.
            normal_input = source(n.inputs.get("Normal"))
            displaced_tangent = (
                normal_input
                and normal_input.type == "NORMAL_MAP"
                and any(
                    a.type == "OUTPUT_MATERIAL" and a.is_active_output and a.inputs["Displacement"].is_linked
                    for a in mat.node_tree.nodes
                )
            )
            if displaced_tangent:
                repeat = tiled_uv_scale(mat.node_tree)
                if plan(mat, repeat):
                    rec["displacement_bump"] = True
                    if repeat:
                        rec["uv_repeat"] = repeat
                    displaced_tangent = False
            spec = n.inputs.get("Specular IOR Level")
            if spec and spec.is_linked:
                inputs = list(descendants(source(spec)))
                if (
                    not cell
                    and not displaced_tangent
                    and rec["transmission"] == 0
                    and any(k.type == "TEX_IMAGE" for k in inputs)
                    and all(
                        k.type
                        in {
                            "TEX_IMAGE",
                            "INVERT",
                            "REROUTE",
                            "UVMAP",
                            "MAPPING",
                            "TEX_COORD",
                            "VALTORGB",
                            "MATH",
                            "RGB",
                            "VALUE",
                            "GAMMA",
                        }
                        for k in inputs
                    )
                ):
                    self.specular_tiles.append(
                        (key, (mat.original, spec.node.name, list(spec.node.inputs).index(spec), "Specular"))
                    )
                elif (
                    not cell
                    and rec["transmission"] == 0
                    and not normal_input
                    and (fresnel := layer_fresnel(n))
                ):
                    rec["layer_fresnel"] = fresnel
                elif not cell or not cell[2][0]:
                    issues.append("linked specular level omitted")
            elif spec and abs(spec.default_value - 0.5) > 1.0e-5 and rec["transmission"] == 0:
                # Recover the IOR of a dielectric with the same normal-incidence F0.
                root = min(
                    0.99,
                    abs((rec["ior"] - 1.0) / (rec["ior"] + 1.0))
                    * math.sqrt(2 * max(0.0, spec.default_value)),
                )
                rec["ior"] = (1.0 + root) / (1.0 - root)
                issues.append("specular level via F0")
            if n.inputs.get("Sheen Weight") and (
                n.inputs["Sheen Weight"].is_linked or value(n, "Sheen Weight", 0) > 0
            ):
                if (
                    not cell
                    and not displaced_tangent
                    and not weight
                    and not rec["metallic"]
                    and not rec["transmission"]
                    and not rec["clearcoat"]
                    and all(
                        not n.inputs[field].is_linked
                        for field in (
                            "Sheen Weight",
                            "Sheen Roughness",
                            "Sheen Tint",
                            "Metallic",
                            "Transmission Weight",
                            "Coat Weight",
                        )
                    )
                ):
                    rec["sheen"] = [
                        *color(n.inputs["Sheen Tint"]),
                        value(n, "Sheen Weight", 0),
                        value(n, "Sheen Roughness", 0.5),
                    ]
                else:
                    issues.append("sheen omitted")
            emission = n.inputs["Emission Color"]
            if value(n, "Emission Strength", 0) > 0 and (
                not emission.is_linked or source(emission).type in ("RGB", "BLACKBODY")
            ):
                rec.update(
                    emission=color(n.inputs["Emission Color"]),
                    emission_strength=value(n, "Emission Strength", 0)
                    * (1 - translucent[3] if translucent else 1),
                )
            elif (
                value(n, "Emission Strength", 0) > 0
                and source(emission).type == "TEX_IMAGE"
                and emission.links[0].from_socket.name == "Color"
            ):
                base = n.inputs["Base Color"]
                rec.update(
                    emission=[1.0] * 3,
                    emission_strength=value(n, "Emission Strength", 0)
                    * (1 - translucent[3] if translucent else 1),
                )
                if base.is_linked and emission.links[0].from_socket == base.links[0].from_socket:
                    rec["emission_tile"] = self.tile(mat, base, "Color")
                    rec["base_tile"] = rec["emission_tile"]
                else:
                    rec["emission_tile"] = self.tile(mat, emission, "Color")
            elif value(n, "Emission Strength", 0) > 0:
                issues.append("unresolved emission graph")
            for field in ("Roughness", "Metallic"):
                if n.inputs[field].is_linked and not (cell and field == "Roughness"):
                    rec[field.lower()] = 1.0
                    rec[field.lower() + "_tile"] = self.tile(mat, n.inputs[field], field)
        elif n.type == "BSDF_GLASS":
            rec.update(transmission=1.0, roughness=value(n, "Roughness", 0), ior=value(n, "IOR", 1.45))
        elif n.type == "BSDF_GLOSSY":
            rec.update(metallic=1.0, roughness=value(n, "Roughness", 0.25), glossy=True)
            if n.distribution == "BECKMANN" and value(n, "Anisotropy", None) == 0:
                rec["beckmann"] = True
            if n.inputs["Roughness"].is_linked:
                rec.update(roughness=1.0, roughness_tile=self.tile(mat, n.inputs["Roughness"], "Roughness"))
        elif n.type == "BSDF_DIFFUSE" and not issues:
            rec.update(ior=1.0, metallic=0.0)
        elif n.type == "BSDF_TRANSPARENT":
            rec.update(alpha=0.0)
        elif n.type == "EMISSION":
            rec.update(
                emission=color(n.inputs[0]),
                emission_strength=value(n, "Strength", 1),
                base_color=[0.0] * 3,
                ior=1.0,
            )
            if n.inputs["Strength"].is_linked:
                factor = source(n.inputs["Strength"])
                gradient = (
                    source(factor.inputs[0])
                    if factor.type == "MATH" and factor.operation == "MULTIPLY"
                    else None
                )
                mapping = (
                    source(gradient.inputs[0])
                    if gradient
                    and gradient.type == "TEX_GRADIENT"
                    and gradient.gradient_type == "QUADRATIC_SPHERE"
                    else None
                )
                if (
                    key in self.planes
                    and mapping
                    and mapping.type == "MAPPING"
                    and mapping.vector_type == "TEXTURE"
                    and not factor.inputs[1].is_linked
                ):
                    import numpy as np

                    lo, hi = self.planes[key]
                    u = (np.arange(32) + 0.5) / 32
                    grid = np.stack(np.meshgrid(u, u, [0.5]), axis=-1)
                    local = lo + (hi - lo) * grid
                    scale = np.array(mapping.inputs["Scale"].default_value)
                    strength = np.maximum(1.0 - np.linalg.norm(local / scale, axis=-1), 0.0) ** 2
                    rec.update(emission_strength=float(strength.mean() * factor.inputs[1].default_value))
                    issues.append("quadratic emission area mean")
                    coords = source(mapping.inputs[0])
                    if (
                        coords and coords.type == "TEX_COORD" and not coords.object
                        and mapping.inputs[0].links[0].from_socket.name == "Object"
                        and not any(s.is_linked for s in list(mapping.inputs)[1:])
                        and not any(mapping.inputs["Rotation"].default_value)
                        and not any(q.mute for q in (coords, mapping, gradient, factor))
                        and not factor.use_clamp and factor.inputs[1].default_value > 0
                        and not gradient.texture_mapping.use_min and not gradient.texture_mapping.use_max
                        and not any(gradient.texture_mapping.translation)
                        and not any(gradient.texture_mapping.rotation)
                        and all(x == 1 for x in gradient.texture_mapping.scale)
                    ):
                        self.emitter_planes[key] = (
                            mat.original, self.planes[key], scale, tuple(mapping.inputs["Location"].default_value),
                            float(factor.inputs[1].default_value),
                        )
                else:
                    issues.append("spatial emission")
            return key
        elif n.type == "BSDF_HAIR_PRINCIPLED":
            rec.update(roughness=value(n, "Roughness", 0.4), ior=value(n, "IOR", 1.55))
            rec.update(
                fiber=True,
                radial_roughness=value(n, "Radial Roughness", 0.4),
                random_roughness=value(n, "Random Roughness", 0),
                offset=value(n, "Offset", 0),
            )
            issues.append("Chiang fibers, strand hash")
            if value(n, "Offset", 0) != 0 or n.model != "CHIANG" or n.parametrization != "COLOR":
                issues.append("converted to zero-offset Chiang direct color")
            if key in self.hair_grid:
                from strand_colors import strand_colors

                palette = strand_colors(n.inputs["Color"]) if n.parametrization == "COLOR" else None
                if palette:
                    rec["strand_colors"] = palette
                    issues.append("interpolated RGB ramps at strand roots and arc length")
                else:
                    issues.append("root UV with quantized intercept")
        elif n.type not in ("GROUP", "BSDF_DIFFUSE"):
            issues.append("unsupported closure " + n.type)
        s = n.inputs.get("Base Color") or n.inputs.get("Color")
        if s and s.type == "RGBA":
            from surface_maps import exact_mix_color

            constant = exact_mix_color(s)
            rec["base_color"] = constant if constant is not None else color(s)
            if (
                constant is None
                and s.is_linked
                and "facing_table" not in rec
                and "strand_colors" not in rec
                and "base_tile" not in rec
                and source(s).type not in ("RGB", "BLACKBODY")
            ):
                rec["base_tile"] = self.tile(mat, s, "Color")
        if diffuse_gain is not None:
            rec["base_color"] = [v * diffuse_gain for v in rec["base_color"]]
        normal = source(n.inputs.get("Normal"))
        if normal and normal.type == "NORMAL_MAP" and normal.inputs["Color"].is_linked:
            rec["normal_tile"] = self.tile(mat, normal.inputs["Color"], "Normal")
            rec["normal_strength"] = value(normal, "Strength", 1)
        if (
            normal
            and normal.type == "BUMP"
            and normal.inputs["Height"].is_linked
            and any(a.type == "TEX_IMAGE" for a in descendants(normal))
        ):
            # Resolve texture height derivatives in a unit UV chart. Cycles on
            # the original mesh also uses the object's metric and pixel footprint.
            rec["normal_tile"] = self.tile(mat, n.inputs["Normal"], "Bump")
            rec["normal_strength"] = 1.0
            issues.append("bump via UV plane")
        elif "BUMP" in self.audit[key]["nodes"] and "voronoi" not in rec:
            from surface_maps import noise_bump

            if n.type == "BSDF_PRINCIPLED" and (noise := noise_bump(n)):
                rec["noise_bump"] = noise
                issues.append("object fBM with compact ray differential")
            else:
                issues.append("bump omitted")
        # Cycles always blocks reflection across the original smooth
        # normal. Only the extra softening is optional (on by default).
        if "normal_tile" in rec and not getattr(getattr(mat, "cycles", None), "use_bump_map_correction", True):
            rec["use_bump_map_correction"] = False
        if any(
            a.type == "OUTPUT_MATERIAL" and a.is_active_output and a.inputs["Displacement"].is_linked
            for a in mat.node_tree.nodes
        ):
            if (
                "normal_tile" in rec
                and normal
                and normal.type == "BUMP"
                and mat.displacement_method == "BUMP"
                and not any(a.type == "NEW_GEOMETRY" for a in nodes)
            ):
                issues.append("combined shader bump and displacement via UV plane")
                rec["displacement_bump"] = True
                if repeat := tiled_uv_scale(mat.node_tree):
                    rec["uv_repeat"] = repeat
            elif not rec.get("displacement_bump"):
                issues.append("displacement omitted")
        elif normal and normal.type == "BUMP" and "normal_tile" in rec:
            repeat = tiled_uv_scale(mat.node_tree)
            if repeat and plan(mat, repeat):
                rec["uv_repeat"] = repeat
            elif not repeat:
                # Roughness and microrelief may have different texture
                # densities. Do not multiply the UVs of the whole mesh.
                repeat = tiled_uv_scale(mat.node_tree, normal.inputs["Height"])
                if repeat and plan(mat, repeat):
                    rec["normal_repeat"] = repeat
                    if "roughness_tile" in rec:
                        r = tiled_uv_scale(mat.node_tree, n.inputs["Roughness"])
                        if r:
                            rec["roughness_repeat"] = r
        for a in nodes:
            if rec.get("noise_bump") and a.type in ("TEX_NOISE","TEX_COORD"):
                continue
            if a.type == "LAYER_WEIGHT" and ("layer_fresnel" in rec or "facing_table" in rec or pair):
                continue
            if "voronoi" in rec and (
                a.type == "TEX_COORD" or (a.type == "LAYER_WEIGHT" and rec["voronoi"][2][0])
            ):
                continue
            if key in self.hair_grid and (
                a.type == "HAIR_INFO"
                or a.type == "ATTRIBUTE" and a.attribute_name == "surface_uv_coordinate"
                or a.type == "TEX_NOISE" and "strand_colors" in rec
            ):
                continue
            if a.type in (
                "OBJECT_INFO",
                "ATTRIBUTE",
                "LAYER_WEIGHT",
                "HAIR_INFO",
                "TEX_NOISE",
                "NEW_GEOMETRY",
            ):
                issues.append(a.type + " on flat tile")
            if (
                a.type == "TEX_COORD"
                and "object_box" not in rec
                and any(o.is_linked for o in a.outputs if o.name != "UV")
            ):
                issues.append(
                    "planar object mapping" if key in self.planes else "non-UV coordinates approximated"
                )
        self.audit[key]["approximations"] = sorted(set(issues))
        return key

    def stage_emitters(self, limit):
        from surface_maps import native, quadratic_emitter

        # A shared material needs the same local domain on every instance.
        # The light sampler and BSDF hits both read the emission texture.
        for key, (mat, plane, scale, origin, peak) in self.emitter_planes.items():
            pixels = quadratic_emitter(plane, scale, origin, min(512, limit or 512))
            if pixels is None:
                continue
            rec = self.table[key]
            idx = len(self.tiles)
            native(out, rec, idx, pixels)
            self.tiles.append((mat, "", 0, "Native"))
            rec.update(emission_tile=idx, emission_strength=peak)
            self.audit[key]["approximations"].remove("quadratic emission area mean")

    def bake(self, source_scene, size=384):
        from height_fields import plan, product_inputs, resolve_blue, stage, stage_product
        from surface_maps import stage_bump, stage_cutout, stage_direct_uv, stage_pair, stage_plane, stage_two_scales

        limit = source_scene.cycles.texture_limit_render if source_scene.render.use_simplify else "OFF"
        limit = int(limit) if limit.isdecimal() else None
        for i, ((key, plane), blocks) in enumerate(self.generated_planes.items()):
            variant = f"{key} [planar layer {i}]"
            rec = dict(self.table[key])
            if variant in self.table or not stage_plane(out, rec, self.tiles, limit, plane):
                continue
            self.table[variant] = rec
            info = self.audit[variant] = dict(self.audit[key])
            info["approximations"] = [
                s for s in info["approximations"] if s not in ("bump omitted", "TEX_NOISE on flat tile")
            ]
            info["approximations"].append("planar object and generated coordinates with sampled scalar fields")
            info["original_texture_space"] = [list(plane[2]), list(plane[3]), plane[4]]
            for block in blocks:
                block[0] = variant
        pending_blue = {}
        for key, rec in self.table.items():
            stage_pair(out, rec, self.tiles, limit)
            if stage_cutout(out, rec, self.tiles, limit):
                issues = self.audit[key]["approximations"]
                issues[:] = [s for s in issues if s != "layered shader collapsed"]
            if stage_bump(out, rec, self.tiles, limit):
                issues = self.audit[key]["approximations"]
                issues[:] = [s for s in issues if s != "bump via UV plane"]
                issues.append("static UV graph with mesh-space height derivatives")
            if (
                "normal_tile" in rec
                and (rec.get("displacement_bump") or self.tiles[rec["normal_tile"]][3] == "Bump")
                and "shadow_source" not in rec
            ):
                mat = self.tiles[rec["normal_tile"]][0]
                fields = plan(mat, rec.get("uv_repeat") or rec.get("normal_repeat"))
                if fields and (params := stage(
                    out, rec["normal_tile"], fields, limit, pending_blue=pending_blue
                )) is not None:
                    rec["height_field"] = params
                    issues = self.audit[key]["approximations"]
                    issues[:] = [
                        s
                        for s in issues
                        if s
                        not in ("bump via UV plane", "combined shader bump and displacement via UV plane")
                    ]
                    if fields[0][3] == 3:
                        issues.append("triangle tangent map with separate displacement normal")
                    else:
                        issues.append(
                            "image bump and displacement with compact ray differential"
                            if fields[3] else "image bump with compact ray differential"
                        )
            if stage_two_scales(out, rec, self.tiles, limit):
                self.audit[key]["approximations"].append("two scalar transfer tables, 257 entries each")
        # Append extra scalar inputs last to keep existing atlas slots stable.
        for key, tile in self.specular_tiles:
            self.table[key]["specular_tile"] = len(self.tiles)
            self.tiles.append(tile)
        # Removing the Mapping scale is correct for point lookups, but
        # changes height derivatives. Retain a full-UV slope measurement for
        # unresolved grazing sheen, separately from the repeating normal map.
        for rec in self.table.values():
            if (
                rec.get("sheen")
                and rec.get("uv_repeat")
                and rec.get("displacement_bump")
                and "height_field" not in rec
                and "shadow_source" not in rec
            ):
                mat, node, socket, field = self.tiles[rec["normal_tile"]]
                if field == "Bump":
                    rec["slope_tile"] = len(self.tiles)
                    self.tiles.append((mat, node, socket, "Slope"))
        # A multiply of a native sRGB image by a grayscale data texture
        # cannot be collapsed before filtering. Keep each texture grid.
        # Reserve ordinary map slots so snapshot validation covers both.
        base_images = {}
        for rec in self.table.values():
            base = rec.get("base_tile")
            if (
                base is None
                or "height_field" not in rec
                or rec.get("uv_repeat")
                or rec.get("overlay")
                or rec.get("shadow_source")
                or sum(item.get("base_tile") == base for item in self.table.values()) != 1
            ):
                continue
            mat, node, index, field = self.tiles[base]
            if field != "Color" or rec.get("emission_tile") == base:
                continue
            socket = mat.node_tree.nodes[node].inputs[index]
            if socket.name != "Base Color" or socket.node.type != "BSDF_PRINCIPLED":
                continue
            mask = len(self.tiles)
            factor = stage_product(out, base, mask, socket, limit)
            if factor is not None:
                rec.update(encoded_base=True, multiplier_tile=mask, multiplier_strength=factor)
                base_images[base] = product_inputs(socket, None)[0]
                self.tiles[base] = (mat, node, index, "Native")
                self.tiles.append(self.tiles[base])
        for rec in self.table.values():
            base = rec.get("base_tile")
            if "height_field" in rec and rec["normal_tile"] in pending_blue:
                resolve_blue(out, rec, pending_blue.pop(rec["normal_tile"]), base_images.get(base))
            if base is not None and sum(m.get("base_tile") == base for m in self.table.values()) == 1:
                stage_direct_uv(out, rec, self.tiles, limit)
        self.stage_emitters(limit)
        for rec in self.table.values():
            if parent := rec.pop("shadow_source", None):
                for field in ("encoded_base", "data_roughness", "data_normal", "base_repeat", "two_scales"):
                    if field in self.table[parent]:
                        rec[field] = self.table[parent][field]
                if "height_field" in self.table[parent]:
                    rec["height_field"] = self.table[parent]["height_field"]
                if "slope_tile" in self.table[parent]:
                    rec["slope_tile"] = self.table[parent]["slope_tile"]
                if "specular_tile" in self.table[parent]:
                    rec["specular_tile"] = self.table[parent]["specular_tile"]
        # Small batches limit texture residency even for 4K libraries.
        # Box-integrate high-frequency color charts. A single jittered
        # lookup over a large weave aliases individual threads into blotches.
        sc_source = source_scene
        integrate = sc_source.render.use_simplify and sc_source.cycles.texture_limit_render != "OFF"
        if integrate:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            for device in prefs.devices:
                device.use = device.type == "METAL"
            use_metal = any(d.use for d in prefs.devices)
        # Bound residency to 36 unlit inputs per dispatch. Keep small CPU-only
        # captures at the original layout.
        side = 6 if integrate and use_metal else 4
        batch_size = side * side
        for start in range(0, len(self.tiles), batch_size):
            batch = self.tiles[start : start + batch_size]
            sc = blank("parameter")
            if integrate and any(field in ("Color", "Specular") for _, _, _, field in batch):
                sc.cycles.samples = 12
                if use_metal:
                    sc.cycles.device = "GPU"
            sc.render.resolution_x = size * side
            sc.render.resolution_y = size * side
            sc.camera.data.type = "ORTHO"
            sc.camera.data.ortho_scale = float(side)
            sc.camera.location = (side / 2, side / 2, 2.0)
            mats = []
            for i, (mat, name, index, field) in enumerate(batch):
                if field == "Native":
                    continue
                m = mat.copy()
                mats.append(m)
                nt = m.node_tree
                # Chart geometry has no mesh attributes. Fold only Color
                # sockets proven constant across all users of this material.
                colors = self.attribute_colors.get(mat.name_full, {})
                if colors:
                    for attr in list(nt.nodes):
                        if attr.type != "ATTRIBUTE" or attr.attribute_type != "GEOMETRY" or attr.mute:
                            continue
                        tint = colors.get(attr.attribute_name)
                        if tint and attr.outputs["Color"].is_linked:
                            rgb = nt.nodes.new("ShaderNodeRGB").outputs[0]
                            rgb.default_value = tint
                            replace_output(nt, attr.outputs["Color"], rgb)
                            self.audit[mat.name_full].setdefault("constant_colors", {})[attr.attribute_name] = tint
                if field == "Slope":
                    field = "Bump"
                elif self.table[mat.name_full].get("uv_repeat") or (
                    field == "Roughness" and self.table[mat.name_full].get("roughness_repeat")
                ):
                    # One tile per repeat preserves texel density. Geometry carries the scale.
                    for mapping in nt.nodes:
                        if mapping.type == "MAPPING":
                            mapping.inputs["Scale"].default_value = (1, 1, 1)
                sock = nt.nodes[name].inputs[index]
                if field.startswith("Overlay/"):
                    for obj in list(nt.nodes):
                        if obj.type == "OBJECT_INFO" and obj.outputs["Random"].is_linked:
                            val = nt.nodes.new("ShaderNodeValue").outputs[0]
                            val.default_value = float(field.split("/")[1])
                            replace_output(nt, obj.outputs["Random"], val)
                src = sock.links[0].from_socket
                displacement = None
                if field == "Bump" and self.table[mat.name_full].get("displacement_bump"):
                    surface = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
                    displacement = surface.inputs["Displacement"].links[0].from_socket
                # Preserve a static mix between two Principled base colors. Lighting
                # is evaluated later by the target BSDF, never baked on this plane.
                root = active(nt, "OUTPUT_MATERIAL")
                if (
                    field == "Color"
                    and "dielectric_pair" not in self.table[mat.name_full]
                    and "principled_pair" not in self.table[mat.name_full]
                    and root
                    and root.type == "MIX_SHADER"
                    and not root.inputs[0].is_linked
                ):
                    pair = [source(sock) for sock in list(root.inputs)[1:]]
                    if all(a and a.type == "BSDF_PRINCIPLED" for a in pair):
                        mix = nt.nodes.new("ShaderNodeMixRGB")
                        mix.inputs[0].default_value = root.inputs[0].default_value
                        for j, closure in enumerate(pair):
                            col = closure.inputs["Base Color"]
                            if col.is_linked:
                                nt.links.new(col.links[0].from_socket, mix.inputs[j + 1])
                            else:
                                mix.inputs[j + 1].default_value = col.default_value
                        src = mix.outputs[0]
                for n in list(nt.nodes):
                    if n.type == "OUTPUT_MATERIAL":
                        nt.nodes.remove(n)
                uv = nt.nodes.new("ShaderNodeTexCoord").outputs["UV"]
                hair = mat.name_full in self.hair_grid
                plane = self.planes.get(mat.name_full)
                if "object_box" in self.table[mat.name_full]:
                    for image in list(nt.nodes):
                        if image.type == "TEX_IMAGE" and image.projection == "BOX":
                            image.projection = "FLAT"
                            nt.links.new(uv, image.inputs["Vector"])
                for n in list(nt.nodes):
                    if n.type == "TEX_COORD" and plane is not None and not n.object:
                        obj_pos = nt.nodes.new("ShaderNodeAttribute")
                        obj_pos.attribute_name = "nbPos"
                        replace_output(nt, n.outputs["Object"], obj_pos.outputs["Vector"])
                    if hair and n.type == "ATTRIBUTE" and n.attribute_name == "surface_uv_coordinate":
                        layer = nt.nodes.new("ShaderNodeUVMap")
                        layer.uv_map = "nbRoot"
                        replace_output(nt, n.outputs["Vector"], layer.outputs[0])
                    if n.type == "HAIR_INFO":
                        if hair:
                            layer = nt.nodes.new("ShaderNodeUVMap")
                            layer.uv_map = "nbLength"
                            uv = layer.outputs[0]
                        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                        nt.links.new(uv, sep.inputs[0])
                        for link in list(n.outputs["Intercept"].links):
                            nt.links.new(sep.outputs["X"], link.to_socket)
                if field == "Bump":
                    encode = nt.nodes.new("ShaderNodeVectorMath")
                    encode.operation = "MULTIPLY_ADD"
                    nt.links.new(src, encode.inputs[0])
                    encode.inputs[1].default_value = (0.5, 0.5, 0.5)
                    encode.inputs[2].default_value = (0.5, 0.5, 0.5)
                    src = encode.outputs[0]
                emit = nt.nodes.new("ShaderNodeEmission")
                nt.links.new(src, emit.inputs[0])
                target = nt.nodes.new("ShaderNodeOutputMaterial")
                nt.links.new(emit.outputs[0], target.inputs[0])
                if displacement:
                    # Preserve the original displacement subgraph. Cycles
                    # differentiates it first, then the normal input's Bump.
                    nt.links.new(displacement, target.inputs["Displacement"])
                mesh = bpy.data.meshes.new("tile")
                if hair:
                    hair_grid(mesh)
                else:
                    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
                    layer = mesh.uv_layers.new(name="UVMap")
                    for k, v in enumerate(mesh.vertices):
                        layer.data[k].uv = v.co.xy
                    if plane is not None:
                        lo, hi = plane
                        positions = mesh.attributes.new("nbPos", "FLOAT_VECTOR", "POINT")
                        for k, v in enumerate(mesh.vertices):
                            positions.data[k].vector = lo + (hi - lo) * (v.co.x, v.co.y, 0.5)
                mesh.materials.append(m)
                obj = bpy.data.objects.new("tile", mesh)
                sc.collection.objects.link(obj)
                obj.location = (i % side, i // side, 0.0)
            sc.view_settings.view_transform = "Standard"
            # Local scratch image, removed from the reusable snapshot.
            # Raw RGB avoids compressing each chart twice.
            sc.render.image_settings.file_format = "TARGA_RAW"
            sc.render.image_settings.color_mode = "RGB"
            sc.render.filepath = str(out / f"tiles{start // batch_size}.tga")
            before = time.perf_counter()
            bpy.ops.render.render(scene=sc.name, write_still=True)
            elapsed = time.perf_counter() - before
            if sc.cycles.device == "GPU":
                # Limit sustained occupancy on the shared display.
                time.sleep(min(elapsed, 0.25))
            destroy(sc)
            for m in mats:
                bpy.data.materials.remove(m)
        return side


def blank(name):
    sc = bpy.data.scenes.new("NB " + name)
    sc.camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    sc.collection.objects.link(sc.camera)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 3
    sc.render.dither_intensity = 0
    sc.render.resolution_percentage = 100
    return sc


def destroy(sc):
    for o in list(sc.objects):
        if o.type == "MESH":
            bpy.data.meshes.remove(o.data)
        else:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.scenes.remove(sc)


def world(w):
    camera = {}
    bg = active(w.node_tree, "OUTPUT_WORLD") if w else None
    if not bg:
        return dict(bg_color=list(w.color) if w else [0.0] * 3, strength=1.0)
    if bg.type == "MIX_SHADER" and source(bg.inputs[0]) and source(bg.inputs[0]).type == "LIGHT_PATH":
        if bg.inputs[0].links[0].from_socket.name == "Is Camera Ray":
            # Keep the camera branch as a directional panorama. This is the
            # original world evaluated in an empty scene without any geometry.
            panorama(w, "camera.hdr", 2048)
            camera["camera_panorama"] = True
            bg = source(bg.inputs[1])
    if (
        bg.type == "BACKGROUND"
        and not bg.inputs[1].is_linked
        and (not bg.inputs[0].is_linked or source(bg.inputs[0]).type in ("RGB", "BLACKBODY"))
    ):
        return dict(bg_color=color(bg.inputs[0]), strength=bg.inputs[1].default_value, **camera)
    panorama(w, "world.hdr", 1024)
    return dict(hdri_path=str(out / "world.hdr"), strength=1.0, bg_color=[0.0] * 3)


def panorama(w, filename, width):
    sc = blank("world")
    sc.world = w
    sc.camera.data.type = "PANO"
    sc.camera.data.panorama_type = "EQUIRECTANGULAR"
    sc.camera.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    sc.render.resolution_x, sc.render.resolution_y = width, width // 2
    sc.render.image_settings.file_format = "HDR"
    sc.render.filepath = str(out / filename)
    bpy.ops.render.render(scene=sc.name, write_still=True)
    destroy(sc)
