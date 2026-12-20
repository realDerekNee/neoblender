"""Translate active Cycles closures. Evaluate connected appearance inputs on unlit UV tiles.
No camera-space shading, irradiance, shadow or beauty pass enters this conversion.
"""

import math
import time

import bpy
from config import job, out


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


def voronoi_bump(n):
    """Recognize an F1 height field driving both Principled roughness inputs."""
    bump = source(n.inputs.get("Normal"))
    if (
        not bump
        or bump.type != "BUMP"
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
    # Optional Layer Weight Fresnel times a scalar drives specular IOR level.
    blend, gain = 0.0, 0.0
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
    return [params + [blend], [*rough, *coat], [gain, 0.0, 0.0, 0.0]]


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


def constant_mix_color(sock):
    """Fold a Mix Color only when every contributing input is constant."""
    mix = source(sock)
    if (not mix or mix.type != "MIX" or mix.data_type != "RGBA"
            or mix.blend_type != "MIX" or mix.mute):
        return None
    inputs = [i for i in mix.inputs if i.enabled]
    if len(inputs) != 3 or inputs[0].is_linked or inputs[0].type != "VALUE":
        return None
    factor, a, b = inputs
    t = float(factor.default_value)
    if mix.clamp_factor:
        t = min(max(t, 0.), 1.)
    # The unused socket may be an image, e.g. a switch between emission
    # maps and a uniform lamp color. Never evaluate it at a fake UV.
    if (t != 1. and a.is_linked) or (t != 0. and b.is_linked):
        return None
    rgb = [(1. - t) * x + t * y for x, y in zip(a.default_value[:3], b.default_value[:3])]
    return [min(max(v, 0.), 1.) for v in rgb] if mix.clamp_result else rgb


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
        self.instance_tiles = {}
        self.audit = {}
        self.planes = {}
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
        # The empty input of a Mix Shader contributes zero closure weight.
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
                and not glossy.inputs["Color"].is_linked
                and value(glossy, "Anisotropy", None) == 0
                and not glossy.inputs["Roughness"].is_linked
                and value(diffuse, "Roughness", None) == 0
                and source(diffuse.inputs["Normal"]) == source(glossy.inputs["Normal"])
            ):
                rec["fixed_gloss"] = [
                    *color(glossy.inputs["Color"]),
                    min(1.0, max(0.0, float(n.inputs[0].default_value))),
                ]
                rec["ior"] = 1.0
                if glossy.distribution == "BECKMANN":
                    issues.append("constant Beckmann gloss approximated by GGX")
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
                issues.append("glass ray switches and absorption omitted")
        if n.type == "BSDF_PRINCIPLED":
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
            cell = voronoi_bump(n)
            if cell:
                rec["voronoi"] = cell
                issues.append("object F1 with analytic bump gradient")
            elif n.inputs["Coat Roughness"].is_linked:
                issues.append("linked coat roughness omitted")
            # A flat chart cannot reconstruct the displaced tangent frame.
            # Grazing sheen and linked specular maps amplify this error.
            normal_input = source(n.inputs.get("Normal"))
            displaced_tangent = (
                normal_input
                and normal_input.type == "NORMAL_MAP"
                and any(
                    a.type == "OUTPUT_MATERIAL" and a.is_active_output and a.inputs["Displacement"].is_linked
                    for a in mat.node_tree.nodes
                )
            )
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
            constant = constant_mix_color(emission) if emission.is_linked else None
            if value(n, "Emission Strength", 0) > 0 and (
                constant is not None or not emission.is_linked or source(emission).type in ("RGB", "BLACKBODY")
            ):
                rec.update(
                    emission=constant if constant is not None else color(emission),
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
            issues.append("Chiang fibers, root UV charts, strand hash")
            if value(n, "Offset", 0) != 0 or n.model != "CHIANG" or n.parametrization != "COLOR":
                issues.append("converted to zero-offset Chiang direct color")
            if key in self.hair_grid:
                issues.append("root UV with quantized intercept")
        elif n.type not in ("GROUP", "BSDF_DIFFUSE"):
            issues.append("unsupported closure " + n.type)
        s = n.inputs.get("Base Color") or n.inputs.get("Color")
        if s and s.type == "RGBA":
            rec["base_color"] = color(s)
            if s.is_linked and "base_tile" not in rec and source(s).type not in ("RGB", "BLACKBODY"):
                original = None
                if job.get("source_images") and n.type == "BSDF_PRINCIPLED" and n == active(mat.node_tree, "OUTPUT_MATERIAL"):
                    from source_colors import source_image
                    image = source_image(s)
                    if image:
                        original = job["source_images"].get(image.name_full)
                if original:
                    rec["base_png"] = original
                else:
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
            issues.append("bump omitted")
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
            else:
                issues.append("displacement omitted")
        for a in nodes:
            if "voronoi" in rec and (
                a.type == "TEX_COORD" or (a.type == "LAYER_WEIGHT" and rec["voronoi"][2][0])
            ):
                continue
            if key in self.hair_grid and (
                a.type == "HAIR_INFO" or a.type == "ATTRIBUTE" and a.attribute_name == "surface_uv_coordinate"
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
            if a.type == "TEX_COORD" and any(o.is_linked for o in a.outputs if o.name != "UV"):
                issues.append(
                    "planar object mapping" if key in self.planes else "non-UV coordinates approximated"
                )
        self.audit[key]["approximations"] = sorted(set(issues))
        return key

    def append_specular(self):
        # Append extra scalar inputs last to keep existing atlas slots stable.
        for key, tile in self.specular_tiles:
            self.table[key]["specular_tile"] = len(self.tiles)
            self.tiles.append(tile)
        self.specular_tiles.clear()
        for rec in self.table.values():
            if parent := rec.pop("shadow_source", None):
                if "specular_tile" in self.table[parent]:
                    rec["specular_tile"] = self.table[parent]["specular_tile"]

    def bake(self, source_scene, size=384, *, threads=3, first_page=0, prefix="tiles", crop=None, retain=None, stack=False):
        self.render_ms = 0.
        self.append_specular()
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
        if retain is not None and (integrate or crop is not None or not 1 <= len(self.tiles) <= 16):
            raise ValueError("only complete CPU pages may survive to refinement")
        side = 6 if integrate and use_metal else 4
        if stack and (integrate or retain is not None or crop is not None or not 1 <= len(self.tiles) <= 32):
            raise ValueError("only CPU sheets are supported")
        rows = (len(self.tiles)+3)//4 if stack else side
        batch_size = side * rows
        for start in range(0, len(self.tiles), batch_size):
            batch = self.tiles[start : start + batch_size]
            sc = blank("parameter")
            sc.render.threads = threads
            if integrate and any(field in ("Color", "Specular") for _, _, _, field in batch):
                sc.cycles.samples = 12
                if use_metal:
                    sc.cycles.device = "GPU"
            sc.render.resolution_x = size * side
            sc.render.resolution_y = size * rows
            sc.camera.data.type = "ORTHO"
            sc.camera.data.ortho_scale = float(max(side, rows))
            sc.camera.location = (side / 2, rows / 2, 2.0)
            mats = []
            for i, (mat, name, index, field) in enumerate(batch):
                m = mat.copy()
                if job.get("camera_only_bakes"):
                    m.cycles.emission_sampling = "NONE"
                mats.append(m)
                nt = m.node_tree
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
                if field == "Color" and root and root.type == "MIX_SHADER" and not root.inputs[0].is_linked:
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
                if field in ("Roughness", "Metallic") and sock.type == "VALUE" and src.type == "RGBA":
                    # The emission proxy has a color input. Keep the original
                    # RGB to float link so Cycles evaluates its luminance
                    # before we replicate that scalar into every atlas channel.
                    scalar = nt.nodes.new("ShaderNodeMath")
                    scalar.operation = "ADD"
                    scalar.inputs[1].default_value = 0.0
                    nt.links.new(src, scalar.inputs[0])
                    src = scalar.outputs[0]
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
            if crop is not None:
                if len(batch) != 1 or not 0 <= crop < batch_size:
                    raise ValueError("expected a single chart and a valid page slot")
                x, y = crop % side, crop // side
                obj.location = (x, y, 0.)
                sc.render.use_border = sc.render.use_crop_to_border = True
                sc.render.border_min_x, sc.render.border_max_x = x / side, (x + 1) / side
                sc.render.border_min_y, sc.render.border_max_y = y / side, (y + 1) / side
            if retain is not None:
                # A subsequent upgrade may change the film size, never the
                # atlas order or shader inputs. No rendered pixels are reused.
                sc.render.use_persistent_data = True
            sc.render.filepath = str(out / f"{prefix}{first_page + start // batch_size}.tga")
            before = time.perf_counter()
            bpy.ops.render.render(scene=sc.name, write_still=True)
            elapsed = time.perf_counter() - before
            self.render_ms += elapsed * 1000
            if sc.cycles.device == "GPU":
                # Limit sustained occupancy on the shared display.
                time.sleep(min(elapsed, 0.25))
            if retain is None:
                release_chart(sc, mats)
            else:
                retain.append((sc, mats))
        return side


def release_chart(sc, mats):
    # These short-lived, full atlas scenes own all their planes, camera,
    # and copied shader trees. No linked materials or texture IDs enter
    # the batch. Leave live-edit, hair and retained-chart jobs untouched.
    if job.get("stack_preview") and job.get("camera_only_bakes") and not job.get("keep_charts"):
        objects = list(sc.objects)
        if (len(objects) == len(mats) + 1 and sc.camera in objects
                and all(o == sc.camera or o.type == "MESH" for o in objects)
                and all(o.data.users == 1 and not o.library and not o.data.library for o in objects)
                and all(m.users <= 1 and not m.library for m in mats)):
            bpy.data.batch_remove(ids=(sc, *objects, *(o.data for o in objects), *mats))
            return
    destroy(sc)
    for m in mats:
        bpy.data.materials.remove(m)


def upgrade_chart(sc, path, size=384):
    if sc.cycles.device != "CPU" or not sc.render.use_persistent_data:
        raise ValueError("only the original CPU chart can be upgraded")
    sc.render.resolution_x = sc.render.resolution_y = size * 4
    sc.render.filepath = str(path)
    if bpy.ops.render.render(scene=sc.name, write_still=True) != {"FINISHED"}:
        raise RuntimeError("chart upgrade failed")


def blank(name):
    sc = bpy.data.scenes.new("NB " + name)
    sc.camera = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    sc.collection.objects.link(sc.camera)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    if name == "parameter" and job.get("stack_preview") and job.get("camera_only_bakes"):
        # The atlas uses unlit camera-emission quads, no shader lights.
        sc.cycles.use_light_tree = False
        sc.render.use_compositing = False
        sc.render.use_sequencer = False
        sc.cycles.max_bounces = 0
    sc.cycles.use_adaptive_sampling = sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = job.get("bake_threads", 3)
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
    # This scratch scene has just a camera. World light sampling tables
    # cannot contribute to camera emission. Leave the source world alone.
    copy_world = job.get("camera_only_bakes")
    sc.world = w.copy() if copy_world else w
    if copy_world:
        sc.world.cycles.sampling_method = "NONE"
        temp = sc.world
    sc.camera.data.type = "PANO"
    sc.camera.data.panorama_type = "EQUIRECTANGULAR"
    sc.camera.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    sc.render.resolution_x, sc.render.resolution_y = width, width // 2
    sc.render.image_settings.file_format = "HDR"
    sc.render.filepath = str(out / filename)
    try:
        bpy.ops.render.render(scene=sc.name, write_still=True)
    finally:
        destroy(sc)
        if copy_world:
            bpy.data.worlds.remove(temp)
