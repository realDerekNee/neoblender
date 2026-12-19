"""Translate active Cycles closures. Evaluate connected appearance inputs on unlit UV tiles.
No camera-space shading, irradiance, shadow or beauty pass enters this conversion.
"""

import math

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
        self.audit = {}
        self.planes = {}
        self.hair_grid = set()

    def tile(self, mat, sock, field):
        i = len(self.tiles)
        self.tiles.append((mat.original, sock.node.name, list(sock.node.inputs).index(sock), field))
        return i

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
        if n.type in ("ADD_SHADER", "MIX_SHADER"):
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
                        chord_radius=[v * scale for v in n.inputs["Subsurface Radius"].default_value],
                        chord_weight=weight,
                    )
                    issues.append("single chord direct scattering instead of random walk")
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
            spec = n.inputs.get("Specular IOR Level")
            if spec and spec.is_linked:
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
                issues.append("sheen omitted")
            if value(n, "Emission Strength", 0) > 0 and not n.inputs["Emission Color"].is_linked:
                rec.update(
                    emission=color(n.inputs["Emission Color"]),
                    emission_strength=value(n, "Emission Strength", 0),
                )
            for field in ("Roughness", "Metallic"):
                if n.inputs[field].is_linked:
                    rec[field.lower()] = 1.0
                    rec[field.lower() + "_tile"] = self.tile(mat, n.inputs[field], field)
        elif n.type == "BSDF_GLASS":
            rec.update(transmission=1.0, roughness=value(n, "Roughness", 0), ior=value(n, "IOR", 1.45))
        elif n.type == "BSDF_GLOSSY":
            rec.update(metallic=1.0, roughness=value(n, "Roughness", 0.25))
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
            rec.update(fiber=True)
            issues.append("cylindrical diffuse fiber on ribbons")
            if key in self.hair_grid:
                issues.append("root UV with quantized intercept")
        elif n.type not in ("GROUP", "BSDF_DIFFUSE"):
            issues.append("unsupported closure " + n.type)
        s = n.inputs.get("Base Color") or n.inputs.get("Color")
        if s and s.type == "RGBA":
            rec["base_color"] = color(s)
            if s.is_linked and source(s).type not in ("RGB", "BLACKBODY"):
                rec["base_tile"] = self.tile(mat, s, "Color")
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
        elif "BUMP" in self.audit[key]["nodes"]:
            issues.append("bump omitted")
        if any(
            a.type == "OUTPUT_MATERIAL" and a.is_active_output and a.inputs["Displacement"].is_linked
            for a in mat.node_tree.nodes
        ):
            issues.append("displacement omitted")
        for a in nodes:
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

    def bake(self, size=384):
        # Small batches limit texture residency even for 4K libraries.
        for start in range(0, len(self.tiles), 16):
            batch = self.tiles[start : start + 16]
            sc = blank("parameter")
            sc.render.resolution_x = size * 4
            sc.render.resolution_y = size * 4
            sc.camera.data.type = "ORTHO"
            sc.camera.data.ortho_scale = 4.0
            sc.camera.location = (2.0, 2.0, 2.0)
            mats = []
            for i, (mat, name, index, field) in enumerate(batch):
                m = mat.copy()
                mats.append(m)
                nt = m.node_tree
                sock = nt.nodes[name].inputs[index]
                src = sock.links[0].from_socket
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
                emit = nt.nodes.new("ShaderNodeEmission")
                nt.links.new(src, emit.inputs[0])
                nt.links.new(emit.outputs[0], nt.nodes.new("ShaderNodeOutputMaterial").inputs[0])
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
                obj.location = (i % 4, i // 4, 0.0)
            sc.view_settings.view_transform = "Standard"
            sc.render.image_settings.file_format = "PNG"
            sc.render.image_settings.color_mode = "RGB"
            sc.render.filepath = str(out / f"tiles{start // 16}.png")
            bpy.ops.render.render(scene=sc.name, write_still=True)
            destroy(sc)
            for m in mats:
                bpy.data.materials.remove(m)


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
    bg = active(w.node_tree, "OUTPUT_WORLD") if w else None
    if not bg:
        return dict(bg_color=list(w.color) if w else [0.0] * 3, strength=1.0)
    if bg.type == "MIX_SHADER" and source(bg.inputs[0]) and source(bg.inputs[0]).type == "LIGHT_PATH":
        if bg.inputs[0].links[0].from_socket.name == "Is Camera Ray":
            bg = source(bg.inputs[1])
    if (
        bg.type == "BACKGROUND"
        and not bg.inputs[1].is_linked
        and (not bg.inputs[0].is_linked or source(bg.inputs[0]).type in ("RGB", "BLACKBODY"))
    ):
        return dict(bg_color=color(bg.inputs[0]), strength=bg.inputs[1].default_value)
    sc = blank("world")
    sc.world = w
    sc.camera.data.type = "PANO"
    sc.camera.data.panorama_type = "EQUIRECTANGULAR"
    sc.camera.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    sc.render.resolution_x, sc.render.resolution_y = 1024, 512
    sc.render.image_settings.file_format = "HDR"
    sc.render.filepath = str(out / "world.hdr")
    bpy.ops.render.render(scene=sc.name, write_still=True)
    destroy(sc)
    return dict(hdri_path=str(out / "world.hdr"), strength=1.0, bg_color=[0.0] * 3)
