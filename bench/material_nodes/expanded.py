"""Controlled Blender fixtures for advanced nodes and a keyframed material."""

import math
import sys
import traceback
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import BLUE, TINT, capture, references, setup

TESTS = """Hair PrincipledHair PrincipledVolume Absorption Scatter VolumeEmission Toon SheenBSDF Holdout
LightPath AO Bevel Wireframe Tangent UVMap ColorAttribute CameraData LightFalloff
RGBCurves HueSaturation BrightContrast Gamma Invert MapRange Clamp Blackbody Wavelength
Sky Environment Gabor IES NestedGroup Displacement ConstantGraph""".split()


def nested():
    tree = bpy.data.node_groups.new("Inner", "ShaderNodeTree")
    for t in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Color", in_out=t, socket_type="NodeSocketColor")
    source = tree.nodes.new("NodeGroupInput")
    output = tree.nodes.new("NodeGroupOutput")
    gamma = tree.nodes.new("ShaderNodeGamma")
    gamma.inputs[1].default_value = 1.8
    tree.links.new(source.outputs[0], gamma.inputs[0])
    tree.links.new(gamma.outputs[0], output.inputs[0])
    outer = bpy.data.node_groups.new("Outer", "ShaderNodeTree")
    outer.interface.new_socket(name="Tint", in_out="INPUT", socket_type="NodeSocketColor")
    outer.interface.new_socket(name="BSDF", in_out="OUTPUT", socket_type="NodeSocketShader")
    source = outer.nodes.new("NodeGroupInput")
    output = outer.nodes.new("NodeGroupOutput")
    group = outer.nodes.new("ShaderNodeGroup")
    group.node_tree = tree
    shader = outer.nodes.new("ShaderNodeBsdfDiffuse")
    outer.links.new(source.outputs[0], group.inputs[0])
    outer.links.new(group.outputs[0], shader.inputs[0])
    outer.links.new(shader.outputs[0], output.inputs[0])
    return outer


def build(name):
    sc = setup("Simple")
    ball = bpy.context.object
    mat = ball.active_material
    mat.name = name
    tree = mat.node_tree
    p = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
    link = tree.links.new

    def add(kind, **values):
        node = tree.nodes.new("ShaderNode" + kind)
        for key, v in values.items():
            s = node.inputs[key.replace("_", " ")]
            if isinstance(v, bpy.types.NodeSocket):
                link(v, s)
            else:
                s.default_value = v
        return node

    xyz = add("TexCoord").outputs["Generated"]
    x = add("SeparateXYZ", Vector=xyz).outputs[0]
    color = p.inputs["Base Color"]

    def set_color(value):
        link(value, color)

    if name in ("Hair", "PrincipledHair"):
        # A comb of curved strands, with a real surface behind the fibers.
        ball.scale = (0.78, 0.78, 0.78)
        ball.location = (0, 0.6, 0)
        ball.data.materials.clear()
        backing = bpy.data.materials.new("Backing")
        backing.use_nodes = True
        backing.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
            0.05,
            0.04,
            0.04,
            1,
        )
        ball.data.materials.append(backing)
        strands = bpy.data.hair_curves.new("Comb")
        count, steps = 160, 12
        strands.add_curves([steps] * count)
        hair = bpy.data.objects.new("Comb", strands)
        sc.collection.objects.link(hair)
        strands.materials.append(mat)
        if not strands.attributes.get("radius"):
            strands.attributes.new("radius", "FLOAT", "POINT")
        strands.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
        for i in range(count):
            f = i / (count - 1)
            strands.attributes["surface_uv_coordinate"].data[i].vector = (f, 0.5)
            for j in range(steps):
                t = j / (steps - 1)
                pt = strands.points[i * steps + j]
                pt.position = (
                    1.55 * (f - 0.5) + 0.12 * math.sin(5 * t + f),
                    -0.39 + 0.24 * t,
                    1.52 * (t - 0.5),
                )
                pt.radius = 0.005 * (1 - 0.75 * t)
        sc.cycles_curves.shape = "THICK"
        shader = add("BsdfHairPrincipled" if name == "PrincipledHair" else "BsdfHair", Color=TINT, Offset=0)
        if name == "PrincipledHair":
            shader.model = "CHIANG"
            shader.parametrization = "COLOR"
            shader.inputs["Random Roughness"].default_value = 0
        else:
            shader.component = (
                "Reflection"
                if "Reflection" in shader.bl_rna.properties["component"].enum_items.keys()
                else "REFLECTION"
            )
        link(shader.outputs[0], output.inputs[0])
    elif name == "VolumeEmission":
        tree.links.remove(output.inputs[0].links[0])
        ray = add("LightPath")
        times = add("Math")
        times.operation = "MULTIPLY"
        link(ray.outputs["Is Camera Ray"], times.inputs[0])
        times.inputs[1].default_value = 0.15
        emission = add("Emission", Color=TINT, Strength=times.outputs[0])
        link(emission.outputs[0], output.inputs["Volume"])
    elif name in ("PrincipledVolume", "Absorption", "Scatter"):
        tree.links.remove(output.inputs[0].links[0])
        kind = {
            "PrincipledVolume": "VolumePrincipled",
            "Scatter": "VolumeScatter",
            "Absorption": "VolumeAbsorption",
        }[name]
        v = add(kind, Color=(0.64, 0.36, 0.13, 1), Density=0.8)
        if name == "PrincipledVolume":
            v.inputs["Density Attribute"].default_value = ""
            v.inputs["Emission Strength"].default_value = 0.055
            v.inputs["Emission Color"].default_value = BLUE
        link(v.outputs[0], output.inputs["Volume"])
    elif name in ("Toon", "SheenBSDF", "Holdout"):
        shader = (
            add("BsdfToon", Color=TINT, Size=0.57, Smooth=0.2)
            if name == "Toon"
            else add("BsdfSheen", Color=BLUE, Roughness=0.47)
            if name == "SheenBSDF"
            else add("Holdout")
        )
        link(shader.outputs[0], output.inputs[0])
    elif name == "LightPath":
        f = add("LightPath").outputs["Is Camera Ray"]
        set_color(add("MixRGB", Fac=f, Color1=BLUE, Color2=TINT).outputs[0])
    elif name == "AO":
        set_color(add("AmbientOcclusion", Color=TINT, Distance=1).outputs[0])
        bpy.ops.mesh.primitive_plane_add(size=5, location=(0, 0, -1.01))
    elif name == "Bevel":
        ball.hide_render = True
        bpy.ops.mesh.primitive_cube_add(size=1.28)
        bpy.context.object.data.materials.append(mat)
        link(add("Bevel", Radius=0.08).outputs[0], p.inputs["Normal"])
    elif name == "Wireframe":
        wire = add("Wireframe", Size=0.009)
        set_color(add("MixRGB", Fac=wire.outputs[0], Color1=TINT, Color2=BLUE).outputs[0])
    elif name == "Tangent":
        tangent = add("Tangent")
        tangent.direction_type = "UV_MAP"
        p.inputs["Anisotropic"].default_value = 0.9
        p.inputs["Metallic"].default_value = 0.93
        link(tangent.outputs[0], p.inputs["Tangent"])
    elif name == "UVMap":
        uv = add("UVMap")
        uv.uv_map = ball.data.uv_layers.active.name
        set_color(uv.outputs[0])
    elif name == "ColorAttribute":
        layer = ball.data.color_attributes.new(name="paint", type="FLOAT_COLOR", domain="POINT")
        for v, s in zip(ball.data.vertices, layer.data):
            s.color = (*(0.5 + u * 0.38 for u in v.co), 1.0)
        n = add("VertexColor")
        n.layer_name = "paint"
        set_color(n.outputs[0])
    elif name == "CameraData":
        set_color(
            add(
                "MapRange", Value=add("CameraData").outputs["View Distance"], From_Min=4.4, From_Max=5.5
            ).outputs[0]
        )
    elif name == "LightFalloff":
        set_color(add("LightFalloff", Strength=0.88, Smooth=16).outputs["Quadratic"])
    elif name == "RGBCurves":
        n = add("RGBCurve", Color=xyz)
        n.mapping.initialize()
        n.mapping.curves[3].points.new(0.5, 0.26)
        n.mapping.update()
        set_color(n.outputs[0])
    elif name == "HueSaturation":
        set_color(add("HueSaturation", Color=xyz, Hue=0.26, Saturation=0.73, Value=0.83).outputs[0])
    elif name == "BrightContrast":
        set_color(add("BrightContrast", Color=xyz, Brightness=0.11, Contrast=0.48).outputs[0])
    elif name == "Gamma":
        set_color(add("Gamma", Color=xyz, Gamma=2.25).outputs[0])
    elif name == "Invert":
        set_color(add("Invert", Color=xyz, Fac=0.75).outputs[0])
    elif name == "MapRange":
        r = add("MapRange", Value=x, From_Min=0.12, From_Max=0.81, To_Min=0.22, To_Max=0.92)
        r.interpolation_type = "SMOOTHERSTEP"
        set_color(r.outputs[0])
    elif name == "Clamp":
        set_color(add("Clamp", Value=x, Min=0.25, Max=0.72).outputs[0])
    elif name in ("Blackbody", "Wavelength"):
        low, high = (2100, 9400) if name == "Blackbody" else (410, 680)
        t = add("MapRange", Value=x, To_Min=low, To_Max=high)
        n = add(name)
        link(t.outputs[0], n.inputs[0])
        set_color(n.outputs[0])
    elif name in ("Sky", "Environment"):
        w = sc.world.node_tree
        t = w.nodes.new("ShaderNodeTex" + name)
        if name == "Environment":
            t.image = bpy.data.images.load(str(Path(__file__).with_name("pattern.png")))
        else:
            t.sun_disc = False
        bg = w.nodes.get("Background")
        w.links.new(t.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = 0.38
    elif name == "Gabor":
        n = add("TexGabor", Vector=xyz, Scale=3.25, Frequency=2.2, Anisotropy=0.65)
        n.gabor_type = "2D"
        set_color(n.outputs["Value"])
    elif name == "IES":
        n = add("TexIES", Vector=add("NewGeometry").outputs["Normal"], Strength=0.1)
        n.mode = "INTERNAL"
        n.ies = bpy.data.texts.new("studio.ies")
        n.ies.write(
            "IESNA:LM-63-1995\nTILT=NONE\n1 1000 1 7 1 1 2 0 0 0\n1 1 10\n0 30 60 90 120 150 180\n0\n20 15 10 6 5 3 1\n"
        )
        set_color(n.outputs[0])
    elif name == "NestedGroup":
        group = add("Group")
        group.node_tree = nested()
        link(xyz, group.inputs["Tint"])
        link(group.outputs[0], output.inputs[0])
    elif name == "Displacement":
        mat.displacement_method = "DISPLACEMENT"
        wave = add("TexWave", Vector=xyz, Scale=1.1)
        disp = add("Displacement", Height=wave.outputs["Fac"], Scale=0.23, Midlevel=0.5)
        link(disp.outputs[0], output.inputs["Displacement"])
    elif name == "ConstantGraph":
        node = add("RGB")
        node.outputs[0].default_value = TINT
        set_color(node.outputs[0])
    else:
        raise ValueError(name)
    return sc


if __name__ == "__main__":
    mode, root, *names = sys.argv[sys.argv.index("--") + 1 :]
    failures = []
    for name in names or TESTS:
        try:
            print("CASE", name, flush=True)
            d = Path(root).resolve() / name
            d.mkdir(exist_ok=True, parents=True)
            sc = build(name)
            if mode == "ref":
                references(sc, d, 64, 128)
            elif mode == "capture":
                capture(d, 128)
        except Exception:
            traceback.print_exc()
            failures.append(name)
    if failures:
        raise RuntimeError(failures)
