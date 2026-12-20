"""Independent Cycles/Metal fixtures for light and distribution changes.

Invoke in a factory-startup Blender process, with -- ref|capture OUT [CASE ...].
"""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expanded import build
from scenes import TINT, capture, references, setup

CASES = (
    "BeckmannGlossy",
    "BeckmannGlass",
    "BeckmannRefraction",
    "Velvet",
    "LightLinear",
    "LightConstant",
    "LightSmooth",
    "CameraWorld",
    "WorldMix",
    "WorldColor",
    "ShadowVisibility",
    "CameraVisibility",
    "GlossyVisibility",
    "IslandRandom",
    "ParticleRandom",
)


def fixture(name):
    if name in ("hair0", "hair1", "hairW"):
        sc = build("Hair")
        if name != "hairW":
            sc.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0
        for index, light in enumerate(sorted(bpy.data.lights, key=lambda l: l.name)):
            if str(index) != name[-1]:
                light.energy = 0
        return sc
    sc = setup("Simple")
    obj = bpy.context.object
    mat = obj.active_material
    mat.name = name
    t = mat.node_tree
    if name.startswith("Beckmann") or name == "Velvet":
        cls = "Sheen" if name == "Velvet" else name.removeprefix("Beckmann")
        shader = t.nodes.new("ShaderNodeBsdf" + cls)
        shader.distribution = "ASHIKHMIN" if name == "Velvet" else "BECKMANN"
        shader.inputs["Color"].default_value = TINT
        shader.inputs["Roughness"].default_value = 0.46
        t.links.new(shader.outputs[0], t.nodes.get("Material Output").inputs[0])
    elif name in ("IslandRandom", "ParticleRandom"):
        island = name == "IslandRandom"
        node = t.nodes.new("ShaderNodeNewGeometry" if island else "ShaderNodeParticleInfo")
        value = node.outputs["Random Per Island" if island else "Random"]
        ramp = t.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.04, 0.09, 0.6, 1)
        ramp.color_ramp.elements[1].color = TINT
        t.links.new(value, ramp.inputs[0])
        t.links.new(ramp.outputs[0], t.nodes.get("Principled BSDF").inputs["Base Color"])
        if island:
            # One evaluated mesh, multiple disconnected sets of ordered edges.
            bpy.ops.object.select_all(action="DESELECT")
            pieces = []
            for i in range(9):
                bpy.ops.mesh.primitive_ico_sphere_add(
                    subdivisions=3, radius=0.275, location=(0.64 * (i % 3 - 1), 0, 0.64 * (i // 3 - 1))
                )
                pieces.append(bpy.context.object)
                pieces[-1].data.materials.append(mat)
            bpy.data.objects.remove(obj, do_unlink=True)
            for ob in pieces:
                ob.select_set(True)
            bpy.ops.object.join()
        else:
            obj.location = (0, 0, -30)
            bpy.ops.mesh.primitive_plane_add(size=1.8, rotation=sc.camera.rotation_euler)
            emitter = bpy.context.object
            emitter.show_instancer_for_render = False
            bpy.ops.object.particle_system_add()
            settings = emitter.particle_systems[-1].settings
            settings.type = "HAIR"
            settings.count = 28
            settings.hair_length = 1
            settings.render_type = "OBJECT"
            settings.instance_object = obj
            settings.particle_size = 0.145
            settings.size_random = 0.3
    elif name.startswith("Light"):
        for light in bpy.data.lights:
            light.use_nodes = True
            nodes = light.node_tree.nodes
            emission = next(n for n in nodes if n.type == "EMISSION")
            falloff = nodes.new("ShaderNodeLightFalloff")
            falloff.inputs["Strength"].default_value = 1.0
            falloff.inputs["Smooth"].default_value = 6.0
            mode = "Quadratic" if name == "LightSmooth" else name.removeprefix("Light")
            light.node_tree.links.new(falloff.outputs[mode], emission.inputs["Strength"])
    elif name == "CameraWorld":
        vis = sc.world.cycles_visibility
        vis.glossy = vis.diffuse = vis.transmission = vis.scatter = False
    elif name in ("WorldMix", "WorldColor"):
        # With no lamps, accidentally using camera rays for both panoramas
        # leaves a black sphere against a black backdrop.
        for light in bpy.data.lights:
            light.energy = 0
        tree = sc.world.node_tree
        path = tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"]
        bg = tree.nodes.get("Background")
        if name == "WorldMix":
            strength = tree.nodes.new("ShaderNodeValue").outputs[0]
            strength.default_value = 1.5
            tree.links.new(strength, bg.inputs["Strength"])
            mix = tree.nodes.new("ShaderNodeMixShader")
            tree.links.new(path, mix.inputs[0])
            tree.links.new(bg.outputs[0], mix.inputs[1])
            tree.links.new(mix.outputs[0], tree.nodes.get("World Output").inputs[0])
        else:
            mix = tree.nodes.new("ShaderNodeMixRGB")
            tree.links.new(path, mix.inputs[0])
            mix.inputs[1].default_value = (0.25, 0.5, 0.75, 1.0)
            mix.inputs[2].default_value = (0.0, 0.0, 0.0, 1.0)
            tree.links.new(mix.outputs[0], bg.inputs[0])
    elif name == "ShadowVisibility":
        # Share a shader with the sphere. Hide the overhead blocker only
        # from shadow rays, leaving camera and secondary visibility alone.
        bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-0.8, -1.3, 1.85))
        bpy.context.object.data.materials.append(mat)
        bpy.context.object.visible_shadow = False
    elif name == "CameraVisibility":
        bpy.ops.mesh.primitive_cube_add(size=0.6, location=sc.camera.location * 0.35)
        bpy.context.object.data.materials.append(mat)
        bpy.context.object.visible_camera = False
    elif name == "GlossyVisibility":
        t.nodes.get("Principled BSDF").inputs["Metallic"].default_value = 0.6
        bpy.data.objects["Area"].visible_glossy = False
    else:
        raise ValueError(name)
    return sc


if __name__ == "__main__":
    mode, root, *names = sys.argv[sys.argv.index("--") + 1 :]
    for name in names or CASES:
        sc = fixture(name)
        out = Path(root).resolve() / name
        out.mkdir(parents=True, exist_ok=True)
        print(name, flush=True)
        if mode == "ref":
            references(sc, out, 64, 128)
        elif mode == "capture":
            capture(out, 128)
            if name in ("WorldMix", "WorldColor"):
                env = json.loads((out / "scene.json").read_text())["environment"]
                assert env["camera_color"] == [0.0, 0.0, 0.0]
                assert "camera_panorama" not in env and Path(env["hdri_path"]).is_file()
        else:
            raise ValueError(mode)
