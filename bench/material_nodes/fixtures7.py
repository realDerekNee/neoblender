"""Reproduce group normals, clipped media and clamped transparent glass.

Run in a fresh Blender process with -- ref|capture DIR [NAME ...].
The references and the snapshot are independent draws from the same setup.
"""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import capture, references, setup

CASES = ("bump", "shell", "atmosphere", "combo")


def fixture(name):
    sc = setup("Simple")
    sc.render.engine = "CYCLES"
    obj = next(o for o in sc.objects if o.type == "MESH")
    obj.name = "Primary"
    material = obj.data.materials[0]
    graph = material.node_tree
    graph.nodes.clear()
    end = graph.nodes.new("ShaderNodeOutputMaterial")

    if name == "bump":
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_plane_add(size=3)
        plane = bpy.context.object
        plane.data.materials.append(material)
        plane.rotation_euler = sc.camera.rotation_euler
        # A group input forwards vector zero with an unused fourth lane of 1.
        group = bpy.data.node_groups.new("Group with unconnected Normal", "ShaderNodeTree")
        group.interface.new_socket(name="Normal", in_out="INPUT", socket_type="NodeSocketVector")
        group.interface.new_socket(name="Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
        inp = group.nodes.new("NodeGroupInput")
        out = group.nodes.new("NodeGroupOutput")
        bsdf = group.nodes.new("ShaderNodeBsdfDiffuse")
        group.links.new(inp.outputs[0], bsdf.inputs["Normal"])
        group.links.new(bsdf.outputs[0], out.inputs[0])
        instance = graph.nodes.new("ShaderNodeGroup")
        instance.node_tree = group
        graph.links.new(instance.outputs[0], end.inputs["Surface"])
        noise = graph.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 9.0
        noise.inputs["Detail"].default_value = 0
        disp = graph.nodes.new("ShaderNodeDisplacement")
        disp.inputs["Scale"].default_value = 0.04
        graph.links.new(noise.outputs["Fac"], disp.inputs["Height"])
        graph.links.new(disp.outputs[0], end.inputs["Displacement"])
        material.displacement_method = "BUMP"
    elif name == "shell":
        # The camera is inside. Only a portion of the exit fits inside clip_end.
        obj.scale = (9,) * 3
        scatter = graph.nodes.new("ShaderNodeVolumeScatter")
        scatter.inputs["Color"].default_value = (0.4, 0.8, 0.2, 1.0)
        scatter.inputs["Density"].default_value = 0.15
        graph.links.new(scatter.outputs[0], end.inputs["Volume"])
        sc.camera.data.clip_end = 14.09
        sc.cycles.volume_bounces = 0
        for light in list(sc.objects):
            if light.type == "LIGHT":
                bpy.data.objects.remove(light, do_unlink=True)
        bpy.ops.object.light_add(type="SUN")
        sun = bpy.context.object.data
        sun.energy = 4
        sun.angle = 0.0
        sun.use_shadow = False
        sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
    elif name == "atmosphere":
        diffuse = graph.nodes.new("ShaderNodeBsdfDiffuse")
        graph.links.new(diffuse.outputs[0], end.inputs["Surface"])
        world = sc.world.node_tree
        scatter = world.nodes.new("ShaderNodeVolumeScatter")
        scatter.inputs["Density"].default_value = 0.04
        world.links.new(scatter.outputs[0], world.nodes["World Output"].inputs["Volume"])
        sc.cycles.volume_bounces = 0
    elif name == "combo":
        # Two shells around one point light. Add Shader leaves full weight
        # on both lobes, which matters when clamping individual paths.
        glass = graph.nodes.new("ShaderNodeBsdfGlass")
        glass.distribution = "BECKMANN"
        glass.inputs["Roughness"].default_value = 0.6
        clear = graph.nodes.new("ShaderNodeBsdfTransparent")
        add = graph.nodes.new("ShaderNodeAddShader")
        graph.links.new(glass.outputs[0], add.inputs[0])
        graph.links.new(clear.outputs[0], add.inputs[1])
        graph.links.new(add.outputs[0], end.inputs["Surface"])
        sc.cycles.sample_clamp_indirect = 1.5
        sc.cycles.blur_glossy = 0.5
        obj.scale = (0.97,) * 3
        bpy.ops.mesh.primitive_uv_sphere_add(segments=80, ring_count=48)
        outer = bpy.context.object
        outer.data.materials.append(material)
        for polygon in outer.data.polygons:
            polygon.use_smooth = True
        bpy.ops.object.light_add(type="POINT")
        lamp = bpy.context.object.data
        lamp.energy = 130
        lamp.shadow_soft_size = 0.22
        sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.05
    else:
        raise ValueError(name)
    return sc


if __name__ == "__main__":
    mode, folder, *names = sys.argv[sys.argv.index("--") + 1 :]
    for name in names or CASES:
        scene = fixture(name)
        dest = Path(folder).resolve() / name
        dest.mkdir(exist_ok=True, parents=True)
        if mode == "ref":
            references(scene, dest, 64, 128)
        elif mode == "capture":
            capture(dest, 128)
        else:
            raise ValueError(mode)
