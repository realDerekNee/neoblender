"""Cycles/Metal controls for bounded media, broad sun, and procedural inputs.

Run inside a fresh Blender process with -- ref|capture DIR [NAME ...].
"""

import math
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes import capture, references, setup

CASES = (
    "GlassHiddenShadow",
    "GlassPathShadow",
    "UnassignedColor",
    "UnassignedAlpha",
    "OpaqueGray",
    "OpaqueRGB",
    "AOFactor",
    "InsideAbsorption",
    "InsideScatter",
    "InsideLamp",
    "SpotSoft",
    "SpotDelta",
    "SunWide",
    "SunNarrow",
    "SmoothDistance",
    "SmoothColor",
    "SmoothPosition",
    "HeteroTerrain",
)


def fixture(name):
    if name in ("GlassHiddenShadow", "GlassPathShadow"):
        # The same transmissive boundary is placed in the alpha acceleration
        # structure by two distinct host-side decisions. It must reject its
        # own triangle on departure in both cases.
        sc = setup("Glass")
        ball = bpy.context.object
        ball.active_material.name = name
        if name == "GlassHiddenShadow":
            ball.visible_shadow = False
        else:
            graph = ball.active_material.node_tree
            output = next(n for n in graph.nodes if n.type == "OUTPUT_MATERIAL")
            glass = output.inputs["Surface"].links[0].from_socket
            switch = graph.nodes.new("ShaderNodeMixShader")
            path = graph.nodes.new("ShaderNodeLightPath")
            transparent = graph.nodes.new("ShaderNodeBsdfTransparent")
            graph.links.new(path.outputs["Is Shadow Ray"], switch.inputs[0])
            graph.links.new(glass, switch.inputs[1])
            graph.links.new(transparent.outputs[0], switch.inputs[2])
            graph.links.new(switch.outputs[0], output.inputs["Surface"])
        return sc
    sc = setup("Simple")
    ball = bpy.context.object
    ball.active_material.name = name
    graph = ball.active_material.node_tree
    if name.startswith("Unassigned"):
        tex = graph.nodes.new("ShaderNodeTexImage")
        graph.links.new(tex.outputs[name[10:]], graph.nodes.get("Principled BSDF").inputs["Base Color"])
    elif name in ("OpaqueGray", "OpaqueRGB"):
        # Odd dimensions exercise row padding and RGB loads spanning float4s.
        tex = graph.nodes.new("ShaderNodeTexImage")
        image = bpy.data.images.new(name, width=19, height=13, alpha=True, float_buffer=False)
        image.colorspace_settings.name = "sRGB"
        pixels = []
        for y in range(13):
            for x in range(19):
                a = (3 * x + 5 * y) % 17 / 16.0
                rgb = (a, a, a) if name == "OpaqueGray" else (a, y / 12.0, x / 18.0)
                pixels.extend((*rgb, 1.0))
        image.pixels.foreach_set(pixels)
        image.update()
        tex.image = image
        graph.links.new(tex.outputs["Color"], graph.nodes.get("Principled BSDF").inputs["Base Color"])
    elif name == "AOFactor":
        ao = graph.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Color"].default_value = (0, 0, 0, 1)
        ao.inputs["Distance"].default_value = 0.07
        graph.links.new(ao.outputs["AO"], graph.nodes.get("Principled BSDF").inputs["Base Color"])
    elif name.startswith("Inside"):
        # Point and camera on the same side of the boundary, with an
        # opaque subject in front of the far boundary.
        sc.cycles.volume_bounces = 0
        bpy.ops.mesh.primitive_cube_add(size=18)
        medium = bpy.data.materials.new("Shell")
        medium.use_nodes = True
        bpy.context.object.data.materials.append(medium)
        tree = medium.node_tree
        tree.nodes.clear()
        output = tree.nodes.new("ShaderNodeOutputMaterial")
        scatter = name == "InsideScatter"
        shader = tree.nodes.new("ShaderNodeVolumeScatter" if scatter else "ShaderNodeVolumeAbsorption")
        shader.inputs["Color"].default_value = (0.24, 0.60, 0.84, 1)
        shader.inputs["Density"].default_value = 0.16
        tree.links.new(shader.outputs[0], output.inputs["Volume"])
        if name == "InsideLamp":
            sc.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
        elif not scatter:
            for light in bpy.data.lights:
                light.energy = 0.0
    elif name.startswith(("Sun", "Spot")):
        for light in list(bpy.data.lights):
            bpy.data.lights.remove(light)
        sc.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.0
        bpy.data.objects.remove(ball, do_unlink=True)
        bpy.ops.mesh.primitive_plane_add(size=40)
        material = bpy.data.materials.new("Diffuse")
        material.use_nodes = True
        bpy.context.object.data.materials.append(material)
        tree = material.node_tree
        shader = tree.nodes.new("ShaderNodeBsdfDiffuse")
        shader.inputs["Color"].default_value = (1, 1, 1, 1)
        tree.links.new(shader.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
        sc.camera.location = (0, 0, 4)
        sc.camera.rotation_euler = (0, 0, 0)
        if name.startswith("Spot"):
            # A small blocker casts a soft shadow. Keep the beam, power
            # and color constant while toggling just the source radius.
            bpy.ops.mesh.primitive_cube_add(size=0.19, location=(0, 0, 0.41))
            blocker = bpy.data.materials.new("Black")
            blocker.use_nodes = True
            dark = blocker.node_tree.nodes.new("ShaderNodeBsdfDiffuse")
            dark.inputs["Color"].default_value = (0, 0, 0, 1)
            output = blocker.node_tree.nodes.get("Material Output")
            blocker.node_tree.links.new(dark.outputs[0], output.inputs["Surface"])
            bpy.context.object.data.materials.append(blocker)
            bpy.ops.object.light_add(type="SPOT", location=(-0.42, 0, 1.1))
            lamp = bpy.context.object
            lamp.visible_camera = False
            lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
            lamp.data.energy = 15.0
            lamp.data.spot_size = math.radians(145.9)
            lamp.data.spot_blend = 1.0
            lamp.data.shadow_soft_size = 0.10 if name == "SpotSoft" else 0.0
            lamp.data.color = (0.6038274, 0.4178684, 0.2382553)
            return sc
        bpy.ops.object.light_add(type="SUN")
        sun = bpy.context.object.data
        sun.angle = math.radians(163.83095 if name == "SunWide" else 2)
        sun.energy = math.pi
    elif name.startswith("Smooth") or name == "HeteroTerrain":
        voronoi = name.startswith("Smooth")
        node = graph.nodes.new("ShaderNodeTexVoronoi" if voronoi else "ShaderNodeTexNoise")
        if voronoi:
            node.feature = "SMOOTH_F1"
            node.inputs["Smoothness"].default_value = 0.87
            node.inputs["Detail"].default_value = 0
            channel = name[6:]
        else:
            node.noise_type = "HETERO_TERRAIN"
            node.inputs["Offset"].default_value = 0.52
            node.inputs["Detail"].default_value = 2.25
            channel = "Color"
        graph.links.new(node.outputs[channel], graph.nodes.get("Principled BSDF").inputs["Base Color"])
    else:
        raise ValueError(name)
    return sc


if __name__ == "__main__":
    mode, folder, *names = sys.argv[sys.argv.index("--") + 1 :]
    for name in names or CASES:
        sc = fixture(name)
        d = Path(folder).resolve() / name
        d.mkdir(exist_ok=True, parents=True)
        if mode == "ref":
            references(sc, d, 128, 128)
        elif mode == "capture":
            capture(d, 128)
        else:
            raise ValueError(mode)
