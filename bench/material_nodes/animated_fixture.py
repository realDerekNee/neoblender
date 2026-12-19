"""Create a Blender animation with varying connected sockets and displaced geometry."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expanded import build

sc = build("Displacement")
ob = bpy.context.object
nt = ob.active_material.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
wave = next(n for n in nt.nodes if n.type == "TEX_WAVE")
disp = next(n for n in nt.nodes if n.type == "DISPLACEMENT")
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.025, 0.07, 0.16, 1)
ramp.color_ramp.elements[1].color = (0.95, 0.33, 0.058, 1)
nt.links.new(wave.outputs["Fac"], ramp.inputs[0])
nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
bsdf.inputs["Metallic"].default_value = 0.43
sc.frame_start, sc.frame_end = 1, 12
sc.render.resolution_x = sc.render.resolution_y = 192
sc.render.fps = 12
for frame, phase, scale, roughness in [(1, 0, 0.04, 0.14), (6, 2.8, 0.24, 0.44), (12, 6.2, 0.08, 0.23)]:
    for socket, value in [
        (wave.inputs["Phase Offset"], phase),
        (disp.inputs["Scale"], scale),
        (bsdf.inputs["Roughness"], roughness),
    ]:
        socket.default_value = value
        socket.keyframe_insert("default_value", frame=frame)
    ob.rotation_euler.z = phase * 0.18
    ob.keyframe_insert("rotation_euler", frame=frame)
sc.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[-1]).resolve()))
