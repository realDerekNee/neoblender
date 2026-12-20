"""Run with Blender in background factory mode. No rendering required."""
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from height_fields import evaluate


def check():
    mat = bpy.data.materials.new("Constant propagation")
    mat.use_nodes = True
    graph = mat.node_tree
    rgb = graph.nodes.new("ShaderNodeRGB")
    value = (0.735, 0.281, 0.019, 0.87)
    rgb.outputs[0].default_value = value
    dest = next(n for n in graph.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]
    graph.links.new(rgb.outputs[0], dest)
    samples = ({}, np.zeros((3, 3)), np.eye(3), np.array([[2, 0, 1]]), None)
    cache = {}
    try:
        val = evaluate(bpy.context.scene, mat, samples, cache, [(dest, ())])
        np.testing.assert_allclose(val[0, 0, :, :3], np.tile(value[:3], (3, 1)), atol=1.e-6)
        field = next(n for n in cache[mat].nodes if n.bl_idname == "FunctionNodeInputColor")
        np.testing.assert_allclose(field.value[:], value, atol=1.e-6)
        print("COLOR CONSTANT OK", tuple(val[0, 0, 0, :3]))
    finally:
        for tree in cache.values():
            bpy.data.node_groups.remove(tree)
        bpy.data.materials.remove(mat)


if __name__ == "__main__":
    check()
