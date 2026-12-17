"""Run: blender -b --factory-startup --python-exit-code 1 --python neoblender_bridge/test_editable_booleans.py"""
import json
import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compiler import _build_mesh, _verify_boolean_mesh, compile_scene
from inspector import inspect_blend


def box(x, y, z, cx=0):
    return {
        "positions": [[cx + x * a, y * b, z * c]
                      for c in (-1, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
        "indices": [[0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [1, 2, 6], [1, 6, 5]],
    }


def volume(obj):
    bpy.context.view_layer.update()
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        return bm.calc_volume()
    finally:
        bm.free()


# Thin planar cap triangles between circular holes can defeat Blender's float
# closest-point calculation even on a direct self-comparison.
rim = [(-0.08, -0.045), (0.0642196387, 0.0260768589), (0.065, 0.026)]
sliver = _build_mesh("thin", {
    "positions": [[x, y, z] for z in (0, 0.008) for x, y in rim],
    "indices": [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0]],
})
_verify_boolean_mesh(sliver, sliver)
bpy.data.meshes.remove(sliver)

# A cut removing the right half. The left half is the independent reference.
step = {"operation": "DIFFERENCE", "offsets": [[1, 0, 0]], "tool": box(1, 2, 2)}
scene = {
    "objects": {"plate": {"mesh_id": "plate"}},
    "meshes": {"plate": box(0.5, 1, 1, cx=-0.5)},
    "editable_booleans": {"plate": {"base": box(1, 1, 1), "steps": [step]}},
}
with tempfile.TemporaryDirectory() as tmp:
    blend = str(Path(tmp) / "test.blend")
    glb = Path(tmp) / "test.glb"
    stats = compile_scene(scene)
    assert not stats["editable_booleans"] and not bpy.data.objects["plate"].modifiers
    stats = compile_scene(scene, out_blend=blend)
    assert stats["editable_booleans"] == {"plate": 1}, stats
    report = inspect_blend(blend, str(glb))
    assert [o["name"] for o in report["objects"]] == ["plate"]
    buf = glb.read_bytes()
    proxy = json.loads(buf[20:20 + int.from_bytes(buf[12:16], "little")])
    assert len(proxy["meshes"]) == 1
    attrs = proxy["meshes"][0]["primitives"][0]["attributes"]
    assert abs(proxy["accessors"][attrs["POSITION"]]["max"][0]) < 1e-5
    plate = bpy.data.objects["plate"]
    cutter = plate.modifiers[0].object
    assert cutter.parent == plate and cutter.hide_render and cutter.hide_get()
    assert math.isclose(volume(plate), 4.0, rel_tol=1e-5)
    cutter.location.x = 1.5
    assert math.isclose(volume(plate), 6.0, rel_tol=1e-5)

    # Moving the cut to the opposite side preserves volume, area and Euler number.
    # Surface validation must reject it and remove ALL temporary tool datablocks.
    step["offsets"] = [[-1, 0, 0]]
    stats = compile_scene(scene, out_blend=blend)
    assert "surface differs" in stats["boolean_fallbacks"]["plate"], stats
    assert len(bpy.data.meshes) == 1 and len(bpy.data.objects) == 1
    assert not bpy.data.objects["plate"].modifiers
    assert math.isclose(volume(bpy.data.objects["plate"]), 4.0, rel_tol=1e-5)
print("Editable Boolean regression passed")
