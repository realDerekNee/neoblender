"""Use a fresh background Blender to test the files from agent_delivery.py.

Run this script only via Blender's --python, in a factory session. See docs/AGENT_DELIVERY.md.
"""
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector


def inspect_plate(diameters):
    bpy.context.view_layer.update()
    plate = bpy.data.objects["plate"]
    evaluated = plate.evaluated_get(bpy.context.evaluated_depsgraph_get())
    bm = bmesh.new()
    try:
        bm.from_mesh(evaluated.data)
        bm.transform(evaluated.matrix_world)
        # glTF splits vertices at UV and shading seams.
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
        assert all(e.is_contiguous for e in bm.edges)
        genus = 1 - (len(bm.verts) - len(bm.edges) + len(bm.faces)) / 2
        assert genus == 4, genus
        volume = bm.calc_volume() * 1e9
        expected = 160 * 90 * 8 - sum(16 * math.sin(2 * math.pi / 32) * (d / 2)**2 * 8 for d in diameters)
        assert abs(volume - expected) < 0.1, (volume, expected)
        observed = []
        for (x, y), d in zip([(-65, -30), (-65, 30), (65, -30), (65, 30)], diameters):
            distances = [math.hypot(v.co.x * 1000 - x, v.co.y * 1000 - y) for v in bm.verts]
            # Intersections can add more vertices along edges of the 32-gon.
            ring = [r for r in distances if r < 7]
            assert min(ring) >= (d / 2) * math.cos(math.pi / 32) - 0.0001
            assert sum(abs(r - d / 2) < 0.0001 for r in ring) >= 32
            measured = 2 * max(ring)
            assert abs(measured - d) < 0.005, (measured, d)
            observed.append(round(measured, 4))
        return dict(volume_mm3=volume, genus=genus, diameters_mm=observed)
    finally:
        bm.free()


def load_glb(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(path))


def sample_tip(path):
    load_glb(path)
    tip = bpy.data.objects["gripper"]
    points = []
    for i in range(61):
        bpy.context.scene.frame_set(i)
        ev = tip.evaluated_get(bpy.context.evaluated_depsgraph_get())
        # The mesh center, not the imported object's origin, is 30 mm past the forearm.
        center = ev.matrix_world @ (sum((Vector(v) for v in ev.bound_box), Vector()) / 8)
        joint = center - ev.matrix_world.to_3x3() @ Vector((0, 0.03, 0))
        points.append(list(joint))
    assert len(set(map(tuple, points))) > 55, path
    targets = [(0, 0.65, 1.25), (0.55, 0.65, 0.42), (-0.50, 0.70, 1.05)]
    errors = [math.dist(p, t) * 1000 for p, t in zip(points[::30], targets)]
    assert max(errors) < 0.01, (path, errors)
    return points, max(errors)


def check(out):
    bpy.ops.wm.open_mainfile(filepath=str(out / "editable.blend"), load_ui=False)
    plate = bpy.data.objects["plate"]
    assert len(plate.modifiers) == 4
    for mod in plate.modifiers:
        assert mod.type == "BOOLEAN" and mod.operation == "DIFFERENCE"
        assert mod.object.parent == plate and mod.object.hide_render and mod.object.hide_get()
    report = dict(before=inspect_plate([8] * 4))
    plate.modifiers[0].object.scale = (1.25, 1.25, 1)
    report["edited"] = inspect_plate([10, 8, 8, 8])
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "edited.blend"))
    bpy.ops.wm.open_mainfile(filepath=str(out / "edited.blend"), load_ui=False)
    report["reopened"] = inspect_plate([10, 8, 8, 8])
    for name in ("plate", "proxy"):
        load_glb(out / (name + ".glb"))
        assert len([o for o in bpy.context.scene.objects if o.type == 'MESH']) == 2
        report[name] = inspect_plate([8] * 4)
    reference = None
    for name in ("arm", "arm-mcp", "arm-wasm"):
        path = out / (name + ".glb")
        if name == "arm-wasm" and not path.exists():
            continue
        points, error = sample_tip(path)
        if reference is None:
            reference = points
        delta = max(math.dist(a, b) for a, b in zip(reference, points)) * 1000
        assert delta < 0.01, (name, delta)
        report[name] = dict(first_middle_last=points[::30], frames=len(points),
                            max_difference_mm=delta, max_waypoint_error_mm=error)
    (out / "blender-audit.json").write_text(json.dumps(report, indent=2))
    print("Blender delivery checks passed")


if __name__ == "__main__":
    check(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
