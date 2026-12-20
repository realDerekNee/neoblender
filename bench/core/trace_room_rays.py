"""Read the original scene and audit camera rays without a render or a write to the asset."""

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1])
s = bpy.context.scene
s.frame_set(1)
g = bpy.context.evaluated_depsgraph_get()
cam = s.camera.evaluated_get(g)
frame = cam.data.view_frame(scene=s)
print("frame", frame)
hx = max(v[0] for v in frame)
hy = max(v[1] for v in frame)
outlines = {}
for x, y in (
    (577, 32),
    (583, 37),
    (570, 51),
    (562, 35),
    (593, 35),
    (393, 31),
    (579, 85),
):
    p = cam.matrix_world.translation.copy()
    v = Vector(
        (((x + 0.5) / 320.0 - 1.0) * hx, (1.0 - (y + 0.5) / 180.0) * hy, frame[0].z)
    )
    d = (cam.matrix_world.to_3x3() @ v).normalized()
    route = []
    for i in range(10):
        hit, where, normal, index, ob, _mat = s.ray_cast(g, p, d)
        if not hit:
            break
        eo = ob.evaluated_get(g)
        label = str(ob.name)
        m = None
        if index >= 0 and index < len(eo.data.polygons):
            mid = eo.data.polygons[index].material_index
            if mid < len(eo.material_slots):
                m = eo.material_slots[mid].material
        if m and m.node_tree:
            label += f" / {m.name}"
        route.append(
            {
                "object": label,
                "position": list(where),
                "direction": list(d),
                "normal": list(normal),
                "hidden": ob.hide_render,
            }
        )
        p = where + d * 0.0005
    outlines[f"{x},{y}"] = route
out.write_text(json.dumps(outlines, indent=2))
params = []
for seed in [16319, 37447, 57163]:
    s.cycles.seed = seed
    s.frame_set(1)
    params.append(
        {
            "input": seed,
            "evaluated": s.evaluated_get(
                bpy.context.evaluated_depsgraph_get()
            ).cycles.seed,
            "animated": s.cycles.use_animated_seed,
        }
    )
out.with_name("evaluated.json").write_text(json.dumps(params, indent=2))
