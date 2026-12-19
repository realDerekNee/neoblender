"""Measure the rendered dependency graph without tracing rays or expanding instances."""

import json
import sys
from collections import Counter
from pathlib import Path

import bpy


def census(dg):
    counts = Counter()
    instances = Counter()
    expanded = Counter()
    unique = {}
    skipped = Counter()
    for i in dg.object_instances:
        if not i.show_self:
            continue
        o = i.object
        counts[o.type] += 1
        if o.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
            continue
        key = o.data.as_pointer()
        if key not in unique:
            if o.type == "MESH":
                unique[key] = len(o.data.loop_triangles)
            else:
                try:
                    m = o.to_mesh()
                    unique[key] = len(m.loop_triangles) if m else 0
                finally:
                    o.to_mesh_clear()
        instances[o.name] += 1
        expanded[o.name] += unique[key]
        if not o.visible_camera:
            skipped["invisible_to_primary"] += unique[key]
    return {
        "layer": dg.view_layer.name,
        "objects": counts,
        "triangles": sum(expanded.values()),
        "unique_triangles": sum(unique.values()),
        "visibility": skipped,
        "largest": [(name, n, instances[name]) for name, n in expanded.most_common(15)],
    }


class Counts(bpy.types.RenderEngine):
    bl_idname = "NB_LAYER_COUNTS"
    bl_label = "Layer census"

    def render(self, dg):
        assert dg.mode == "RENDER"
        stats = census(dg)
        results.append(stats)
        print(
            "LAYER",
            stats["layer"],
            stats["triangles"],
            stats["unique_triangles"],
            flush=True,
        )
        out.write_text(json.dumps(results, indent=2))
        self.end_result(self.begin_result(0, 0, 1, 1))


results = []
out = Path(sys.argv[sys.argv.index("--") + 1])
s = bpy.context.scene
r = s.render
r.use_border = r.use_single_layer = r.use_sequencer = r.use_compositing = False
r.resolution_x, r.resolution_y, r.resolution_percentage = 160, 80, 100
r.image_settings.media_type = "IMAGE"
bpy.utils.register_class(Counts)
r.engine = Counts.bl_idname
bpy.ops.render.render(scene=s.name)
assert sorted(v["layer"] for v in results) == sorted(l.name for l in s.view_layers if l.use)
