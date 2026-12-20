"""Blender CPU control. Check material-only and linked-safe full hosts against serial UV tiles."""
import json
from pathlib import Path
import sys

import bpy

root = Path(sys.argv[sys.argv.index("--")+1]).resolve()
root.mkdir()
bench = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(bench / "first_frame"), str(bench / "production"), str(bench.parent / "interop/web")]
from layer_charts import Charts
sys.argv[sys.argv.index("--")+1] = json.dumps(dict(out=str(root), height=32))
from materials import Materials

sc = bpy.context.scene
sc.frame_set(1)
mat = bpy.data.materials.new("Probe")
mat.use_nodes = True
mat.use_fake_user = True
tree = mat.node_tree
node = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
color = tree.nodes.new("ShaderNodeRGB")
color.outputs[0].default_value = (0.15, .35, .6, 1)
tree.links.new(color.outputs[0], node.inputs["Base Color"])
bpy.ops.wm.save_as_mainfile(filepath=str(root/"control.blend"))
mats = Materials()
mats.table[mat.name_full] = {}
for _ in range(17):
    mats.tile(mat, node.inputs["Base Color"], "Color")
assert mats.bake(sc) == 4
for frame, mode in ((1, "material"), (2, "full")):
    sc.frame_set(frame)
    bpy.ops.wm.save_as_mainfile(filepath=str(root/(mode+".blend")))
    folder = root/mode
    folder.mkdir()
    with Charts() as workers:
        workers.start(bpy, sc, None, folder, 32)
        assert workers.mode == mode
        workers.submit(mats)
        result = {}
        assert workers.finish(mats, result)
        assert result["chart_profile"]["pages"] == 2
    for i in range(2):
        name = f"tiles{i}.tga"
        assert (root/name).read_bytes() == (folder/name).read_bytes()
    print("UV_MATCH", mode, 2, flush=True)
