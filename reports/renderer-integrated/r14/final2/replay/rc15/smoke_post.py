"""A synthetic cube only. Ensure the new adapters never consume a reference frame."""
import bpy
import json
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / "bench/integrated/compat"))
import compositor_entry as post

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.render.resolution_x = scene.render.resolution_y = 160
scene.render.resolution_percentage = 100
tree = bpy.data.node_groups.new("Compatibility smoke", "CompositorNodeTree")
scene.compositing_node_group = tree
layers = tree.nodes.new("CompositorNodeRLayers")
layers.layer = scene.view_layers[0].name
print("SOCKETS", [s.name for s in layers.outputs], flush=True)
for name in ["Image", "Depth", "Environment", "Mist", "Noisy Image"]:
    if layers.outputs.get(name) is not None:
        target = tree.nodes.new("CompositorNodeViewer")
        tree.links.new(layers.outputs[name], target.inputs[0])
cfg=json.loads(sys.argv[-1])
src=Path(cfg["source"])
assert src.is_dir()
z=post.distance_plane(scene,160,160)
assert z.shape==(160,160) and z.max()>1e9 and 1<z[80,80]<200
for name in ("Depth","Environment","Mist"):
    arr=post.approximate(name,z,scene,cfg)
    assert np.isfinite(arr).all() and arr.shape[:2]==(160,160)
    if name=="Mist":assert arr.min()>=0 and arr.max()<=1
assert post.passes(tree)=={0}
assert all(l.from_socket.name=="Image" for l in tree.links if l.from_node.type=="R_LAYERS")
print("SYNTHETIC_COMPOSITOR_OK",flush=True)
