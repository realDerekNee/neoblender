"""Inspect input socket types only. No image, timing or scene edits."""
import json, sys, bpy
from pathlib import Path
src=Path(sys.argv[-1]).resolve()
for key in json.loads((src/'registry.json').read_text())['untuned']:
    entry=json.loads((src/'huge'/key/'input.json').read_text())['source']
    path=src.parents[3]/'.scene-library/dl'/entry['source']
    print('GRAPH',key,flush=True)
    assert bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)=={'FINISHED'}
    s=bpy.context.scene
    if s.compositing_node_group:
        for n in s.compositing_node_group.nodes:
            if n.type=="R_LAYERS":
                print("PASS",n.layer,[(o.name,[l.to_node.type for l in o.links]) for o in n.outputs if o.links], flush=True)
    for m in bpy.data.materials:
        if not m.node_tree: continue
        if any(n.type=="OUTPUT_MATERIAL" and n.inputs[0].is_linked and n.inputs[1].is_linked for n in m.node_tree.nodes):
            print("MIXED", m.name, [(n.type,[(i.name,"linked" if i.is_linked else tuple(i.default_value) if i.type in ("RGBA","VECTOR") else i.default_value) for i in n.inputs if i.enabled]) for n in m.node_tree.nodes if n.type.startswith("VOLUME")],[(ob.type,len(ob.material_slots),len(ob.data.vertices) if ob.type=="MESH" else 0,ob.library is not None) for ob in s.objects if any(slot.material==m for slot in ob.material_slots)][:10])
