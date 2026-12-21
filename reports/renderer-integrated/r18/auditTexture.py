"""Read only dependency graphs. No scene rendering or save."""
import bpy,sys,json
from pathlib import Path
src=sys.argv[sys.argv.index('--')+1]
bpy.ops.wm.open_mainfile(filepath=src,load_ui=False,use_scripts=False)
from collections import Counter
counter=Counter()
for mat in bpy.data.materials:
    if not mat.node_tree:continue
    for n in mat.node_tree.nodes:
        if not n.type.startswith("TEX_"):continue
        counter[n.type]+=1
        if n.type in ("TEX_COORD","TEX_IMAGE","TEX_GRADIENT","TEX_WHITE_NOISE") or n.inputs.get("Scale"):continue
        if not any(o.is_linked for o in n.outputs):continue
        print("ODD",mat.name,n.type,n.name,n.mute,[(z.name,z.is_linked) for z in n.inputs],getattr(n,"image",None),getattr(n,"projection",None),getattr(n,"interpolation",None))
print("PROBE_OK",counter)
