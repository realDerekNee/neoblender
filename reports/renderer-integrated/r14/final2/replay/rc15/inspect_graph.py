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
    def node(n):
        return [n.type,getattr(n,'falloff',''),[(i.name,i.links[0].from_node.type+'.'+i.links[0].from_socket.name if i.is_linked else str(i.default_value)[:42] if hasattr(i,'default_value') else '-') for i in n.inputs if i.enabled][:12]]
    print('WORLD', [node(n) for n in s.world.node_tree.nodes] if s.world and s.world.node_tree else None)
    print('COMPOSITE',[n.type for n in s.compositing_node_group.nodes] if s.compositing_node_group else None)
    print('LIGHTS',sorted(set(n.type for o in s.objects if o.type=='LIGHT' and o.data.node_tree for n in o.data.node_tree.nodes)))
    keys=set();patterns=set()
    for m in bpy.data.materials:
        if m.node_tree is None:continue
        for n in m.node_tree.nodes:
            keys.add(n.type)
            if n.type=='OUTPUT_MATERIAL' and n.inputs[0].is_linked and n.inputs[1].is_linked:
                patterns.add(str([node(n.inputs[j].links[0].from_node) for j in (0,1)]))
            if n.type in ('SUBSURFACE_SCATTERING','PARTICLE_INFO'):
                patterns.add(str((node(n),[o.name for o in n.outputs if o.is_linked])))
    print('SHADERS',sorted(keys))
    print('DETAIL',len(patterns),list(sorted(patterns))[:4])
