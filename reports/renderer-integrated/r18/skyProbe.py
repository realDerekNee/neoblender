"""Read only dependency graphs. No scene rendering or save."""
import bpy,sys,json
from pathlib import Path
src=sys.argv[sys.argv.index('--')+1]
bpy.ops.wm.open_mainfile(filepath=src,load_ui=False,use_scripts=False)
def describe(s,depth=0):
    if depth>7:return 'depth'
    if not s.is_linked:
        v=getattr(s,'default_value',None)
        return v if isinstance(v,(float,int,type(None))) else list(v)
    p=s.links[0].from_socket
    n=p.node
    return [n.type,p.name,{k.name:describe(k,depth+1) for k in n.inputs if k.is_linked or (n.type in ('BUMP','LIGHT_FALLOFF','EMISSION','DISPLACEMENT') and k.enabled)}]

for mat in bpy.data.materials:
    if not mat.node_tree:continue
    for n in mat.node_tree.nodes:
        if n.type!='TEX_SKY':continue
        print('SKY',mat.name,n.sky_type, list(n.sun_direction),n.turbidity,n.ground_albedo)
        for t in mat.node_tree.nodes:
            print('SKYGRAPH',t.type,t.name,[(i.name,i.links[0].from_node.name+':'+i.links[0].from_socket.name if i.is_linked else str(getattr(i,'default_value', None))) for i in t.inputs if i.enabled],getattr(t,'operation',None))
        print('USERS',[o.name for o in bpy.context.scene.objects if any(x.material==mat for x in o.material_slots)])
print("PROBE_OK")
