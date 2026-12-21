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
for o in bpy.context.scene.objects:
    if o.type=='LIGHT':
        a=o.data
        desc=[]
        if a.node_tree:
            desc=[describe(n.inputs[0]) for n in a.node_tree.nodes if n.type=='OUTPUT_LIGHT' and n.is_active_output]
        print('LAMP',json.dumps([o.name,a.type,a.energy,a.exposure,desc])[:1800])
for mat in bpy.data.materials:
    if not mat.node_tree:continue
    for n in mat.node_tree.nodes:
        if n.type!='OUTPUT_MATERIAL' or not n.is_active_output:continue
        s=n.inputs['Displacement']
        if s.is_linked:
            x=json.dumps([mat.name, mat.displacement_method,describe(s)])
            print('MAT',x[:650])
for o in bpy.context.scene.objects:
    if o.type != 'LIGHT' or not o.data.node_tree:continue
    curve=[]
    for n in o.data.node_tree.nodes:
        def val(s):
            if s.is_linked:return [s.links[0].from_node.type,s.links[0].from_socket.name]
            a=getattr(s,'default_value',None)
            return a if isinstance(a,(float,int,type(None))) else list(a)
        curve.append([n.type,n.mute,getattr(n,'operation',None),getattr(n,'interpolation_type',None),
                      getattr(n,'clamp',None),getattr(n,'use_clamp',None),getattr(n,'data_type',None),
                      [(s.name,val(s)) for s in n.inputs if s.enabled]])
    print('CURVE',json.dumps([o.name,o.data.shape if o.data.type=='AREA' else None,curve]))
print('PROBE_OK')
