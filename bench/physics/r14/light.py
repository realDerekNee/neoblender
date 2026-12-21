"""Gate the area light's output using Cycles' own Ray Depth sockets. Temporary copies only."""
import bpy
def gates(mode):
    if not mode:return []
    out=[]
    for o in bpy.context.scene.objects:
        if o.type!="LIGHT":continue
        a=o.data
        b=a.copy()
        o.data=b
        out.append((o,a,b))
        b.use_nodes=True
        nt=b.node_tree
        print("light",o.name,mode,a.energy,tuple(a.color),a.use_nodes,[(n.name,n.type) for n in nt.nodes],flush=True)
        lamp=next(n for n in nt.nodes if n.type=="EMISSION")
        if mode=="plain":continue
        v=lamp.inputs["Strength"]
        assert not v.is_linked
        def math(kind,x,y,z=0.):
            node=nt.nodes.new("ShaderNodeMath")
            node.operation=kind
            for i,value in enumerate((x,y,z)):
                if isinstance(value,(float,int)):node.inputs[i].default_value=value
                else:nt.links.new(value,node.inputs[i])
            return node.outputs[0]
        ray=nt.nodes.new("ShaderNodeLightPath")
        if mode.startswith("shot_"):
            keep=int(o.name==mode)
        elif mode=="off":keep=0
        elif mode=="on":keep=1
        else:
            val=ray.outputs[{"t":"Transmission Depth","g":"Glossy Depth","d":"Diffuse Depth","r":"Ray Depth"}[mode[0]]]
            if mode.endswith("p"):keep=math("GREATER_THAN",val,int(mode[1:-1])-.5)
            else:keep=math("COMPARE",val,int(mode[1:]),.25)
        nt.links.new(math("MULTIPLY",keep,v.default_value),v)
    return out
def reset_lights(out):
    for o,a,b in out:
        o.data=a
        bpy.data.lights.remove(b)
