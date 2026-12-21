"""Cycles counterfactuals. Render-time shader graph only. Never save over the .blend."""
import bpy,math
def mask(which):
    if not which:return []
    touched=[]
    for i,name in enumerate(("optical_glass","optical_glass_1")):
        if which.startswith("outer") and i or which.startswith("inner") and not i:continue
        old=bpy.data.materials[name]
        mat=old.copy()
        for o in bpy.context.scene.objects:
            for slot in o.material_slots:
                if slot.material==old:
                    touched.append((slot,old,mat))
                    slot.material=mat
        assert sum(1 for k in touched if k[1]==old)==1
        nt=mat.node_tree
        def new(t):return nt.nodes.new("ShaderNode"+t)
        def connect(node,idx,x):
            if isinstance(x,(int,float,list,tuple)):node.inputs[idx].default_value=x
            else:nt.links.new(x,node.inputs[idx])
        def op(kind,x,y):
            a=new("Math")
            a.operation=kind
            connect(a,0,x)
            connect(a,1,y)
            return a.outputs[0]
        p=nt.nodes["Principled BSDF"]
        assert p.inputs["Roughness"].default_value==0 and p.inputs["Transmission Weight"].default_value==1
        ior=p.inputs["IOR"].default_value
        g=new("NewGeometry")
        dot=new("VectorMath")
        dot.operation="DOT_PRODUCT"
        connect(dot,0,g.outputs["Normal"])
        connect(dot,1,g.outputs["Incoming"])
        cos=op("ABSOLUTE",dot.outputs["Value"],0)
        back=g.outputs["Backfacing"]
        tir=op("MULTIPLY",back,op("LESS_THAN",cos,math.sqrt(1-ior**-2)))
        if which.endswith("exit"):
            # Zero transmission tint only at internal faces. Keep Fresnel reflection enabled.
            rgb=new("MixRGB")
            rgb.blend_type="MIX"
            connect(rgb,0,back if which!="dummyexit" else 0.)
            connect(rgb,1,list(p.inputs["Base Color"].default_value))
            connect(rgb,2,[0,0,0,1])
            connect(p,"Base Color",rgb.outputs[0])
        else:
            if which.endswith("tir"):gate=tir
            elif which=="dummy":gate=op("MULTIPLY",0.,tir)
            elif which=="back":gate=back
            elif which=="always":gate=1.
            elif which=="subcritical":gate=op("SUBTRACT",back,tir)
            else:raise ValueError(which)
            mix=new("MixShader")
            connect(mix,0,gate)
            connect(mix,1,p.outputs[0])
            connect(nt.nodes["Material Output"],"Surface",mix.outputs[0])
    return touched
def restore(touched):
    for slot,old,mat in touched:
        slot.material=old
        bpy.data.materials.remove(mat)
