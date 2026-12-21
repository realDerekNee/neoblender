"""Blender CPU chart: color to value, an explicit channel, and one directly mapped RGB texture."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def main():
    sys.path.insert(0,str(Path("bench/production").resolve(strict=True)))
    from materials import Materials
    folder=Path(json.loads(sys.argv[sys.argv.index("--")+1])["out"])
    sc=bpy.context.scene
    sc.render.use_simplify=False
    instance=Materials()

    def surface(name):
        m=bpy.data.materials.new(name)
        if m.node_tree is None: m.use_nodes=True
        tree=m.node_tree
        shader=next(n for n in tree.nodes if n.type=="BSDF_PRINCIPLED")
        record=instance.table.setdefault(m.name_full,{})
        return m,tree,shader,record

    def add_input(name,red,green,blue):
        m,tree,shader,rec=surface(name)
        tex=tree.nodes.new("ShaderNodeTexImage")
        image=bpy.data.images.new(name,2,2,alpha=True,float_buffer=True)
        image.colorspace_settings.name="Non-Color"
        image.pixels[:]=[red,green,blue,1.]*4
        image.update()
        tex.image=image
        tex.extension="EXTEND"
        for field in ["Roughness","Metallic","Base Color"]:
            s=shader.inputs[field]
            tree.links.new(tex.outputs["Color"],s)
            instance.tile(m,s,"Color" if field=="Base Color" else field)
        split=tree.nodes.new("ShaderNodeSeparateColor")
        tree.links.new(tex.outputs["Color"],split.inputs[0])
        second=tree.nodes.new("ShaderNodeBsdfPrincipled")
        tree.links.new(split.outputs[1],second.inputs["Roughness"])
        instance.tile(m,second.inputs["Roughness"],"Roughness")

    add_input("Bistro reference green",0,189/255,0)
    add_input("Non-gray data",.62,189/255,.09)
    m,tree,shader,rec=surface("direct texture")
    tex=tree.nodes.new("ShaderNodeTexImage")
    tex.image=bpy.data.images.load(str(folder/"pattern.png"),check_existing=False)
    tex.image.colorspace_settings.name="sRGB"
    tex.extension="REPEAT"
    tex.interpolation="Linear"
    coord=tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coord.outputs["UV"],tex.inputs["Vector"])
    tree.links.new(tex.outputs["Color"],shader.inputs["Base Color"])
    rec["base_tile"]=instance.tile(m,shader.inputs["Base Color"],"Color")
    # Reserve a separate normal slot as in a material with a resolved map.
    rec["normal_tile"]=len(instance.tiles)
    instance.tiles.append((m,"",0,"Native"))
    side=instance.bake(sc)
    assert rec["base_tile"]==8
    native=folder/"native8.npy"
    record=dict(blender=bpy.app.version_string,source=list(tex.image.size),side=side,depth=tex.image.depth,
                base_slot=rec["base_tile"],base_native=native.exists(),encoded=rec.get("encoded_base",False))
    (folder/"chart.json").write_text(json.dumps(record,indent=2))


if __name__=="__main__": main()
