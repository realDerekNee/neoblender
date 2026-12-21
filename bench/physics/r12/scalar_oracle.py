"""Measure Blender's implicit color-to-float conversion in a linear Cycles EXR."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np


def blender():
    import bpy
    out=Path(sys.argv[-1])
    scene=bpy.context.scene
    for item in scene.objects:
        if item.type!="CAMERA": item.hide_render=True
    scene.render.engine="CYCLES"
    scene.cycles.device="CPU"
    scene.cycles.samples=1
    scene.cycles.seed=42
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.use_denoising=False
    scene.render.film_transparent=False
    scene.render.resolution_x=scene.render.resolution_y=16
    scene.render.resolution_percentage=100
    scene.render.use_compositing=False
    scene.render.use_sequencer=False
    scene.render.image_settings.file_format="OPEN_EXR"
    scene.render.image_settings.color_mode="RGB"
    scene.render.image_settings.color_depth="32"
    scene.cycles.film_exposure=1
    scene.view_settings.exposure=0
    tree=scene.world.node_tree
    light=next(n for n in tree.nodes if n.type=="BACKGROUND")
    light.inputs["Color"].default_value=(1,1,1,1)
    rows=[]
    green=189/255
    for name,rgb,mode in [("green",[0,green,0],None),("color",[.62,green,.09],None),
                          ("gray",[.5]*3,None),("G",[0,green,0],1),("B",[0,green,0],2)]:
        tex=tree.nodes.new("ShaderNodeTexImage")
        img=bpy.data.images.new(name,2,2,alpha=True,float_buffer=True)
        img.colorspace_settings.name="Non-Color"
        img.pixels[:]=(rgb+[1.])*4
        img.update()
        tex.image=img
        tex.interpolation="Closest"
        tex.extension="EXTEND"
        source=tex.outputs["Color"]
        if mode is not None:
            separate=tree.nodes.new("ShaderNodeSeparateColor")
            tree.links.new(source,separate.inputs[0])
            source=separate.outputs[mode]
        tree.links.new(source,light.inputs["Strength"])
        file=out/(name+".exr")
        scene.render.filepath=str(file)
        bpy.ops.render.render(write_still=True)
        image=bpy.data.images.load(str(file),check_existing=False)
        frame=np.asarray(image.pixels[:],dtype=np.float32).reshape(16,16,4)[:,:,:3]
        ref=rgb[mode] if mode is not None else float(np.dot(rgb,[.2126,.7152,.0722]))
        rows.append(dict(name=name,input=rgb,channel=mode,mean=float(frame.mean(dtype="d")),
                         span=float(np.ptp(frame)),nominal=ref))
        bpy.data.images.remove(image)
    (out/"result.json").write_text(json.dumps(dict(blender=bpy.app.version_string,
        device=scene.cycles.device,spp=1,film=scene.cycles.film_exposure,seed=scene.cycles.seed,rows=rows)))


def test():
    from capture_probes import D,FACTORY,WORK,launch,lease,dump,footprint
    lease()
    footprint()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        dest=Path(tmp)
        launch(FACTORY+["-P",Path(__file__).resolve(),"--",dest],dest)
        data=json.loads((dest/"result.json").read_text())
    dump(D/"scalar.json",data)
    print(data,flush=True)
    assert data["device"]=="CPU" and data["film"]==1 and len(data["rows"])==5
    assert all(abs(row["mean"]-row["nominal"])<.0005 and row["span"]<1.e-5 for row in data["rows"])
    lease()


if __name__=="__main__":
    if "--" in sys.argv: blender()
    else:
        if not __debug__: raise RuntimeError("assertions required")
        test()
