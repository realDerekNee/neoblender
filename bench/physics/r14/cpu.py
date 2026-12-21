"""Blender CPU render of the original R14 bottle. The border is in full-frame coordinates."""
from pathlib import Path
import sys,json
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mask import mask,restore
from light import gates,reset_lights

d=Path(sys.argv[-1])
job=json.loads((d/"input.json").read_text())
s=bpy.context.scene
s.render.engine="CYCLES"
r=s.render
c=s.cycles
c.device="CPU"
c.use_adaptive_sampling=False
c.use_denoising=False
r.threads_mode="FIXED"
r.threads=6
r.resolution_x,r.resolution_y,r.resolution_percentage=1280,720,100
r.use_border=r.use_crop_to_border=True
r.border_min_x,r.border_max_x=(619.1/1280,678.1/1280)
r.border_min_y,r.border_max_y=((720-462+.1)/720,(720-393+.1)/720)
r.use_compositing=r.use_sequencer=False
im=r.image_settings
if hasattr(im,"media_type"):im.media_type="MULTI_LAYER_IMAGE"
im.file_format,im.color_depth="OPEN_EXR_MULTILAYER","32"
im.exr_codec="NONE"
v=s.view_layers[0]
for a in ("diffuse","glossy","transmission"):
    for b in ("direct","indirect","color"):setattr(v,"use_pass_"+a+"_"+b,True)
v.use_pass_emit=v.use_pass_environment=True
v.update_render_passes()
keys="max_bounces diffuse_bounces glossy_bounces transmission_bounces volume_bounces transparent_max_bounces sample_clamp_direct sample_clamp_indirect blur_glossy caustics_reflective caustics_refractive min_light_bounces use_light_tree film_exposure".split()
def profile(): return {k:getattr(c,k) for k in keys}
def graph(m):
    if not m or not m.node_tree:return {}
    def value(inp):
        if inp.is_linked:return inp.links[0].from_node.name
        x=getattr(inp,"default_value",None)
        if isinstance(x,(int,float,str)) or x is None:return x
        return list(x) if hasattr(x,"__iter__") or hasattr(x,"__len__") else str(x)
    return {n.name:dict(type=n.type,inputs={k.name:value(k) for k in n.inputs if k.enabled}) for n in m.node_tree.nodes}
meta=dict(device=c.device,version=bpy.app.version_string,settings=profile(),frame=s.frame_current,
          objects={o.name:dict(kind=o.type,materials=[m.name for m in getattr(o.data,"materials",[]) if m],
                position=list(o.location),visible=not o.hide_render) for o in s.objects},
          materials={m.name:graph(m) for m in bpy.data.materials},world=graph(s.world),cases={})
(d/"meta.json").write_text(json.dumps(meta,indent=2))
original=profile()
assert c.device=="CPU" and c.sample_clamp_indirect==10 and c.transmission_bounces==12
for case in job:
    for name,val in original.items():setattr(c,name,val)
    actions=case["set"].copy()
    mode=actions.pop("mask","")
    gate=actions.pop("light","")
    lamps=gates(gate)
    touched=mask(mode)
    for name,val in actions.items():setattr(c,name,val)
    c.seed=case["seed"]
    c.samples=case["spp"]
    assert not c.use_denoising and not c.use_adaptive_sampling and c.device=="CPU"
    r.filepath=str(d/(case["id"]+".exr"))
    assert bpy.ops.render.render(write_still=True,layer=v.name)=={"FINISHED"}
    restore(touched)
    reset_lights(lamps)
    meta["cases"][case["id"]]=dict(settings=profile(),seed=c.seed,spp=c.samples)
    if gate:meta["cases"][case["id"]]["light"]=gate
    if mode:meta["cases"][case["id"]]["mask"]=mode
    (d/"meta.json").write_text(json.dumps(meta,indent=2))
