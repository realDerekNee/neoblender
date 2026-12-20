"""Reopen the original camera for each diagnostic. No asset is saved."""
import sys
from pathlib import Path
import json
import bpy

folder, case, samples, *seeds = sys.argv[sys.argv.index("--")+1:]
dest = Path(folder).resolve()/case
dest.mkdir(parents=True, exist_ok=True)
sc = bpy.context.scene
r, c = sc.render, sc.cycles
layers=[layer for layer in sc.view_layers if layer.use]
for layer in sc.view_layers:
    layer.samples = 0
    layer.use = layer == layers[0]
v=layers[0]
r.engine='CYCLES'
r.resolution_x=round(128*r.resolution_x/r.resolution_y)
r.resolution_y=128
r.resolution_percentage=100
r.use_border=r.use_compositing=r.use_sequencer=r.film_transparent=False
r.dither_intensity=0
if hasattr(r.image_settings,"media_type"): r.image_settings.media_type="MULTI_LAYER_IMAGE"
r.image_settings.file_format="OPEN_EXR_MULTILAYER"
r.image_settings.color_depth="32"
c.device="CPU"
c.samples=int(samples)
c.use_denoising=c.use_adaptive_sampling=c.use_animated_seed=False
c.time_limit=0
for mode in ['diffuse','glossy','transmission']:
    for kind in ['direct','indirect','color']:
        setattr(v,'use_pass_'+mode+'_'+kind,True)
v.use_pass_emit = v.use_pass_environment = True
v.cycles.use_pass_volume_direct=v.cycles.use_pass_volume_indirect=True
world=sc.world.node_tree
def describe(tree):
    return [(n.name,n.type,[(s.name,s.links[0].from_node.name if s.is_linked else str(s.default_value) if hasattr(s,"default_value") else '-') for s in n.inputs]) for n in tree.nodes]
lamps=[o for o in sc.objects if o.type=='LIGHT']
print('World',describe(world),flush=True)
for ob in lamps:
    a=ob.data
    print('Lamp',ob.name,a.type,a.energy,tuple(a.color),getattr(a,'shadow_soft_size',None),ob.visible_shadow,a.use_shadow,ob.visible_volume_scatter,getattr(a,'normalize',None),describe(a.node_tree) if a.node_tree else None)
print('Scene', v.name,sc.camera.name,c.transparent_max_bounces,c.max_bounces,c.use_light_tree,sc.world.cycles.sampling_method,sc.camera.data.clip_end,sc.camera.data.dof.use_dof,sc.camera.data.dof.aperture_fstop,flush=True)
print('Shadow',[(m.name,m.use_transparent_shadow) for m in bpy.data.materials if any(n.type=='BSDF_TRANSPARENT' for n in (m.node_tree.nodes if m.node_tree else []))],flush=True)
if case=='magenta':
    tree=bpy.data.materials['glass_diamond.001'].node_tree
    for n in tree.nodes:
        if n.type=='NORMAL_MAP':
            inp=n.inputs['Color']
            tree.links.remove(inp.links[0])
            inp.default_value=(1,0,1,1)
if case=='nobristle':bpy.data.objects['poker_bristle'].hide_render=True
if 'dry' in case or case=='direct':
    for node in world.nodes:
        if node.type=='OUTPUT_WORLD':
            for link in list(node.inputs['Volume'].links): world.links.remove(link)
if 'absorb' in case:
    for n in list(world.nodes):
        if n.type=='VOLUME_SCATTER':
            bs=world.nodes.new('ShaderNodeVolumeAbsorption')
            bs.inputs['Color'].default_value=tuple(1.-x for x in n.inputs['Color'].default_value[:3])+(1.,)
            bs.inputs['Density'].default_value=n.inputs['Density'].default_value*(1.e-3 if 'thin' in case else 1.)
            for link in list(n.outputs[0].links):world.links.new(bs.outputs[0],link.to_socket)
if 'min2' in case:c.min_light_bounces=2
if 'min1' in case:c.min_light_bounces=1
if 'distance' in case:sc.world.cycles.volume_sampling='DISTANCE'
if 'direct' in case:c.max_bounces=0
if 'opaque' in case:
    for m in bpy.data.materials:m.use_transparent_shadow=False
if 'nolamps' in case:
    for ob in lamps:ob.hide_render=True
if 'noshadow' in case:
    for ob in lamps:ob.data.use_shadow=False
if 'single' in case:c.volume_bounces=0
if 'noworld' in case:
    for node in world.nodes:
        if node.type=='OUTPUT_WORLD':
            for link in list(node.inputs['Surface'].links): world.links.remove(link)
if 'lamp-' in case:
    for ob in lamps:ob.hide_render=ob.name!=case.split('lamp-')[1]
if 'onebright' in case:
    for ob in lamps:
        if ob.name!='Point.001':ob.data.energy=1.e-5
if 'nobg' in case:sc.world.cycles.sampling_method='NONE'
if 'ptonly' in case:
    for ob in lamps:
        if ob.name!='Point.001':ob.data.cycles.use_multiple_importance_sampling=False
if 'ptoff' in case:
    for ob in lamps:
        if ob.name=='Point.001':ob.data.cycles.use_multiple_importance_sampling=False
if 'mlonly' in case:c.min_light_bounces=30
if 'mtonly' in case:c.min_transparent_bounces=12
if 'mt1' in case:c.min_transparent_bounces=1
if 'min30' in case:
    c.min_light_bounces=30
    c.min_transparent_bounces=12
if 'nosteps' in case:c.volume_bounces=0
if 'shadows' in case:
    for ob in lamps:ob.visible_volume_scatter=False
if 'nolimits' in case:
    c.sample_clamp_indirect=0.
    c.blur_glossy=0.
    c.light_sampling_threshold=0.
if 'nohit' in case:
    for ob in lamps:ob.data.cycles.use_multiple_importance_sampling=False
if 'hard' in case:
    for ob in lamps:
        if hasattr(ob.data,'use_soft_falloff'):ob.data.use_soft_falloff=False
if 'pin' in case:sc.camera.data.dof.use_dof=False
if 'points' in case or 'spots' in case:
    for ob in lamps:ob.hide_render=(ob.data.type=='POINT') != ('points' in case)
if 'matte' in case:
    m=bpy.data.materials.new('test diffuse')
    m.use_nodes=True
    a=m.node_tree
    bs=a.nodes.new('ShaderNodeBsdfDiffuse')
    bs.inputs[0].default_value=(0.5,0.5,0.5,1)
    a.links.new(bs.outputs[0],next(n for n in a.nodes if n.type=='OUTPUT_MATERIAL').inputs[0])
    v.material_override=m
if 'black' in case:
    for m in bpy.data.materials:
        if not m.node_tree:continue
        nt=m.node_tree
        for n in list(nt.nodes):
            if n.type!='OUTPUT_MATERIAL' or not n.inputs[0].is_linked:continue
            if n.inputs[0].links[0].from_node.type=='EEVEE_SPECULAR':
                bs=nt.nodes.new('ShaderNodeBsdfDiffuse')
                bs.inputs[0].default_value=(0.,0.,0.,1)
                nt.links.new(bs.outputs[0],n.inputs[0])
if 'index' in case:
    v.use_pass_material_index=True
    v.use_pass_z=True
    for i,m in enumerate(bpy.data.materials):m.pass_index=i+1
    (dest/'index.json').write_text(json.dumps(['unknown']+[m.name for m in bpy.data.materials]))
if 'noclamp' in case:c.sample_clamp_indirect=0.
if 'tree' in case:c.use_light_tree=True
if 'noemitmis' in case or 'emitmis' in case:
    for m in bpy.data.materials:
        m.cycles.emission_sampling='NONE' if 'noemitmis' in case else 'FRONT_BACK'
if 'nolightpath' in case:
    for m in bpy.data.materials:
        if m.node_tree:
            for n in m.node_tree.nodes:
                if n.type=='BSDF_TRANSPARENT':n.inputs[0].default_value=(0,0,0,1)
if 'glassonly' in case:
    m=bpy.data.materials['frosted glass']
    nt=m.node_tree
    nt.links.new(next(n for n in nt.nodes if n.type=='BSDF_GLASS').outputs[0],next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output).inputs[0])
if 'purepass' in case:
    m=bpy.data.materials['frosted glass']
    nt=m.node_tree
    nt.links.new(next(n for n in nt.nodes if n.type=='BSDF_TRANSPARENT').outputs[0],next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output).inputs[0])
if 'localsss' in case:
    for m in bpy.data.materials:
        if not m.node_tree:continue
        nt=m.node_tree
        for n in list(nt.nodes):
            if n.type != 'SUBSURFACE_SCATTERING' or n.falloff!='BURLEY':continue
            bs=nt.nodes.new('ShaderNodeBsdfDiffuse')
            bs.inputs['Color'].default_value=n.inputs['Color'].default_value
            for link in list(n.outputs[0].links):nt.links.new(bs.outputs[0],link.to_socket)
for seed in seeds:
    c.seed=int(seed)
    path = dest/f"{seed}.exr"
    r.filepath=str(path)
    bpy.ops.render.render(write_still=True,layer=v.name)
    assert c.seed==int(seed) and c.samples==int(samples)
    (dest/f"{seed}.json").write_text(json.dumps(dict(samples=c.samples,seed=c.seed,version=bpy.app.version_string,layer=v.name,case=case)))
