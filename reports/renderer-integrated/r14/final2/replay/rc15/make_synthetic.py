"""Blender factory primitives only, no benchmark files and no reference images."""
from pathlib import Path
import bpy, sys
s=bpy.context.scene
s.render.engine='CYCLES'
s.render.resolution_percentage=100
s.render.resolution_x=320
s.render.resolution_y=180
s.cycles.sample_clamp_direct=s.cycles.sample_clamp_indirect=0
s.cycles.volume_bounces=1
s.world.use_nodes=True
world=s.world.node_tree
bg=next(n for n in world.nodes if n.type=='BACKGROUND')
output=next(n for n in world.nodes if n.type=='OUTPUT_WORLD')
mix=world.nodes.new('ShaderNodeMixShader')
sky=world.nodes.new('ShaderNodeBackground')
sky.inputs[0].default_value=(0.7,0.8,0.9,1.)
world.links.new(bg.outputs[0],mix.inputs[1])
world.links.new(sky.outputs[0],mix.inputs[2])
world.links.new(mix.outputs[0],output.inputs[0])
cube=bpy.data.objects['Cube']
s.view_layers[0].use_pass_z=True
s.view_layers[0].use_pass_mist=True
s.view_layers[0].use_pass_environment=True
tree=bpy.data.node_groups.new('Input smoke','CompositorNodeTree')
tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
s.compositing_node_group=tree
s.render.use_compositing=True
layers=tree.nodes.new('CompositorNodeRLayers')
layers.layer=s.view_layers[0].name
end=tree.nodes.new('NodeGroupOutput')
tree.links.new(layers.outputs['Image'],end.inputs[0])
for k in ['Depth','Mist','Environment','Noisy Image']:
    print('SYNTHETIC_INPUT',k,flush=True)
    n=tree.nodes.new('CompositorNodeViewer')
    tree.links.new(layers.outputs[k],n.inputs[0])
for i in range(3):
    obj=cube if not i else cube.copy()
    if i:
        obj.data=cube.data.copy()
        s.collection.objects.link(obj)
        obj.location.x=i*2.5
    m=bpy.data.materials.new('Probe')
    m.use_nodes=True
    obj.data.materials.clear()
    obj.data.materials.append(m)
    t=m.node_tree
    output=next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL')
    if not i:
        sa=t.nodes.new('ShaderNodeVolumeAbsorption')
        sc=t.nodes.new('ShaderNodeVolumeScatter')
        add=t.nodes.new('ShaderNodeAddShader')
        tr=t.nodes.new('ShaderNodeBsdfTransparent')
        t.links.new(tr.outputs[0],output.inputs[0])
        t.links.new(sa.outputs[0],add.inputs[0])
        t.links.new(sc.outputs[0],add.inputs[1])
        t.links.new(add.outputs[0],output.inputs[1])
    if i==1:
        ss=t.nodes.new('ShaderNodeSubsurfaceScattering')
        ss.falloff='RANDOM_WALK_LEGACY'
        t.links.new(ss.outputs[0],output.inputs[0])
    if i==2:
        bs=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
        rnd=t.nodes.new('ShaderNodeParticleInfo')
        t.links.new(rnd.outputs['Random'],bs.inputs['Base Color'])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
