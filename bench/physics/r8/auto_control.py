import bpy,sys
from pathlib import Path
sys.path.insert(0,str(Path('../r8-mat/bench/material_nodes').resolve()))
from scenes import setup,references
import numpy as np
s=setup("Simple")
s.cycles.use_light_tree=False
bpy.ops.mesh.primitive_plane_add(size=1,location=(0,1,2))
o=bpy.context.object
o.rotation_euler.x=3.14159
m=bpy.data.materials.new("emitter");m.use_nodes=True;o.data.materials.append(m)
n=m.node_tree
em=n.nodes.new('ShaderNodeEmission')
n.links.new(em.outputs[0],next(k for k in n.nodes if k.type=='OUTPUT_MATERIAL').inputs[0])
d=Path('target/r8/auto').resolve();d.mkdir(exist_ok=True)
for strength in [.01,.1,.125,.25,.49,.5,.51,.99,1,1.01,2,10]:
 for color in [(1.,1.,1.,1.),(1.,0.,0.,1.)]:
    em.inputs[0].default_value=color
    em.inputs[1].default_value=strength
    offs=[]
    for mode in ['AUTO','NONE']:
        m.cycles.emission_sampling=mode
        references(s,d,4,40,seeds=(42,))
        offs.append(np.load(d/'cycles42.npy'))
    print('AUTO',strength,color[1],np.abs(offs[0]-offs[1]).mean(),flush=True)
