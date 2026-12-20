"""Run in Blender with the production checkout and scratch directory after --."""
import json
import sys
from pathlib import Path
import bpy

source, scratch = map(Path, sys.argv[sys.argv.index("--") + 1:])
sys.path.insert(0, str(source.resolve() / 'bench/production'))
sys.argv = ['blender', '--', json.dumps(dict(out=str(scratch.resolve()), height=64))]
from materials import Materials

def fixture(kind):
    m = bpy.data.materials.new(kind)
    m.use_nodes = True
    tree = m.node_tree
    shader = tree.nodes.new(kind)
    tree.links.new(shader.outputs[0], next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL').inputs[0])
    return m

exporter = Materials()
spec = fixture('ShaderNodeEeveeSpecular')
spec.diffuse_color = (0.95, 0.75, 0.25, 1.)
data = exporter.table[exporter.lookup(spec)]
assert data['base_color'] == [0., 0., 0.] and data['ior']==1. and data['alpha']==1., data
assert not data.get('metallic') and not data.get('transmission')
assert not data.get('emission_strength') and not exporter.tiles
valid = fixture('ShaderNodeBsdfPrincipled')
assert max(exporter.table[exporter.lookup(valid)]['base_color'])>0.
print('PASS Eevee-only surface absorbs and occludes, ordinary surface still reflects')
