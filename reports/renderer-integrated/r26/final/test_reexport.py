"""Offline re-export regression against actual R26 code, without bpy or scene files.
Run at the root of the extracted Studio kit.
"""
import ast
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

root = Path.cwd()
huge = root / 'bench/huge'
sys.path[:0] = [str(root/'bench/unified'), str(root/'bench/integrated/compat'), str(huge), str(huge/'bridge')]
import engine, plan, reference_cache
from compat_surface import Compatible, Extended
from atlas_surface import Surface


class Slots(list):
    def __getitem__(self, key):
        if key == 'Displacement':
            return Box(is_linked=False)
        return super().__getitem__(key)


def material(cls, distribution, correction):
    shader = Box(type="BSDF_GLOSSY", mute=False, distribution=distribution,
                 inputs={'Color':Box(is_linked=False, default_value=[0.4,0.6,0.8,1.0]),
                         'Roughness':Box(is_linked=False, default_value=0.23)})
    sockets = Slots([Box(is_linked=True, links=[Box(from_node=shader,from_socket=Box(node=shader))]),
                     Box(is_linked=False)])
    output = Box(type='OUTPUT_MATERIAL', target='CYCLES', is_active_output=True, inputs=sockets)
    settings = Box()
    if correction is not None:
        settings.use_bump_map_correction = correction
    mat = Box(name_full='fixture', node_tree=Box(nodes=[output]), cycles=settings)
    compiled = cls(huge, {}, Mock(), {}, None).compile(shader, mat)
    return compiled['node_graph']


for cls in (Surface, Extended, Compatible):
    for kind, tag in [('BECKMANN',2), ('GGX',0), ('MULTI_GGX',1)]:
        for flag in (None,True,False):
            graph = material(cls,kind,flag)
            assert graph['leaves'][0][:2] == [2,tag]
            assert graph.get('bump_map_correction',True) is (flag is not False)
            assert not graph['limits'],graph['limits']
print('27/27 distribution + bump flags through surface, compatibility and fallback compilers')

# Evaluate only the exporter conditional, with stand-in world settings.
source = huge / 'instanced.py'
tree = ast.parse(source.read_text())
node, = [n for n in ast.walk(tree) if isinstance(n,ast.If) and 'sampling_method' in ast.unparse(n.test)
         and 'environment_bsdf_only' in ast.unparse(n)]
for linked in [True,False]:
    for method in ['NONE','AUTOMATIC','MANUAL']:
        scope = dict(sc=Box(world=Box(cycles=Box(sampling_method=method))),environment=linked,scene={})
        exec(compile(ast.Module([node],type_ignores=[]),str(source),'exec'),scope)
        assert scope['scene'] == ({'environment_bsdf_only':True} if linked and method=='NONE' else {})
print('6/6 linked world sampling flags')

# A reference cache hit must not short-circuit Neo capture. Exercise actual Frame
# control flow and replace only the cache payload, FIFO and child Blender process.
def materialize(entry, ctx, registered, materialize):
    assert materialize
    ctx.transport=dict(compositor=True,layers=[('normal',True,0),('hidden',False,1),('override',True,2)])

jobs=[j for j in plan.sequence()['development'] if j['backend']=='instance']
assert len(jobs)==8
machine=dict(version=plan.VERSION,machine='fixture',blender='fixture',oidn='fixture',os='fixture',chip='fixture')
for job in jobs:
    with tempfile.TemporaryDirectory() as td, patch.object(reference_cache.Entry,'load',materialize):
        scratch=Path(td)
        queue=Box(take=lambda label:nullcontext('mock-ticket'))
        ctx=engine.Frame(job,0,scratch,scratch,queue,Path('no-blender'),root/'inputs')
        with patch.object(engine,'blender') as bg:
            ctx.reference(studio=machine,cache=scratch/'cache')
        assert list(ctx.layers)==['normal','override']
        assert bg.call_count==2
        for row,name in zip(bg.call_args_list,ctx.layers):
            ticket,_,tag,script,options,_,hook=row.args
            assert ticket=='mock-ticket' and tag=='capture' and script==huge/'instanced.py'
            assert hook=='instance_entry.py' and options['view_layer']==name
            assert options['blend']==str(root/'inputs'/job['source'])
            assert options['edits'] is None and not any(Path(options['out']).iterdir())
print('8/8 instanced cache hits recapture both enabled layers from the original path, including override')
