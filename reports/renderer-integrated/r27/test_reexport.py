"""Offline re-export regression against actual R27 code, without bpy or scene files.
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
        def fresh(*args):
            for filename in ('native.json','controls.json','corners.bin'):
                (Path(args[4]['out'])/filename).touch(exist_ok=False)
            return {'restored':None}
        with patch.object(engine,'blender',side_effect=fresh) as bg:
            ctx.reference(studio=machine,cache=scratch/'cache')
        assert list(ctx.layers)==['normal','override']
        assert bg.call_count==2
        for row,name in zip(bg.call_args_list,ctx.layers):
            ticket,_,tag,script,options,_,hook=row.args
            assert ticket=='mock-ticket' and tag=='capture' and script==huge/'instanced.py'
            assert hook=='instance_entry.py' and options['view_layer']==name
            assert options['blend']==str(root/'inputs'/job['source'])
            assert not any(options[k] for k in ('edits','base','incremental','reuse_from','seal'))
print('8/8 instanced cache hits recapture both enabled layers from the original path, including override')


def value(v):
    return Box(is_linked=False,default_value=v)


def linked(node):
    return Box(is_linked=True,type='VECTOR',links=[Box(from_node=node,from_socket=Box(
        node=node,name='Normal',type='VECTOR',as_pointer=lambda:id(node)))])


class Displaced(list):
    def __getitem__(self,key):
        if key=='Displacement':
            return super().__getitem__(2)
        return super().__getitem__(key)


def displaced(cls,space,method):
    normal_node=Box(type="NORMAL_MAP",space=space,uv_map='',mute=False,inputs={
        'Color':value([.55,.4,1.,1.]),'Strength':value(.8)})
    shader=Box(type="BSDF_GLOSSY",mute=False,distribution='GGX',inputs={
        'Color':value([.4,.6,.8,1.]),'Roughness':value(.27),'Normal':linked(normal_node)})
    displacement=Box(type="DISPLACEMENT",space="OBJECT",mute=False,inputs={
        'Height':value(.6),'Normal':value(0.),'Scale':value(.09),'Midlevel':value(.5)})
    slots=Displaced([linked(shader),value(0.),linked(displacement)])
    output=Box(type='OUTPUT_MATERIAL',target='CYCLES',is_active_output=True, inputs=slots)
    mat=Box(name_full='fixture',node_tree=Box(nodes=[output]),cycles=Box(),displacement_method=method)
    return cls(huge,{},Mock(),{},None).compile(shader,mat)['node_graph']


for cls in (Surface,Extended,Compatible):
    for space in ('TANGENT','OBJECT','WORLD'):
        for method in ('BUMP','BOTH','DISPLACEMENT'):
            graph=displaced(cls,space,method)
            ops=graph['ops']
            normal=graph['leaves'][0][2][2]
            # Extended is only invoked for unsupported multi-closure material graphs.
            if cls is Extended and method!='DISPLACEMENT':
                assert graph['limits']==['multi-closure displacement uses local bump differentials']
                assert 'bump_reference' not in graph and ops[normal][0]=='bump'
                continue
            assert not graph['limits']
            if method=='DISPLACEMENT':
                assert 'bump_reference' not in graph and ops[normal][0]=='normal'
            elif space=='TANGENT':
                ref=graph['bump_reference']
                assert 'MikkTSpace' in graph['needs'] and ref!=normal
                assert ops[normal][:2]==['normal',0] and ops[ref][0]=='bump'
                assert ops[ops[ref][2][3]][:2]==['coord',4]
            else:
                assert 'bump_reference' not in graph and ops[normal][0]=='bump'
                assert ops[ops[normal][2][3]][0]=='normal'
print('18/18 explicit normal and displacement combinations on Surface + Compatible, 9/9 Extended fallback controls')
