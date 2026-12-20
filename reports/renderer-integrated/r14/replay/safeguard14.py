"""Static and evidence checks. No performance claim and no image submitted to Metal."""
from pathlib import Path
import sys,subprocess as sp,hashlib,json,csv
sys.path.insert(0,str(Path(__file__).resolve().parent/'rc14'))
import lane13 as l
import frozen13 as f
import release_policy as policy
import delivery13 as a
assert __debug__
root=Path('crates/neoblender-render/src')
z=a.MARK
a.verify()
g=f.git
def read(rev,name):return g('show',rev+':'+str(root/name))
def body(s,prefix):
    start=s.index(prefix)
    return s[start:s.index('\n}',start)+2]
def sha(t):return hashlib.sha256(t.encode()).hexdigest()
def cfg(render):
    return (Path('.integrate/rc14')/render).read_text()
def audit():
    h=f.FROZEN
    generic=read(h,'metal_pt.metal')
    instanced=read(h,'huge/base.metal')
    shader=read(h,'material_nodes.metal')
    wiring=read(h,'huge/instanced/pipeline.rs')
    assert 'include_str!("../base.metal")' in wiring and 'include_str!("../../material_nodes.metal")' in wiring
    assert '#define NB_INSTANCED 1' in wiring and 'include_str!("../../metal_pt.metal")' not in wiring
    assert 'cl.diffuse_cover = cl.directional && kind == 0u' in shader
    out='inline float exit_layer('
    comp='inline float4 compensated_lobe('
    original=read('40cff558','metal_pt.metal')
    assert body(instanced,out)==body(original,out)
    assert body(instanced,comp)==body(original,comp)
    assert 'float escaped = layer_reflection' in body(instanced,out)
    assert 'exit *= 1.f - escaped;' in body(instanced,out)
    assert body(instanced,comp).count('if (l.kind == K_DIFFUSE) r.xyz *= exit_layer(c, l.kind, wo);')==1
    assert body(generic,out)==body(read('c865bcca','metal_pt.metal'),out)
    assert body(generic,out).count('if (use_directional(c) || kind == K_COAT) return 1.f;')==1
    assert 'if c.directional { return (f, pdf); }' in read(h,'pathtracer.rs')
    assert 'Ok("1" | "on" | "true")' in body(read(h,'lib.rs'),'pub fn renderer_core_enabled()')
    assert 'NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1' in cfg('delivery13.py')
    assert 'NB_RENDER_CORE=0,' in cfg('delivery_film13.py')
    assert 'policy.validate_product(flags,1280,720,cap,seed)' in cfg('lane13.py')
    assert 'var_os("RENDER_CORE").is_some()' in g('show',h+':crates/neoblender-cli/src/studio_shots.rs')
    for dim in ((1920,1080,64,42),(1280,720,128,365)):
        try:policy.validate_product(dict(NB_RENDER_CORE=1,NB_WAVEFRONT=1),*dim)
        except ValueError:pass
        else:raise AssertionError('explicit core control still executable')
    assert all(k in generic for k in ['FC_FOG_MODE','grid_layer(','fog_field('])
    assert all(k in read(h,'metal_pt.rs') for k in ['fn single_fog_mode(','fn density_texture(','pack_density('])
    assert (z/'post-r10/metal.ok').exists()
    for profile in ['product','physics']:
        log=(z/f'post-r10/metal-{profile}/integrated14/run.log').read_text()
        assert ' lock 44520 ' in log and ' end 44520 0' in log and not any(x in log for x in ('Hang','retry','kIOGPU','DISCARD'))
    return dict(head=h,common_exit=sha(body(generic,out)),huge_exit=sha(body(instanced,out)),
        huge_lobe=sha(body(instanced,comp)),unchanged_lobe_and_exit_vs='40cff558',ordinary_only='c865bcca',
        explicit_control_rejected=True,phone_core=0,film_core=0,volume_single_scatter=True,grid_interpolation=True,
        physical_before_switch_fault=True,method='code and receipt checks, not performance tests')
if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
