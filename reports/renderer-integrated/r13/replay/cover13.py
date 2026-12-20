"""Prove the separate Metal entry points and catch a guard that suppresses the instanced cover."""
from pathlib import Path
import hashlib,json,subprocess as sp
import frozen13
p=Path('crates/neoblender-render/src')
def blob(ref,filename):
    return sp.check_output(['git','show',ref+':'+str(p/filename)])
def sig(x):return hashlib.sha256(x).hexdigest()
def body(s,start):
    a=s.index(start)
    return s[a:s.index('\n}',a)+2]
def verify(template):
    shader=template.decode()
    exit=body(shader,'inline float exit_layer(')
    comp=body(shader,'inline float4 compensated_lobe(')
    assert 'if (c.directional)' in comp
    assert 'if (c.diffuse_cover)' in comp and 'if (l.kind == K_DIFFUSE) r.xyz *= exit_layer(c, l.kind, wo);' in comp
    assert 'directional' not in exit, 'would cancel the dielectric exit for projected skin'
    assert 'float escaped = layer_reflection' in exit
    assert 'exit *= 1.f - escaped;' in exit
    assert comp.index('if (c.diffuse_cover)')<comp.index('if (NB_RECIPROCAL) r.xyz *= exit_layer')
    assert comp.count('exit_layer(')==2

def check():
    sha=frozen13.FROZEN
    root=Path('.integrate/directional13')/p
    evidence={}
    for file,origin in [('huge/base.metal','metal_pt.metal'),('material_nodes.metal','material_nodes.metal')]:
        contents=blob(sha,file)
        assert contents==blob('40cff558',origin)==(root/file).read_bytes()
        evidence[file]=sig(contents)
    shader=blob(sha,'huge/base.metal')
    verify(shader)
    for filename in ('huge/instanced/pipeline.rs','huge/instanced.metal'):
        src=blob(sha,filename)
        assert src==(root/filename).read_bytes()
        evidence[filename]=sig(src)
    pipeline=blob(sha,'huge/instanced/pipeline.rs').decode()
    assert '#define NB_INSTANCED 1' in pipeline and 'include_str!("../base.metal")' in pipeline
    assert 'include_str!("../../material_nodes.metal")' in pipeline and 'metal_pt.metal' not in pipeline
    assert 'compensated_lobe(cl,l,wi,wo,trans)' in blob(sha,'huge/instanced.metal').decode()
    assert 'cl.diffuse_cover = cl.directional' in blob(sha,'material_nodes.metal').decode()
    early=b'if (use_directional(c) || kind == K_COAT) return 1.f;'
    assert early in (root/'metal_pt.metal').read_bytes() and early not in shader
    cancel=shader.replace(b'if (kind == K_COAT) return 1.f;',early)
    try:verify(cancel)
    except AssertionError as err:assert 'cancel' in str(err)
    else:raise AssertionError('negative control must fail')
    print(json.dumps(dict(frozen=sha,imported='40cff558',instanced_sha256=evidence,
                regular_shader=sig(blob(sha,'metal_pt.metal')),candidate_shader=sig((root/'metal_pt.metal').read_bytes()),
                rejected_unconditional_instanced_guard=True),indent=2))
if __name__=='__main__':check()
