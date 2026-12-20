"""Build a diagnostic-only copy of the prepared shader, separate from the shipping worktree."""
import sys
from pathlib import Path
src,dst = (Path(x).resolve()/'crates/neoblender-render/src' for x in sys.argv[1:])
assert src!=dst
transport=Path('pathtracer/transport.rs')
s=(src/transport).read_text()
assert 'padding: [0; 2]' in s
(dst/transport).write_text(s.replace('padding: [0; 2]', '''padding: [std::env::var("NB_R8_PASS").ok().and_then(|s| s.parse().ok()).unwrap_or(0), 0]'''))
file='metal_pt.metal'
s=(src/file).read_text()
a=s.index('struct PathState {')
b=s.index('inline void path_init',a)
s=s[:a]+s[a:b].replace('struct PathState {','struct PathState {\n    bool audit_volume;')+'''
inline void audit_add(thread const Ctx &c, uint group, thread PathState &st, float3 cc, int bounce,
                      float scale=1.f, bool scattering=false) {
    float3 delta=0.f;
    accumulate(c,group,delta,cc,bounce,scale);
    uint flags=c.P->transport.pad0;
    if(flags==1u) {
        // First non-null scatter controls membership in the volume pass.
        bool volume=st.audit_volume || (scattering && st.bounce==0);
        st.L += avg3(delta)*(volume ? float3(0,0,1) : bounce>0 ? float3(0,1,0) : float3(1,0,0));
    } else if(flags==3u) {
        bool volume=st.audit_volume || (scattering && st.bounce==0);
        st.L += avg3(delta)*(bounce<0 ? float3(1,0,0) : !volume ? float3(0) :
                               bounce==0 ? float3(0,1,0) : float3(0,0,1));
    } else st.L+=delta;
}
'''+s[b:]
s=s.replace('st.receiver=0.f;', 'st.audit_volume=false; st.receiver=0.f;',1)
s=s.replace('++st.n_vol;', 'if(st.bounce==0) st.audit_volume=true; ++st.n_vol;')
s=s.replace('int(st.bounce));\n                                }\n                            }\n                        }\n                    }\n                    if (st.n_vol', 'int(st.bounce),1.f,true);\n                                }\n                            }\n                        }\n                    }\n                    if (st.n_vol')
assert 'int(st.bounce),1.f,true)' in s
import re
s,n=re.subn(r'accumulate\(c,\s*([^,]+),\s*st\.L,',r'audit_add(c, \1, st,',s)
assert n>=7
s=s.replace('trans *= pass;','if(c.P->transport.pad0==2u) return 0.0f;\n            trans *= pass;',1)
(dst/file).write_text(s)
