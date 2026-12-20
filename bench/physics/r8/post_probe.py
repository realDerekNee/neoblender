"""Instrument a disposable checkout only. Keep the beauty path for scatter training."""
from pathlib import Path
import sys
src,dest=[Path(v).resolve()/'crates/neoblender-render/src/metal_pt.metal' for v in sys.argv[1:]]
assert src!=dest
s=src.read_text()
def change(a,b):
    global s
    assert s.count(a)==1, a
    s=s.replace(a,b)
change('struct PathState {','struct PathState {\n    float3 pass_test;')
change('    st.primary_volume=0.f;', '    st.pass_test=0.f;\n    st.primary_volume=0.f;')
change('''float3 cc, int bounce, float scale=1.f) {
    accumulate(c, group, st.L, cc/st.branch_mass, bounce, scale*st.branch_mass);''',
'''float3 cc, int bounce, float scale=1.f, bool fog=false) {
    float3 original=st.L;
    accumulate(c, group, st.L, cc/st.branch_mass, bounce, scale*st.branch_mass);
    float amount=avg3(st.L-original);
    if (st.primary_collision || (fog && st.bounce==0u)) {
        if (bounce==0) st.pass_test.z+=amount;
    } else if (bounce>0) st.pass_test.y+=amount;
    else st.pass_test.x+=amount;''')
change('int(st.bounce), correction);','int(st.bounce), correction, true);')
change('float prior_medium=st.primary_volume;', 'float3 prior_pass=st.pass_test;\n                float prior_medium=st.primary_volume;')
change('st.primary_volume=prior_medium;', 'st.pass_test=prior_pass; st.primary_volume=prior_medium;')
change('sc += st.L; sa += st.albedo; sn += st.normal;', 'sc += st.L; sa += st.pass_test; sn += st.normal;')
dest.write_text(s)
