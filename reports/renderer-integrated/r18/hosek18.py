from edit18 import *
import re,numpy as np
src=w/'input/ArHosekSkyModelData_CIEXYZ.h'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='cd879dc216340d9416b16930cb92f4bd3e3bbcb7c6f0a3ce692bf006f4110320'
data=src.read_text()
def collect(name):
    text=data.split('double '+name+'[] =')[1].split('}')[0].split('{')[1]
    return np.fromstring(re.sub(r'//[^\n]+','',text).strip().strip(','),sep=',').reshape(120,-1)
def dataset(_):
    lic='\n'.join(x.rstrip() for x in data.split('*/')[0].splitlines()[1:])
    rows=['"""'+lic,'','Extracted from https://raw.githubusercontent.com/mmp/pbrt-v3/master/src/ext/ArHosekSkyModelData_CIEXYZ.h',
          'SHA256 '+hashlib.sha256(src.read_bytes()).hexdigest()+'.','"""','','XYZ = (']
    for i in ('1','2','3'):
        values=np.column_stack([collect('datasetXYZ'+i),collect('datasetXYZRad'+i)])
        assert values.shape==(120,10)
        rows.extend('    '+repr(tuple(z))+',' for z in values.tolist())
    return '\n'.join(rows+[')',''])
def compiler(s):
    return rep(s,'        if t.startswith("TEX_"):', '''        if t == "TEX_SKY" and self.instanced:
            from sky_coefficients import coefficients
            require(n.sky_type == "HOSEK_WILKIE", "unsupported analytical sky model")
            require(n.inputs["Vector"].is_linked, "unbound sky vector")
            rows = coefficients(n.sun_direction, n.turbidity, n.ground_albedo)
            return self.emit("sky_xyz", [get("Vector")], rows=rows)
        if t.startswith("TEX_"):''')
def rs(s):
    s=rep(s,'                Some("window") if instanced => (41, 0),','''                Some("window") if instanced => (41, 0),
                Some("sky_xyz") if instanced => (43, 1),''')
    return rep(s,'                24 | 31 | 39 => payload == 257,','''                24 | 31 | 39 => payload == 257,
                43 => payload == 11 && mode == 0,''')
def metal(s):
    return rep(s,'        case 41: val=float3(q.window,0);break;', '''        case 41: val=float3(q.window,0);break;
        case 43: {
            // Evaluate the daylight distribution before any parent nodes (curves, HSV).
            float3 direction=a*rsqrt(max(1.e-20f,dot(a,a)));
            float cosTheta=max(.001f,direction.z);
            float mu=clamp(dot(direction,rows[0].xyz),-1.f,1.f);
            float3 h=rows[9].xyz;
            float3 m=max(float3(1.e-7f),1.f+h*h-2.f*h*mu);
            float3 mie=(1.f+mu*mu)*rsqrt(m)/m;
            float3 horizon=1.f+rows[1].xyz*exp(rows[2].xyz/(cosTheta+.01f));
            float3 xyz=horizon*rows[10].xyz*(rows[3].xyz+rows[4].xyz*exp(rows[5].xyz*acos(mu))
                       +rows[6].xyz*(mu*mu)+rows[7].xyz*mie+rows[8].xyz*sqrt(cosTheta));
            float3 rgb=float3(dot(xyz,float3(3.24097f,-1.53738f,-.49861f)),
                              dot(xyz,float3(-.96924f,1.87597f,.04156f)),
                              dot(xyz,float3(.05563f,-.20398f,1.05697f)));
            val=max(float3(0.f),rgb)*(TAU_F/683.f);
            break;
        }''')
b='bench/huge/bridge/'
g='crates/neoblender-render/src/material_nodes.'
edit('box','daylight',{b+'hosek_xyz.py':dataset,b+'sky_coefficients.py':lambda _:(r/'skyNode.py').read_text(),b+'node_graph.py':compiler,g+'rs':rs,g+'metal':metal})
