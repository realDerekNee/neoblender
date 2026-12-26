"""Run on CI. Extract the ordinary lamp selection branch under surface wave,
no scattering or world, all-lobe visibility and two normal-incidence suns.
Only vector operations on constant axes and buffer indirection are stubbed."""
from pathlib import Path
r=Path("crates/neoblender-render/src/huge")
s=(r/"instanced.metal").read_text()
b=(r/"base.metal").read_text()
def part(a,z,after=""):
    i=s.index(a,s.index(after))
    return s[i:s.index(z,i+len(a))]
unit=next(line for line in b.splitlines() if line.startswith("inline float to_unit("))
importance=part("float power=maxc(l.power.xyz);","    float3 d=l.center.xyz-p;","inline float light_importance(").replace("#endif","")
base=part("float total=0;","#if NB_WORLD","inline SampledLamp draw_lamp(")
prob=part("float prob=cdf[1];","    v.total=total;","inline SampledLamp draw_lamp(")
rest=part("u.x-=prob;","#else","inline SampledLamp draw_lamp(")
f=part("float f=total*u.x;","#if NB_WORLD","inline SampledLamp draw_lamp(")
loop=part("for(uint i=0;i<count;i++){","        uint kind=lamp_kind(l);","float f=total*u.x;").replace("constant LampData","const LampData")
assert "if(isfinite(end)||c<=cos(.5f*l.y.w)||radius<=0.f)continue;" in s
assert "if(u.x<prob){" in s and "draw_emitter(b,cdf,p,u" in s
out=(Path(__file__).parent/"control.cpp").read_text()
for k,v in zip(["UNIT","IMPORTANCE","TOTAL","PROB","REST","F","LOOP"],[unit,importance,base,prob,rest,f,loop]):
    out=out.replace("//@"+k,v)
Path("lamps72/actual.cpp").write_text(out)
