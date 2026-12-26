"""Generate the instanced surface selector, with optional world. Stub only
geometry, buffers, fixed power flags, and the shading once the index is known."""
from pathlib import Path
r=Path("crates/neoblender-render/src/huge")
s=(r/"instanced.metal").read_text()
b=(r/"base.metal").read_text()
def part(a,z,after=""):
    i=s.index(a,s.index(after))
    return s[i:s.index(z,i+len(a))]
unit=next(line for line in b.splitlines() if line.startswith("inline float to_unit("))
importance=part("float power=maxc(l.power.xyz);","    float3 d=l.center.xyz-p;","inline float light_importance(").replace("#endif","")
helpers=part("inline float2 lamp_add(","__attribute__((always_inline)) inline SampledLamp draw_lamp(")
base=part("float2 mass=float2(0.f);","#if NB_WORLD","inline SampledLamp draw_lamp(")
worldadd=part("mass=lamp_add(mass,world);","#endif","inline SampledLamp draw_lamp(")
prob=part("float total=mass.x","#if NB_EMISSION_DRAW","inline SampledLamp draw_lamp(")
prob+=part("float prob=cdf[1];","    v.total=total;","inline SampledLamp draw_lamp(")
rest=part("u.x-=prob;","#else","inline SampledLamp draw_lamp(")
f=part("float2 upper=float2(0.f);","#if NB_WORLD","inline SampledLamp draw_lamp(")
world=part("upper.x=world;","        float2 skyUV=","inline SampledLamp draw_lamp(")
loop=part("for(uint i=0;i<count;i++){","        uint kind=lamp_kind(l);","upper.x=world;").replace("constant LampData","const LampData")
assert "if(isfinite(end)||c<=cos(.5f*l.y.w)||radius<=0.f)continue;" in s
assert "if(u.x<prob){" in s and "draw_emitter(b,cdf,p,u" in s
out=(Path(__file__).parent/"control.cpp").read_text()
for k,v in zip(["UNIT","HELPERS","IMPORTANCE","TOTAL","PROB","REST","F","LOOP"],[unit,helpers,importance,base+"if(world>0.f)"+worldadd,prob,rest,f+world+"return count+2;}\n",loop]):
    assert out.count("//@"+k)==1
    out=out.replace("//@"+k,v)
Path("lamps72/actual.cpp").write_text(out)
