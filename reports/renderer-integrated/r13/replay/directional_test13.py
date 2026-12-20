"""CPU control-flow test of the exact old and new Metal exit functions. No pixel or timing claim."""
from pathlib import Path
import json,subprocess as sp
import lane13 as l
src=Path('crates/neoblender-render/src/metal_pt.metal')
tmp=Path('.integrate/directional13')
out=l.o/'directional'
old=src.read_text()
after=(tmp/src).read_text()
assert len(after)>len(old)
assert 'if (use_directional(c) || kind == K_COAT) return 1.f;' in after
assert 'if c.directional { return (f, pdf); }' in (src.parent/'pathtracer.rs').read_text()
def extract(text,name):
    start=text.index('inline float exit_layer(')
    body=text[start:text.index('\n}',start)+2]
    return body.replace('thread const','const').replace('inline float exit_layer(','inline float '+name+'(')
direction=old[old.index('inline bool use_directional('):old.index('inline uint allowed_caustics')].replace('thread const','const')
preamble=r'''
#include <cmath>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <random>
using namespace std;
using uint=unsigned;
constexpr uint K_DIFFUSE=0, K_SPEC=1, K_METAL=2, K_COAT=3, K_GLASS=4;
constexpr float COAT_IOR=1.5f;
bool FC_FIXED_LOBES;
struct float3 { float x,y,z; };
struct float2 { float x,y; };
struct Lobe { uint kind; float sw; float3 weight; float intrinsic; float3 n; float eta; };
struct Closure { bool directional; float *tab; Lobe lobes[5]; uint n; };
inline float dot(float3 a,float3 b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
// Variable positive table responses. Count whether a branch calls into any lookup.
int calls=0;
inline float layer_reflection(const float *,float alpha,float mu,float eta) {
    ++calls;
    return min(0.9f,0.05f*(1.0f+alpha)*(1.0f+eta)*(1.0f-mu*mu)+.03f);
}
inline float2 coat_loss(const float*,float,float mu,float,float) {
    ++calls;
    return float2{.03f*mu,.04f};
}
'''
test=r'''
int main(){
    mt19937 gen(128094);
    uniform_real_distribution<float> f(.01f,.99f);
    int checked=0, changed=0, was=0, now=0, neutral=0, reciprocal=0;
    for(int fixed=0;fixed<2;++fixed)for(int directional=0;directional<2;++directional) {
        FC_FIXED_LOBES=fixed;
        for(int j=0;j<1024;++j) {
            Closure c{}; c.directional=directional;
            for(uint k:{K_COAT,K_SPEC}){
                if (!(j & (k==K_COAT?1:2))) continue;
                auto &l=c.lobes[fixed?k:c.n++];l.kind=k;l.sw=f(gen);l.weight={f(gen),0,0};
                l.intrinsic=f(gen);l.n={0,0,1};l.eta=1.0f+f(gen);
            }
            float3 wo={0,0,f(gen)};
            for(uint kind=K_DIFFUSE;kind<=K_GLASS;++kind){
                ++checked;
                calls=0; float a=orig(c,kind,wo); int before=calls;
                calls=0; float b=patched(c,kind,wo);
                assert(isfinite(a)&&isfinite(b));
                if(use_directional(c)) {
                    ++neutral;changed+=a!=1.f; was+=before; now+=calls;
                    assert(b==1.f && calls==0);
                } else {++reciprocal;assert(a==b&&calls==before);}
            }
        }
    }
    assert(NB_REF || changed>0);
    printf("{\"checked\":%d,\"reciprocal_identical\":%d,\"directional_neutral\":%d,\"old_non_neutral\":%d,\"directional_lookup_calls_before\":%d,\"directional_lookup_calls_after\":%d}\n",checked,reciprocal,neutral,changed,was,now);
}
'''
cc=tmp/'exit_dispatch.cpp'
cc.write_text('\n'.join((preamble,direction,extract(old,'orig'),extract(after,'patched'),test)))
results={}
for mode in (0,1):
    exe=tmp/f'dispatch-{mode}'
    sp.run(['xcrun','clang++','-std=c++17','-O1','-ffp-contract=off',f'-DNB_REF={mode}',cc,'-o',exe],check=True)
    results[str(mode)]=json.loads(sp.check_output([exe]))
l.write(results,out/'dispatch.json')
print(results)
