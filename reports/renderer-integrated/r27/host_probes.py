"""Host checks of math in the packaged Metal helpers. Run from the source root
with Python 3 and clang++. No Metal compiler, GPU or scene inputs are used.
The actual device probes remain in huge/instanced/{range,rectangle,path_features}_test.rs.
"""
from pathlib import Path
import subprocess
import tempfile

root = Path("crates/neoblender-render/src/huge")
inst = (root / "instanced.metal").read_text()
base = (root / "base.metal").read_text()


def function(name):
    start = inst.index("inline " + name + "(")
    return inst[start:inst.index("\n}", start) + 2]


code = "\n".join(function(s) for s in [
    "float lamp_range", "float3 receiver_dir", "uint lamp_kind",
    "float light_importance", "float draw_importance", "float rectangle_solid_angle",
]) + "\n" + base[base.index("#define K_DIFFUSE 0u"):base.index("// See pathtracer.rs for the normalization")]
# Spell MSL's vector constructors and numeric conversion in Clang syntax.
code = code.replace("float3(uint3(k,k>>8,k>>16)&255u)",
                    "__builtin_convertvector((uint3{k,k>>8,k>>16}&255u), float3)")
code = code.replace("float2(-.5f,.5f)", "float2{-.5f,.5f}").replace("float3(0)", "float3{}")
code = code.replace("float2(0)", "float2{}").replace("float4(0)", "float4{}").replace("float3(1)", "float3{1,1,1}")
start = inst.index("float2 jitter=cameraSample.xy;")
stream = inst[start:inst.index("#if NB_FOOTPRINT", start)].replace("float2(.5f)", "float2{.5f,.5f}")
for adaptive in (0,1):
    for depth in (0,1):
        code += "\n#undef NB_ADAPTIVE\n#define NB_ADAPTIVE %d\n#undef NB_CAMERA_DEPTH\n" % adaptive
        if depth:
            code += "#define NB_CAMERA_DEPTH 1\n"
        code += ("float2 jitter%d%d(uint sid, float4 cameraSample){\n" % (adaptive, depth)) + stream + "return jitter;\n}\n"
native = (root.parent / "metal_pt.metal").read_text()
i = native.index("inline bool covered_departure(")
code += "\n" + native[i:native.index("\n}", i)+2]
code += "\n#undef NB_CLAMP_LAMPS\n#undef NB_LAMP_RANGE\n"
code += function("float3 clipped") + "\n" + function("float3 lamp_hits")
code = code.replace("float3 throughput=float3(1.f)", "float3 throughput=float3{1,1,1}")
code = code.replace("float3 radiance=0;", "float3 radiance={};")
code = code.replace("float2(dot(pos,l.x.xyz)/l.x.w,dot(pos,l.y.xyz)/l.y.w)",
                    "float2{dot(pos,l.x.xyz)/l.x.w,dot(pos,l.y.xyz)/l.y.w}")
header = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
using namespace std;
using uint = unsigned;
using uint3 = uint __attribute__((ext_vector_type(3)));
using float2 = float __attribute__((ext_vector_type(2)));
using float3 = float __attribute__((ext_vector_type(3)));
using float4 = float __attribute__((ext_vector_type(4)));
#define NB_LAMP_RANGE 1
#define NB_CLAMP_LAMPS 1
#define NB_NODES 1
#define NB_INSTANCED 1
#define NB_CAMERA_GUIDES 1
#define NB_ADAPTIVE 1
#define NB_WAVE 1
constexpr bool FC_FIXED_LOBES=false;
#define constant const
#define thread
struct LampData {float4 center,x,y,z,power,range;};
float dot(float3 x, float3 y){ float3 p=x*y; return p.x+p.y+p.z; }
float length(float3 x){ return sqrt(dot(x,x)); }
float maxc(float3 x){ return max(x.x,max(x.y,x.z)); }
float avg3(float3 x){ return (x.x+x.y+x.z)/3.f; }
float mix(float a,float b,float t){ return a+t*(b-a); }
float saturate(float t){ return clamp(t,0.f,1.f); }
float smoothstep(float a,float b,float x){
    float t=saturate((x-a)/(b-a));
    return t*t*(3.f-2.f*t);
}
float rsqrt(float x){ return 1.f/sqrt(x); }
float2 rsqrt(float2 v){ return {rsqrt(v.x),rsqrt(v.y)}; }
float2 asin(float2 v){ return {asinf(v.x),asinf(v.y)}; }
float3 abs(float3 v){ return {fabsf(v.x),fabsf(v.y),fabsf(v.z)}; }
#define device
struct SceneBuffers {const LampData *lights;};
struct TriV {float4 v0, e1, e2;};
struct Ctx {const TriV *triv;};
constexpr float PI_F=M_PI, INV_PI_F=M_1_PI;
float dot(float2 x,float2 y){return x.x*y.x+x.y*y.y;}
float2 abs(float2 v){return {fabsf(v.x),fabsf(v.y)};}
using int2 = int __attribute__((ext_vector_type(2)));
bool any(int2 v){return v.x||v.y;}
float3 cross(float3 a,float3 b){return a.yzx*b.zxy-a.zxy*b.yzx;}
float3 safe_normalize(float3 a){return a/length(a);}
bool reference_lamp(bool,bool,uint){return false;}
float restricted_probability(uint n){return 1.f/n;}
float pair_balance(float p,float q){return p*p/(p*p+q*q);}
"""
checks = r"""
int main() {
    LampData l={{},{1,0,0,2},{0,1,0,1},{0,0,1,0},{1,1,1,1},{}};
    const auto angle=[](double x,double y){return atan2(x*y,.75*sqrt(x*x+y*y+.75*.75));};
    const auto area=[&](double x){return angle(x,.3)-angle(x,-.7);};
    const double omega=area(1.3)-area(-.7);
    double max_omega=0, max_inv=0;
    for(int i=0;i<256;i++){
        float3 d={.3f,-.2f,-.75f}, off={}, unused={};
        float2 xi={(i%16+.5f)/16.f,(i/16+.5f)/16.f};
        float draw=rectangle_solid_angle(l,d,xi,off);
        float hit=rectangle_solid_angle(l,d,float2{-1,-1},unused);
        assert(abs(off.x)<=1 && abs(off.y)<=.5 && abs(draw-hit)<1e-6);
        max_omega=max(max_omega,abs(double(draw)-omega));
        double x=.3+off.x, y=off.y-.2;
        auto vertical=[&](double v){return v/sqrt(.75*.75+x*x+v*v);};
        double u=(area(x)-area(-.7))/omega;
        double v=(vertical(y)-vertical(-.7))/(vertical(.3)-vertical(-.7));
        max_inv=max({max_inv,abs(u-xi.x),abs(v-xi.y)});
        assert(rectangle_solid_angle(l,float3{0,0,-1000},xi,unused)==0);
        assert(rectangle_solid_angle(l,float3{1,0,0},xi,unused)==0);
        assert(length(unused)==0);
    }
    assert(max_omega<1e-5 && max_inv<2e-5);
    printf("rectangle 256/256, max omega error %.8g, max inverse error %.8g\n",max_omega,max_inv);
    l.y.w=2; l.z.w=1;
    float4 ranges[]={{0,0,1,1},{0,.5,1,0},{0,.5,0,1}};
    float3 points[]={{0,0,1},{2,0,1},{4,0,1},{0,0,-1}};
    float r[3][4];
    for(int i=0;i<3;i++){
        l.range=ranges[i];
        for(int j=0;j<4;j++){
            r[i][j]=light_importance(l,points[j],0);
            assert(draw_importance(l,points[j],0,false)==r[i][j]);
            assert(draw_importance(l,points[j],0,true)==sqrt(max(0.f,r[i][j])));
        }
        assert(r[i][3]==0);
    }
    for(int j=0;j<4;j++)assert(r[0][j]==r[2][j]);
    assert(abs(r[1][0]/r[0][0]-.5f)<1e-5 && r[1][1]>0 && r[1][1]<r[0][1]);
    assert(r[0][2]>0 && r[1][2]==0);
    puts("range 3 profiles x 4 receiver positions passed");
    Aov glass={}, mixed={}, rough={}, empty={};
    float f=0;
    auto check=[](float3 v,float w,float4 expected){
        for(int j=0;j<3;j++)assert(abs(v[j]-expected[j])<1e-5);
        assert(abs(w-expected.w)<1e-5);
    };
    feature_lobe(glass,float3{.25f,.5f,.75f},float3{1,0,0},0);
    float3 tp=deferred_albedo(glass,float3{},f);
    check(tp,f,float4{.25f,.5f,.75f,0});
    feature_lobe(mixed,float3{.25f,.25f,.25f},float3{0,1,0},1.f);
    feature_lobe(mixed,float3{.75f,.75f,.75f},float3{1,0,0},0);
    float3 through=deferred_albedo(mixed,float3{.125f,.125f,.125f},f);
    check(through,f,float4{.5,.5,.5,.5});
    check(tp*mixed.diffuse*f,mixed.normal.y,float4{.03125,.0625,.09375,.25});
    feature_lobe(rough,float3{1,1,1},float3{0,0,1},.075f);
    float3 stop=deferred_albedo(rough,float3{},f);
    check(stop,f,float4{0,0,0,1});
    check(rough.diffuse,rough.nonspec_w,float4{.5,.5,.5,.5});
    float3 pass=deferred_albedo(empty,float3{.5f,1,0},f);
    check(pass,f,float4{.5,1,0,0});
    check(deferred_albedo(empty,float3{1e-5f,1e-5f,1e-5f},f),0,float4{});
    puts("guides 7/7 vectors passed");
    Closure surface={};
    Lobe matte={K_DIFFUSE,1.f,1.f,.25f,float3{0,1,0}};
    Lobe mirror={K_METAL,0.f,-1.f,.75f,float3{1,0,0}};
    Aov pair={};
    push_lobe(surface,matte,float3{.25f,.25f,.25f},1.f,true,pair);
    push_lobe(surface,mirror,float3{.75f,.75f,.75f},0.f,true,pair);
    check(first_guide_normal(pair),pair.sum_w,float4{.75f,.25f,0,1});
    check(first_guide_normal(empty),empty.sum_w,float4{});
    check(pair.spec_alb,pair.nonspec_w,float4{0,0,0,.25f});
    check(pair.diff_alb,0,float4{.25f,.25f,.25f,0});
    check(pair.specular,0,float4{.75f,.75f,.75f,0});
    float4 sample={.3f,.1f,.44f,.22f};
    for(uint s=0;s<3;s++){
        float2 want=s==0?float2{.5f,.5f}:sample.xy;
        assert(!any(jitter11(s,sample)!=want) && !any(jitter10(s,sample)!=want));
        assert(!any(jitter01(s,sample)!=sample.xy) && !any(jitter00(s,sample)!=sample.xy));
    }
    puts("R27 lamp weights, 12 adaptive/depth draws, weighted normal, diffuse and deferred colours passed");
    LampData lights[]={
        {{0,0,1,0},{1,0,0,1},{0,1,0,1},{0,0,-1,1},{9*PI_F,0,0,2},{}},
        {{0,0,2,0},{1,0,0,1},{0,1,0,1},{0,0,-1,1},{0,6*PI_F,0,2},{}}
    };
    const float4 expected[]={{9,6,0,0},{6,6,0,0},{4.5,6,0,0}};
    for(int i=0;i<3;i++) {
        float3 throughput={i==2?.5f:1.f,1,1};
        float3 value=lamp_hits(SceneBuffers{lights},2,2.f,float3{},float3{0,0,1},
                               0.f,3.f,2u,0.f,false,0u,1u,throughput,i?2.f:0.f);
        check(value,0,expected[i]);
    }
    puts("independent lamp clamping 3/3 vectors passed");
    const TriV triangles[]={
        {{0,0,0,0},{1,0,0,0},{0,1,0,0}},
        {{0,0,0,0},{0,0,0,0},{0,0,0,0}},
        {{.25,0,0,0},{.25,0,0,0},{0,.25,0,0}},
        {{0,.5,0,0},{.25,0,0,0},{0,.25,0,0}},
    };
    const uint contacts[]={4,0,0,0,3,1,2,3};
    // A degenerate face cannot occlude. The other two only cover subregions.
    auto hit=[&](float x,float y){return covered_departure(Ctx{triangles},contacts,0,float2{x,y});};
    assert(!hit(.01,.02) && hit(.25,0) && hit(.3,.1) && hit(.125,.625));
    assert(!hit(.4,.2) && !hit(.35,.55) && !hit(.8,.05) && hit(.1,.55));
    puts("coplanar mask 8/8 points including degenerate, edge and uncovered regions passed");
}
"""
with tempfile.TemporaryDirectory() as temp:
    binary = Path(temp) / "host-probes"
    subprocess.run(["clang++", "-std=c++20", "-O2", "-x", "c++", "-", "-o", binary],
                   input=header + code + checks, text=True, check=True)
    subprocess.run([binary], check=True)
