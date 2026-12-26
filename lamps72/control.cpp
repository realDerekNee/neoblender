#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>
#include <cstdint>
#include <cmath>
using uint=unsigned int;
using std::fma;
using std::min;
using std::max;
struct RGB{float r,g,b;};
struct LampData {struct{RGB xyz;}power;struct{float xyz;}z;};
uint lamp_kind(const LampData&){return 2u;}
float maxc(RGB v){return max(v.r,max(v.g,v.b));}
float receiver_dir(uint){return 1.f;}
float dot(float a,float b){return a*b;}
struct float2 {
    float x,y;
    explicit float2(float a):x(a),y(a){}
    float2(float a,float b):x(a),y(b){}
};
//@UNIT
//@HELPERS
float draw_importance(const LampData& l,float p,uint receiver,bool temper){
    //@IMPORTANCE
    std::abort();
}
int draw(float x,const LampData* lamps,float cdf[2],uint count=2,float world=0.f){
    struct{float x;}u{x};
    struct{const LampData* lights;}b{lamps};
    uint receiver=0x02ff8080;
    float p=0;
    bool temper=false;
    //@TOTAL
    //@PROB
    if(u.x<prob)return count;
    //@REST
    //@F
    //@LOOP
        return int(i);
    }
    return count+1;
}
int main(){
    constexpr uint grid=1u<<24;
    int errors=0;
    for(float p:{0.f,.5f}){
        float cdf[2]={0,p};
        uint budget=uint((1.f-p)*grid);
        for(uint blueSlots:{1u,2u,8u,64u}){
            for(bool flip:{false,true}){
                LampData lamps[2]{};
                lamps[flip].power.xyz={float(budget-blueSlots),0,0};
                lamps[!flip].power.xyz={0,0,float(blueSlots)};
                lamps[0].z.xyz=lamps[1].z.xyz=-1;
                std::array<uint,4> counts{};
                for(uint i=0;i<grid;++i)++counts[draw(to_unit((i<<8)|107),lamps,cdf)];
                assert(counts[2]==grid-budget && counts[3]==0);
                printf("p=%g blue=%u order=%s actual=%u red=%u mesh=%u\n",p,blueSlots,flip?"BR":"RB",counts[!flip],counts[flip],counts[2]);
                if(counts[!flip]!=blueSlots)++errors;
            }
        }
    }
    printf("mismatches=%d/16\n",errors);
    // Exact integer comparisons on the full grid. We use dyadic mesh
    // probabilities with exact normalized totals to isolate the boundary.
    uint64_t checked=0,wrong=0;
    for(uint mesh:{0u,grid/4,grid/2}){
        float cdf[2]={0,float(mesh)/grid};
        for(uint first:{1u,5u}){
            LampData lamps[5]{};
            for(auto &l:lamps)l.z.xyz=-1;
            lamps[1].power.xyz={float(first),0,0};
            lamps[3].power.xyz={0,0,float(6-first)};
            for(uint i=0;i<grid;++i){
                const int expected=i<mesh?5:(uint64_t(i-mesh)*6<uint64_t(first)*(grid-mesh)?1:3);
                const int actual=draw(to_unit((i<<8)|107),lamps,cdf,5);
                if(actual!=expected){
                    if(wrong<5)printf("mesh=%u first=%u i=%u expected=%d got=%d\n",mesh,first,i,expected,actual);
                    ++wrong;
                }
                ++checked;
            }
        }
    }
    printf("integer boundary and black lamp checks=%llu mismatches=%llu\n",(unsigned long long)checked,(unsigned long long)wrong);
    // Make the residual round to negative zero and require the last live
    // source. The CPU branch uses IEEE f32. No claim about driver FTZ.
    for(int slot=0;slot<4;++slot){
        LampData lamps[4]{};
        for(auto &l:lamps)l.z.xyz=-1;
        lamps[slot].power.xyz={0,0,std::numeric_limits<float>::min()};
        float zero[2]={0,0};
        int actual=draw(to_unit(0xffffffffu),lamps,zero,4);
        printf("tail slot=%d got=%d\n",slot,actual);
        if(actual!=slot)++errors;
    }
    LampData allDark[3]{};
    float cdf[2]={0,0};
    assert(draw(0.f,allDark,cdf,3)==4);
    return errors||wrong?1:0;
}
