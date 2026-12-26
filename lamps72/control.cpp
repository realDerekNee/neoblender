#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cmath>
using uint=unsigned int;
using std::min;
using std::max;
struct RGB{float r,g,b;};
struct LampData {struct{RGB xyz;}power;struct{float xyz;}z;};
uint lamp_kind(const LampData&){return 2u;}
float maxc(RGB v){return max(v.r,max(v.g,v.b));}
float receiver_dir(uint){return 1.f;}
float dot(float a,float b){return a*b;}
//@UNIT
float draw_importance(const LampData& l,float p,uint receiver,bool temper){
    //@IMPORTANCE
    std::abort();
}
int draw(float x,const LampData* lamps,float cdf[2]){
    struct{float x;}u{x};
    struct{const LampData* lights;}b{lamps};
    uint count=2,receiver=0x02ff8080;
    float p=0;
    bool temper=false;
    //@TOTAL
    //@PROB
    if(u.x<prob)return 2;
    //@REST
    //@F
    //@LOOP
        return int(i);
    }
    return 3;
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
    return errors?1:0;
}
