#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
using uint=uint32_t;
using std::min;
template<typename T> T as_type(float x){ return std::bit_cast<T>(x); }
struct ProjectHit{uint instance_id,primitive_id;};
struct SceneBuffers {struct Entry {float mask, random;} places[4];};
struct uint2 {uint x,y;};
//@UNIT
//@IDS
ProjectHit pick(const float* cdf, float density, float value){
    struct {float x;} u{value};
    //@HEAD
    return h;
}
int main(){
    float cdf[12];
    assert(std::ifstream("crates/neoblender-render/large72-cdf.bin",std::ios::binary).read((char*)cdf,sizeof(cdf)));
    SceneBuffers b{};
    b.places[3]={-3.f,65536.f};
    auto id=source_ids(b,3u,0u);
    assert(id.x==2 && id.y==65536);
    int counts[4]={};
    for(uint i=0;i<(1u<<24);++i){
        float x=to_unit(i<<8);
        if(x>=cdf[1]*cdf[11]){counts[3]++;continue;}
        auto hit=pick(cdf,cdf[11],x);
        assert(hit.instance_id==2 && hit.primitive_id>=65535 && hit.primitive_id<=65537);
        counts[hit.primitive_id-65535]++;
    }
    printf("emitter density=%.10g hits=%d,%d,%d lamps=%d recovered=%u:%u\n",cdf[11],counts[0],counts[1],counts[2],counts[3],id.x,id.y);
    cdf[10]=cdf[1]=8388608.f;
    assert(pick(cdf,0.5f/cdf[1],to_unit(1u<<8)).primitive_id==65536);
    return counts[1]==0;
}
