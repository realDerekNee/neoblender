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
#include <array>
using std::sqrt;
using std::max;
#define NB_EMISSION_DRAW 1
#define NB_CLAMP_LAMPS 1
struct SampledLamp{float misPdf, mixedPdf, clampWeight;};
//@WEIGHTS
//@LIMIT
struct Draw{ProjectHit id;uint slot;};
Draw pick(const float* cdf, float value){
    struct {float x;} u{value};
    //@HEAD
    return {h,lo};
}
float rotate(uint shift,uint sid,uint spp){
    struct {uint spp;} batch{spp};
    struct {float x;} lu;
    //@ROTATE
    return lu.x;
}
float proposal(const float* cdf, uint lo, float area, float density, bool trans, float ref, SampledLamp& v){
    float n2=4.f*area*area, d2=1.f, cosine=2.f*area;
    struct {uint flags;} mesh{trans?1u:0u};
    //@MASS
    //@MEASURE
    return pdf;
}
float clipped(float x,float threshold){return threshold>0.f?min(x,threshold):x;}
float hit_part(bool sampled, bool trans, float density, float light,float pdf,float value,float limit){
    struct {uint flags;} mesh{trans?1u:0u};
    float n2=4.f,d2=1.f,cosine=2.f;
    //@HIT
}
int main(){
    std::ifstream file("crates/neoblender-render/large72-cdf.bin",std::ios::binary);
    SceneBuffers b{};
    b.places[3]={-3.f,8192.f};
    auto id=source_ids(b,3u,0u);
    assert(id.x==2 && id.y==8192);
    constexpr uint grid=1u<<24;
    uint checks=0,loops=0;
    for(uint fixture=0;fixture<6;fixture++){
        float cdf[12];
        assert(file.read((char*)cdf,sizeof(cdf)));
        float prob=cdf[1],density=cdf[11];
        const uint count=as_type<uint>(cdf[0]);
        if(count==0){
            assert(fixture==5 && prob==0);
            assert(hit_part(false,false,density,density,0.2f,1.f,0.f)==1.f);
        }
        for(uint spp:{1u,3u,16u,97u,8192u}){
            uint sid=spp-1;
            std::array<uint,4> hits{};
            for(uint i=0;i<grid;i++){
                const float x=rotate((i<<8)|213u,sid,spp);
                if(x>=prob){++hits[3];continue;}
                auto [h,k]=pick(cdf,x);
                assert(h.instance_id==2 && h.primitive_id==8191+k && k<count);
                ++hits[k];
            }
            ++loops;
            for(uint j=0;j<count;j++){
                const uint width=uint(cdf[4+3*j]*grid)-(j?uint(cdf[1+3*j]*grid):0);
                assert(hits[j]==width && width>0);
                if(fixture==0 && j<2)assert(hits[j]==1);
                for(float area:{1.f,0.01f,1073.f})for(bool trans:{false,true})
                for(float ratio:{0.25f,1.f,4.f})for(float bpdf:{density,0.01f,3.f}){
                    float ref=density*ratio;
                    SampledLamp l{};
                    float pdf=proposal(cdf,j,area,density,trans,ref,l);
                    float true_pdf=float(hits[j])/grid/area;
                    assert(std::abs(pdf/true_pdf-1.f)<2e-6f);
                    float w=direct_weight(l,bpdf);
                    float reciprocal=hit_part(true,trans,density,ref,bpdf,1,0);
                    assert(std::abs(w*true_pdf/pdf+reciprocal-1.f)<3e-6f);
                    // Check the clipped estimator against the reference
                    // measure with a clamp that binds the brighter samples.
                    float limit=0.03125f;
                    float direct=clipped(w/pdf,direct_limit(limit,l))*true_pdf;
                    float indirect=hit_part(true,trans,density,ref,bpdf,1.f/bpdf,limit)*bpdf;
                    float expected=clipped(pair_balance(ref,bpdf)/ref,limit)*ref
                                  +clipped(pair_balance(bpdf,ref)/bpdf,limit)*bpdf;
                    assert(std::abs((direct+indirect)/expected-1.f)<5e-6f);
                    ++checks;
                }
            }
            assert(hits[3]==grid-uint(prob*grid));
            if(spp==16)printf("cdf fixture=%u hits=%u,%u,%u lamps=%u source=%u:%u\n",fixture,hits[0],hits[1],hits[2],hits[3],id.x,id.y);
        }
    }
    printf("scalar rotations=%u grid=%u proposal and MIS controls=%u\n",loops,grid,checks);
}
