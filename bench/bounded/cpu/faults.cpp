// Synthetic traversal responses only. No renderer or GPU submission.
#include "compat.h"
#include "shader.h"

static uint calls;
static bool stalled;
hit_record closest(const Scene*,ray r,uint){
    calls++;
    return {intersection_type::triangle,stalled?0.f:r.min_distance+0.01f,0,0,0,{}};
}
void all_hits(const Scene*,ray,uint,std::vector<hit_record>&hits){
    // All candidates match the source face and are rejected by continue.
    hits.resize(NB_QUERY_LIMIT+1,{intersection_type::triangle,0,0,0,0,{}});
}
int main(){
    float4 cam[14]={};
    cam[7].x=1024;
    ProjectMesh asset{};
    asset.flags=8; // pass-through boundary
    ProjectPlacement place{};
    constexpr uint no_medium=~0u;
    uint fault=0;
    SceneBuffers b{};
    b.cam=cam;b.mesh=&asset;b.places=&place;b.fault=&fault;
    ray r(float3{0,0,0},float3{1,0,0});
    transmit_scene(nullptr,b,r,0,no_medium,0);
    assert(fault==NB_BAD_QUERY && calls==NB_SHADOW_LIMIT);
    calls=fault=0;
    stalled=true;
    transmit_scene(nullptr,b,r,0,no_medium,0);
    assert(fault==NB_BAD_INTERVAL && calls==2);
    fault=0;
    uint net[4096]={};
    instance_ao(nullptr,b,ProjectHit{},NodePoint{},float3{0,0,1},float2{1,1},8,Sampler{},net);
    assert(fault==NB_BAD_QUERY);
    assert(!forward_hit(1,1,1) && !forward_hit(0,INFINITY,INFINITY));
    assert(forward_hit(1,1,1.1f));
    puts("PASS shadow bound, stalled interval, filtered query bound, finite forward progress");
}
