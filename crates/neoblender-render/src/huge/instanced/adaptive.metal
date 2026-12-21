// Pilot samples belong to the film. Estimate the variance of each pixel's
// path radiance before spatial filtering, so texture contrast is not noise.
// Use sqrt intensity for a bounded response to highlights. Pool only the
// variances over an 8x8 tile. No RGB or guidance is shared between pixels.
constant uint pilot_count = ((4u + NB_GROUP - 1u) / NB_GROUP) * NB_GROUP;
inline uint tile_address(uint2 xy, uint width){
    return (xy.y/8u)*((width+7u)/8u)+xy.x/8u;
}

kernel void estimate_instanced(constant Batch &batch [[buffer(1)]],
        constant float &target [[buffer(2)]], device const Frame *paths [[buffer(13)]],
        device float2 *moments [[buffer(14)]], device uint *budgets [[buffer(25)]],
        uint2 xy [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]){
    uint i=xy.y*batch.w+xy.x;
    float2 sums=0.f;
    if(xy.x<batch.w && xy.y<batch.h){
        if(batch.sample) sums=moments[i];
        for(uint lane=0;lane<NB_GROUP;lane++){
            float3 rgb=paths[i+lane*batch.w*batch.h].rgb.xyz;
            float l=sqrt(max(0.f,avg3(rgb)));
            sums+=float2(l,l*l);
        }
        if(batch.sample+NB_GROUP<min(pilot_count,batch.spp)) moments[i]=sums;
    }
    if(batch.sample+NB_GROUP<min(pilot_count,batch.spp))return;
    if(batch.spp<=pilot_count){
        if(!tid)budgets[tile_address(xy,batch.w)]=batch.spp;
        return;
    }
    threadgroup float variance[64];
    variance[tid]=max(0.f,sums.y-sums.x*sums.x/float(pilot_count))/float(pilot_count-1u);
    for(uint stride=32u;stride;stride>>=1u){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<stride)variance[tid]+=variance[tid+stride];
    }
    if(tid==0u){
        uint area=min(8u,batch.w-xy.x)*min(8u,batch.h-xy.y);
        // Estimated standard error of the mean = sigma / sqrt(n).
        float wanted=variance[0]/(float(area)*target*target);
        uint groups=uint(ceil(min(wanted,float(batch.spp))/float(NB_GROUP)));
        budgets[tile_address(xy,batch.w)]=min(batch.spp,max(pilot_count,groups*NB_GROUP));
    }
}

// Each destination owns a complete, equally weighted prefix. A source
// cell remains active for as long as any filter footprint can still use it.
// This also prevents loading stale samples from lanes that have stopped.
inline bool needs_camera(uint2 xy,constant Batch &batch,device const uint *budgets){
    if(batch.sample<min(pilot_count,batch.spp))return true;
    uint tile=tile_address(xy,batch.w);
    if(batch.sample<budgets[tile])return true;
    constexpr uint r=NB_FILTER_GAUSS?2u:1u;
    uint2 lo=max(xy,uint2(r))-r;
    uint2 hi=min(xy+r,uint2(batch.w,batch.h)-1u);
    uint2 a=lo/8u,b=hi/8u;
    if(all(a==b))return false;
    uint stride=(batch.w+7u)/8u;
    return batch.sample<max(max(budgets[a.y*stride+a.x],budgets[a.y*stride+b.x]),
                            max(budgets[b.y*stride+a.x],budgets[b.y*stride+b.x]));
}
