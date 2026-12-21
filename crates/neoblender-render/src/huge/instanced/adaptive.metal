// Pilot samples belong to the film. Estimate the variance of each pixel's
// path radiance before spatial filtering, so texture contrast is not noise.
// Use sqrt intensity for a bounded response to highlights. Pool only the
// variances over an 8x8 tile. No RGB or guidance is shared between pixels.
constant uint pilot_count = ((4u + NB_GROUP - 1u) / NB_GROUP) * NB_GROUP;
inline uint tile_address(uint2 xy, uint width){
    return (xy.y/8u)*((width+7u)/8u)+xy.x/8u;
}

// The first entries of scratch hold per-tile variance and radiant energy.
// Smaller lane groups need additional storage for the incomplete pilot.
inline uint tile_count(constant Batch &batch){
    return ((batch.w+7u)/8u)*((batch.h+7u)/8u);
}
kernel void estimate_instanced(constant Batch &batch [[buffer(1)]],
        device const Frame *paths [[buffer(13)]], device float2 *scratch [[buffer(14)]],
        uint2 xy [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]){
    uint i=xy.y*batch.w+xy.x;
    uint n=min(pilot_count,batch.spp);
    float2 sums=0.f;
    if(xy.x<batch.w && xy.y<batch.h){
        uint j=tile_count(batch)+i;
        if(batch.sample)sums=scratch[j];
        for(uint lane=0;lane<NB_GROUP;lane++){
            float3 rgb=paths[i+lane*batch.w*batch.h].rgb.xyz;
            float l=max(0.f,avg3(rgb));
            sums+=float2(sqrt(l),l);
        }
        if(batch.sample+NB_GROUP<n)scratch[j]=sums;
    }
    if(batch.sample+NB_GROUP<n)return;
    threadgroup float2 aggregate[64];
    float variance=max(0.f,sums.y-sums.x*sums.x/float(n))/max(1.f,float(n)-1.f);
    aggregate[tid]=float2(variance,sums.y/float(n));
    for(uint stride=32u;stride;stride>>=1u){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<stride)aggregate[tid]+=aggregate[tid+stride];
    }
    if(tid==0u){
        uint area=min(8u,batch.w-xy.x)*min(8u,batch.h-xy.y);
        scratch[tile_address(xy,batch.w)]=aggregate[0]/float2(float(area),1.f);
    }
}

// The camera target is relative to the pilot's mean radiance. Scaling a
// scene's lighting uniformly should not change its sampling effort.
kernel void allocate_instanced(constant Batch &batch [[buffer(1)]], constant float &target [[buffer(2)]],
        device const float2 *stats [[buffer(14)]],device uint *budgets [[buffer(25)]],
        uint tid [[thread_index_in_threadgroup]]){
    threadgroup float totals[256];
    float energy=0.f;
    uint count=tile_count(batch);
    for(uint i=tid;i<count;i+=256u)energy+=stats[i].y;
    totals[tid]=energy;
    for(uint stride=128u;stride;stride>>=1u){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<stride)totals[tid]+=totals[tid+stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean=totals[0]/float(batch.w*batch.h);
    float denominator=max(mean*target*target,1.e-20f);
    // The energy of a small subject can be diluted by a dark surround.
    // Measure how much of the image contributes signal above the pilot
    // variance floor. Use a continuous weight on partial and dim tiles.
    float support=0.f;
    uint columns=(batch.w+7u)/8u;
    for(uint i=tid;i<count;i+=256u){
        uint area=min(8u,batch.w-8u*(i%columns))*min(8u,batch.h-8u*(i/columns));
        support+=min(float(area),stats[i].y/denominator);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    totals[tid]=support;
    for(uint stride=128u;stride;stride>>=1u){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(tid<stride)totals[tid]+=totals[tid+stride];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float coverage=saturate(totals[0]/float(batch.w*batch.h));
    // Keep the original exposure when the uncovered fraction is within
    // the specified error tolerance. Fade continuously for sparse films.
    float fraction=min(1.f,coverage/max(1.f-target,1.e-6f));
    denominator/=sqrt(max(fraction,1.e-6f));

    // Estimate how much of the base budget the pilot would actually use.
    // Partial border tiles contribute only their real pixels. A sparse film
    // can spend unused paths in its hard tiles. A dense one cannot. This
    // forecast controls a ceiling, not a minimum or a per-pixel override.
    uint limit=batch.spp;
    constexpr uint base_cap=48u;
    if(batch.spp>base_cap && target<0.17f){
        float work=0.f;
        for(uint i=tid;i<count;i+=256u){
            uint area=min(8u,batch.w-8u*(i%columns))*min(8u,batch.h-8u*(i/columns));
            float paths=min(float(base_cap),stats[i].x/denominator);
            uint groups=uint(ceil(paths/float(NB_GROUP)));
            work+=float(area*max(pilot_count,groups*NB_GROUP));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        totals[tid]=work;
        for(uint stride=128u;stride;stride>>=1u){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(tid<stride)totals[tid]+=totals[tid+stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float cost=totals[0]/float(batch.w*batch.h);
        uint groups=uint(float(base_cap*base_cap)/(max(cost,1.f)*float(NB_GROUP)));
        limit=min(batch.spp,max(base_cap,groups*NB_GROUP));
    }
    for(uint i=tid;i<count;i+=256u){
        // The pilot contributes to the final average. Reusing a noisy
        // variance from just this tile makes low outliers stop early.
        // Pool similar, unconverged neighbors. Keep the local estimate on
        // flat tiles and at strong transitions in sampling demand.
        float v=stats[i].x;
        float base=denominator*float(pilot_count);
        if(v>base && v<denominator*float(limit)){
            uint stride=(batch.w+7u)/8u;
            uint2 p=uint2(i%stride,i/stride);
            float total=v;
            uint num=1;
            for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){
                uint2 q=uint2(int2(p)+int2(dx,dy));
                if(q.x>=stride || q.y>=(batch.h+7u)/8u || (!dx && !dy))continue;
                float other=stats[q.x+stride*q.y].x;
                if(other>base && other>=v*.25f && other<=v*4.f){ total+=other;++num; }
            }
            v=total/float(num);
        }
        float wanted=min(v/denominator,float(limit));
#ifdef NB_MEASURED_EDGES
        // Give a dim, noisy tile a local relative error floor even when
        // isolated specular paths dominate the frame average. Do not pool
        // its neighbours here or charge black tiles for their variance.
        uint area=min(8u,batch.w-8u*(i%columns))*min(8u,batch.h-8u*(i/columns));
        float local=stats[i].y/float(area);
        float floor_energy=max(mean*target*target*target*target,1.e-20f);
        float relative=stats[i].x/(max(local,floor_energy)*target*target);
        wanted=min(float(limit),max(wanted,relative));
#endif
        uint groups=uint(ceil(wanted/float(NB_GROUP)));
        budgets[i]=min(limit,max(pilot_count,groups*NB_GROUP));
    }
}

inline bool needs_camera(uint2 xy,constant Batch &batch,device const uint *budgets){
    return batch.sample<min(pilot_count,batch.spp)||batch.sample<budgets[tile_address(xy,batch.w)];
}
