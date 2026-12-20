// Dilated edge-aware filtering of *each* full-resolution observation.
// The geometry and measured illumination gradient gate every scale.
// No radiance from the downsampled allocation guide is used.
kernel void spatial_irrad(constant uint4 &p [[buffer(0)]],
    device const Surface* depth [[buffer(1)]],
    device const packed_float3* src [[buffer(2)]],
    device packed_float3* dst [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint i=xy.y*p.x+xy.x;
    Surface a=depth[i];
    float3 c=src[i];
    if(a.obj==0xffffffffu || gloss_of(a)>.08f){dst[i]=c;return;}
    int step=int(p.z);
    float risk=risk_of(a);
    float decay=p.w==0?6.f:(p.w==1?14.f:(p.w==2?43.f:107.f));
    float support=p.w==0?1.f:(p.w==1?1.f-smoothstep(.27f,.68f,risk):
        (p.w==2?1.f-smoothstep(.08f,.31f,risk):1.f-smoothstep(.02f,.135f,risk)));
    if(moves(a) && p.w>=2) support=0.f;
    if(support<=0.f){dst[i]=c;return;}
    float3 n=float3(a.normal.xyz);
    float4 sum=float4(c,1.f);
    float seam=0.f;
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        if(!x && !y)continue;
        uint j=index_clamped(int2(xy)+int2(x,y)*step,p.xy);
        Surface b=depth[j];
        float3 dn=float3(b.normal.xyz)-n;
        float turn=dot(dn,dn);
        if(b.obj!=a.obj || gloss_of(b)>.08f || abs(a.z-b.z)>a.z*(.006f+.004f*step) || turn>.007f){
            seam+=1.f;
            continue;
        }
        float3 q=src[j];
        float3 dv=(q-c)/(q+c+.052f);
        float f=dot(dv,dv);
        float w=exp2(-decay*f-450.f*turn);
        if(p.w>1)w*=1.f-smoothstep(.13f,.52f,risk_of(b));
        sum+=w*float4(q,1.f);
    }
    // Preserve the original estimate where a contour crosses the stencil.
    float k=support*(1.f-smoothstep(.01f,3.f,seam));
    dst[i]=mix(c,sum.xyz/sum.w,k);
}
