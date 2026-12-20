// The hardware packet is already complete and counted when this kernel runs.
// Keep the effective temporal weight separate from n_done. In particular,
// neither history nor the downsampled probe ever contributes to sample counts.
inline float3 probe15(device const packed_float3 *a, float2 pixel, uint2 dim, uint2 full) {
    float2 q = (pixel+.5f)*float2(dim)/float2(full)-.5f;
    int2 lo = int2(floor(q));
    float2 uv = fract(q);
    float3 f00=a[index_clamped(lo,dim)], f10=a[index_clamped(lo+int2(1,0),dim)];
    float3 f01=a[index_clamped(lo+int2(0,1),dim)], f11=a[index_clamped(lo+1,dim)];
    return mix(mix(f00,f10,uv.x),mix(f01,f11,uv.x),uv.y);
}

kernel void gather_radiance(constant Inputs &p [[buffer(0)]],constant uint &reset [[buffer(1)]],
    device float4 *rgb [[buffer(2)]],device const float4 *albedo [[buffer(3)]],
    device float4 *target [[buffer(4)]], device const float4 *source [[buffer(5)]],
    device const Surface *depth [[buffer(6)]],device const Surface *previous [[buffer(7)]],
    device const packed_float3 *guide [[buffer(8)]],device const packed_float3 *prior [[buffer(9)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 dim=p.size.xy;
    uint i=xy.y*dim.x+xy.x;
    float n=albedo[i].w;
    Surface a=depth[i];
    target[i]=0.f;
    // Omit the two finest queues from both sides of the footprint.
    if (a.obj==0xffffffffu || n>=p.weights.x || moves(a) || gloss_of(a)>.08f ||
        risk_of(a)>.31f || n<1.f) return;
    float3 fresh=rgb[i].xyz/n;
    if (!all(isfinite(fresh))) return;
    target[i]=float4(fresh,n);
    if (reset!=0u) return;

    float3 world=p.camera.eye.xyz+ray_for(p,xy)*a.z;
    float3 d=world-p.left.eye.xyz;
    float z=dot(d,p.left.fwd.xyz);
    if (z<=1.e-5f) return;
    float2 uv=(.5f+.5f*float2(dot(d,p.left.right.xyz)/p.left.right.w,
               -dot(d,p.left.up.xyz)/p.left.up.w)/z)*float2(dim)-.5f;
    if (any(uv<0.f)||any(uv>=float2(dim)-1.f))return;
    int2 origin=int2(floor(uv));
    float2 f=fract(uv);
    float3 old=0.f;
    float count=0.f;
    for(int y=0;y<2;y++)for(int x=0;x<2;x++){
        uint j=uint(origin.y+y)*dim.x+uint(origin.x+x);
        Surface b=previous[j];
        float3 dn=float3(b.normal.xyz-a.normal.xyz);
        float4 t=source[j];
        if(b.obj!=a.obj || abs(b.z-z)>.003f*z || t.w<1.f || dot(dn,dn)>.00065f) return;
        float k=(x?f.x:1.f-f.x)*(y?f.y:1.f-f.y);
        old+=k*t.xyz;
        count+=k*t.w;
    }
    // The probe is independent of the primary estimates. Use it only to
    // discard observations whose light appears to have changed.
    float3 now=probe15(guide,float2(xy),p.size.zw,dim);
    float3 then=probe15(prior,uv,p.size.zw,dim);
    float3 dl=(now-then)/(now+then+.04f);
    float keep=(1.f-smoothstep(.007f,.065f,dot(dl,dl)))*
               (1.f-smoothstep(.085f,.29f,risk_of(a)));
    float h=min(count,min(5.f*n,76.f))*keep;
    if(h<=.001f) return;
    float3 estimate=(fresh*n+old*h)/(n+h);
    target[i]=float4(estimate,n+h);
    rgb[i].xyz=estimate*n;
}
