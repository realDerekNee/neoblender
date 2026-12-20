// Accumulate irradiance before the spatial network, in scene-linear space.
// Count the current shutter first, then adjust only its RGB estimate. The
// independent color, validity and effective weight live in a separate plane.
inline float3 sample_probe(device const packed_float3 *im,float2 xy,uint2 dim,uint2 full) {
    float2 t=(xy+.5f)*float2(dim)/float2(full)-.5f;
    int2 lo=int2(floor(t));
    float2 w=fract(t);
    float3 a=im[index_clamped(lo,dim)];
    float3 b=im[index_clamped(lo+int2(1,0),dim)];
    float3 c=im[index_clamped(lo+int2(0,1),dim)];
    float3 d=im[index_clamped(lo+int2(1,1),dim)];
    return mix(mix(a,b,w.x),mix(c,d,w.x),w.y);
}
kernel void gather_radiance(constant Inputs &p [[buffer(0)]],constant uint &reset [[buffer(1)]],
    device float4 *rgb [[buffer(2)]],device const float4 *albedo [[buffer(3)]],
    device float4 *writePlane [[buffer(4)]], device const float4 *readPlane [[buffer(5)]],
    device const Surface *depth [[buffer(6)]],device const Surface *previous [[buffer(7)]],
    device const packed_float3 *guide [[buffer(8)]],device const packed_float3 *prior [[buffer(9)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 dim=p.size.xy;
    uint i=xy.y*dim.x+xy.x;
    float n=albedo[i].w;
    float3 fresh=rgb[i].xyz/n;
    Surface a=depth[i];
    // Histories never cross a glossy bevel, animated surface, or background miss.
    writePlane[i]=0.f;
    if(n>=16.f || a.obj==0xffffffffu || moves(a) || gloss_of(a)>.08f) return;
    writePlane[i]=float4(fresh,n);
    if(reset) return;
    float3 world=p.camera.eye.xyz+ray_for(p,xy)*a.z;
    float3 d=world-p.left.eye.xyz;
    float z=dot(d,p.left.fwd.xyz);
    if(z<=0.f)return;
    float2 uv=(.5f+.5f*float2(dot(d,p.left.right.xyz)/p.left.right.w,
         -dot(d,p.left.up.xyz)/p.left.up.w)/z)*float2(dim)-.5f;
    if(any(uv<0.f)||any(uv>=float2(dim)-1.f))return;
    int2 lo=int2(floor(uv));
    float2 w=fract(uv);
    float3 old=0.f;
    float priorCount=0.f;
    for(int y=0;y<2;y++)for(int x=0;x<2;x++){
        uint at=uint(lo.y+y)*dim.x+uint(lo.x+x);
        Surface b=previous[at];
        float3 dn=float3(b.normal.xyz-a.normal.xyz);
        float4 sample=readPlane[at];
        if(b.obj!=a.obj || abs(b.z-z)>.003f*z || sample.w==0.f || dot(dn,dn)>.001f) return;
        float weight=(x?w.x:1.f-w.x)*(y?w.y:1.f-w.y);
        old+=weight*sample.xyz;
        priorCount+=weight*sample.w;
    }
    float3 currentLight=sample_probe(guide,float2(xy),p.size.zw,dim);
    float3 priorLight=sample_probe(prior,uv,p.size.zw,dim);
    float3 change=(currentLight-priorLight)/(currentLight+priorLight+.036f);
    // Discard history as lighting diverges, before filtering the raw bundle.
    float l2=dot(change,change);
    float trust=(1.f-smoothstep(.003f,.045f,l2))*(1.f-smoothstep(.12f,.5f,risk_of(a)));
    float h=min(priorCount,10.f)*trust;
    if(h<=.001f)return;
    float3 filtered=(fresh*n+old*h)/(n+h);
    writePlane[i]=float4(filtered,n+h);
    rgb[i].xyz=filtered*n;
}
