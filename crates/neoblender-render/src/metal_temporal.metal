#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct View { float4 eye, fwd, right, up; };
struct Inputs { View camera, left, right, before, after; uint4 size; float4 weights; };
inline float3 ray_for(constant Inputs &p, uint2 xy) {
    float2 q=(float2(xy)+.5f)*2.f/float2(p.size.xy)-1.f;
    return p.camera.fwd.xyz + p.camera.right.xyz*(q.x*p.camera.right.w)
                            - p.camera.up.xyz*(q.y*p.camera.up.w);
}
// Single unjittered primary: never reproject a depth averaged across silhouettes.
kernel void primary_depth(constant Inputs &p [[buffer(0)]],device float *depth [[buffer(1)]],
    primitive_acceleration_structure as [[buffer(2)]],uint2 xy [[thread_position_in_grid]]) {
    intersector<triangle_data> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    auto hit=query.intersect(ray(p.camera.eye.xyz,ray_for(p,xy),0.f,INFINITY),as);
    depth[xy.y*p.size.x+xy.x]=hit.type==intersection_type::triangle ? hit.distance : 1.e10f;
}
inline float4 cubic(float t){
    float t2=t*t, t3=t2*t;
    return float4(-.5f*t+t2-.5f*t3,1.f-2.5f*t2+1.5f*t3,.5f*t+2.f*t2-1.5f*t3,-.5f*t2+.5f*t3);
}
inline uint index_clamped(int2 xy,uint2 size) {
    uint2 uv=uint2(clamp(xy,int2(0),int2(size)-1));
    return uv.y*size.x+uv.x;
}
inline float4 project_color(constant View &v, float3 world, uint2 size,
    device const packed_float3 *color,device const float *depth){
    float3 d=world-v.eye.xyz;
    float z=dot(d,v.fwd.xyz);
    if(z<=1.e-6f) return 0.f;
    float2 uv=(.5f+.5f*float2(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)/z)*float2(size)-.5f;
    if(any(uv<-.5f)||any(uv>float2(size)-.5f))return 0.f;
    int2 xy=int2(floor(uv));
    float2 t=uv-float2(xy);
    float4 wx=cubic(t.x),wy=cubic(t.y);
    float3 rgb=0.f,lo=INFINITY,hi=0.f;
    float mismatch=INFINITY, nearest=INFINITY;
    for (int y=0;y<4;y++){
        float3 row=0.f;
        for(int x=0;x<4;x++){
            uint j=index_clamped(xy+int2(x-1,y-1),size);
            nearest=min(nearest,depth[j]);
            float3 c=sqrt(max(0.f,float3(color[j])));
            row+=c*wx[x];
            if(x>=1&&x<=2&&y>=1&&y<=2){
                lo=min(lo,c); hi=max(hi,c);
                mismatch=min(mismatch,abs(depth[j]-z));
            }
        }
        rgb+=row*wy[y];
    }
    rgb=clamp(rgb,lo,hi);
    // Reject any foreground occluder in the reconstruction footprint. A
    // single matching background sample does not validate the other 15 taps.
    float mask=1.f-smoothstep(.004f,.025f,max(mismatch,z-nearest)/z);
    return float4(rgb,mask);
}
// Harmonic-mean tangents constrain brightness to the two visible values.
// A sweep passing a flat surface need not move linearly between observations.
inline float3 tangent(float3 change, float3 other) {
    float3 harmonic=sign(change)*2.f*abs(change)*abs(other)/max(abs(change)+abs(other),1.e-6f);
    return select(float3(0.f),harmonic,change*other>0.f);
}
kernel void resolve_frame(constant Inputs &p [[buffer(0)]], device const float *depth [[buffer(1)]],
    device const packed_float3 *left [[buffer(2)]], device const packed_float3 *right [[buffer(3)]],
    device const float *ld [[buffer(4)]],device const float *rd [[buffer(5)]],
    device atomic_uint *count [[buffer(6)]],device packed_float3 *out [[buffer(7)]],
    device uint *indices [[buffer(8)]],
    device const packed_float3 *prior [[buffer(9)]], device const packed_float3 *later [[buffer(10)]],
    device const float *pd [[buffer(11)]],device const float *nd [[buffer(12)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 size=p.size.xy;
    uint idx=xy.y*size.x+xy.x;
    // Dilate foreground motion into the narrow reconstruction footprint.
    float z=depth[idx];
    bool edge=false;
    for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++) {
        float d=depth[index_clamped(int2(xy)+int2(x,y),size)];
        if(abs(x)<=1&&abs(y)<=1) edge |= abs(d-depth[idx])>.022f*depth[idx];
        z=min(z,d);
    }
    float3 world=p.camera.eye.xyz+z*ray_for(p,xy);
    float4 a=project_color(p.left,world,size,left,ld), b=project_color(p.right,world,size,right,rd);
    float t=p.weights.x;
    float2 w=float2((1.f-t)*a.w,t*b.w);
    float3 c=(a.rgb*w.x+b.rgb*w.y)/max(1.e-6f,w.x+w.y);
    if (!edge && min(a.w,b.w)>.99f) {
        float3 d=b.rgb-a.rgb;
        float3 start=d,end=d;
        if (p.weights.y>0.f) {
            float4 v=project_color(p.before,world,size,prior,pd);
            if (v.w>.99f) start=tangent(d,(a.rgb-v.rgb)*p.weights.y);
        }
        if (p.weights.z>0.f) {
            float4 v=project_color(p.after,world,size,later,nd);
            if (v.w>.99f) end=tangent(d,(v.rgb-b.rgb)*p.weights.z);
        }
        c+=t*(1.f-t)*((1.f-t)*(start-d)-t*(end-d));
    }
    // At an occlusion the two pixel filters integrate different visible
    // surfaces. Trace this pixel again using the still's exact sample set.
    out[idx]=c*c;
    if (edge || w.x+w.y<.01f) {
        uint k=atomic_fetch_add_explicit(count,1u,memory_order_relaxed);
        indices[k]=idx;
    }
}
