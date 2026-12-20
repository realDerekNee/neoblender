#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct TriG { float4 gn; half4 n0, n1, n2; uint mat, obj; };
// normal.w carries a pass-specific tag. On a moving set 1 is a moving
// primary and 2 a steep illumination gradient, 3 a changing reflection and 4 a
// grazing receiver. Tag 5 marks a rapidly changing grazing reflection.
// Static views use material flags for specular highlights and bright receivers.
struct Surface { float z; uint obj; half4 normal; };
struct View { float4 eye, fwd, right, up; };
struct Inputs { View camera, left, right, before, after; uint4 size; float4 weights; };
inline float3 ray_for(constant Inputs &p, uint2 xy) {
    float2 q=(float2(xy)+.5f)*2.f/float2(p.size.xy)-1.f;
    return p.camera.fwd.xyz + p.camera.right.xyz*(q.x*p.camera.right.w)
                            - p.camera.up.xyz*(q.y*p.camera.up.w);
}
// Single unjittered primary: never reproject a depth averaged across silhouettes.
kernel void primary_depth(constant Inputs &p [[buffer(0)]],device Surface *depth [[buffer(1)]],
    primitive_acceleration_structure as [[buffer(2)]],
    device const uint *map [[buffer(3)]],device const TriG *tris [[buffer(4)]],
    device const uint *flags [[buffer(5)]],device const packed_float3 *guide [[buffer(6)]],
    device const packed_float3 *oldGuide [[buffer(7)]],
    uint2 xy [[thread_position_in_grid]]) {
    intersector<triangle_data> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    auto hit=query.intersect(ray(p.camera.eye.xyz,ray_for(p,xy),0.f,INFINITY),as);
    Surface v = {1.e10f,0xffffffffu,half4(0)};
    if(hit.type==intersection_type::triangle){
        TriG tri=tris[map[hit.primitive_id]];
        float2 uv=hit.triangle_barycentric_coord;
        float3 n=float3(tri.n0.xyz)*(1.f-uv.x-uv.y)+float3(tri.n1.xyz)*uv.x+float3(tri.n2.xyz)*uv.y;
        v.z=hit.distance;
        v.obj=tri.obj;
        v.normal=half4(half3(dot(n,n)>1.e-12f?normalize(n):tri.gn.xyz),(flags[tri.obj]&2u)?-1.h:half((flags[tri.obj]>>2)&1u));
    }
    // Measure current-time penumbrae before assigning samples. A shadow
    // changes radiance even on a receiver with constant depth and normal.
    if((p.size.z==1u || p.size.z==2u) && v.obj!=0xffffffffu && p.weights.x>=4.f){
        uint2 dim=uint2(p.weights.xy);
        int2 uv=min(int2((float2(xy)+.5f)*float2(dim)/float2(p.size.xy)),int2(dim)-1);
        float lo=INFINITY,hi=0.f;
        for(int k=0;k<5;k++){
            int2 d=k==0?int2(0):(k<3?int2(1,0):int2(0,1))*(k%2?1:-1);
            int2 pos=clamp(uv+d,int2(0),int2(dim)-1);
            float l=dot(float3(guide[uint(pos.y)*dim.x+uint(pos.x)]),float3(.25,.65,.1));
            lo=min(lo,l); hi=max(hi,l);
        }
        bool fineGuide=dim.x>=p.size.x/3u;
        bool caster=(flags[v.obj]&1u)!=0u;
        float threshold=fineGuide ? .085f : .58f;
        bool shadow=(hi-lo)>threshold*(lo+hi+.045f);
        v.normal.w=caster?1.h:(shadow?2.h:0.h);
        if(p.weights.z>0.f && !caster && !shadow) {
            // A moving reflection changes the illumination of a receiver
            // with constant geometry. Common guide samples suppress noise
            // in the difference. Tag it separately from true silhouettes.
            uint k=uint(uv.y)*dim.x+uint(uv.x);
            float3 light=guide[k],old=oldGuide[k];
            float3 delta=(light-old)/(light+old+.018f);
            float contrast=dot(delta,delta);
            // Grazing receivers can show a strong, fast-moving reflection
            // with no primary motion. Give them the curved-surface budget.
            float incidence=abs(dot(float3(v.normal.xyz),ray_for(p,xy)));
            bool grazing=incidence<.48f;
#if TEMPORAL_QUALITY
            if(contrast>0.135f && grazing)v.normal.w=5.h;
#else
            if(contrast>0.03f && grazing)v.normal.w=5.h;
#endif
            else if(contrast>0.0032f)v.normal.w=3.h;
            else if(incidence<.43f)v.normal.w=4.h;
        }
    }
    depth[xy.y*p.size.x+xy.x]=v;
}
inline float4 cubic(float t){
    float t2=t*t, t3=t2*t;
    return float4(-.5f*t+t2-.5f*t3,1.f-2.5f*t2+1.5f*t3,.5f*t+2.f*t2-1.5f*t3,-.5f*t2+.5f*t3);
}
inline uint index_clamped(int2 xy,uint2 size) {
    uint2 uv=uint2(clamp(xy,int2(0),int2(size)-1));
    return uv.y*size.x+uv.x;
}
// Stagger the horizontal position on bright fields. Both the anchor
// allocation and the later repair must pick exactly the same sensor site.
inline bool probe_site(uint2 xy, bool bright){
    const uint pitch=PROBE_PITCH;
    uint step=bright?2u:0u;
    return xy.y%pitch==pitch/2u && xy.x%pitch==(pitch/2u+step*(xy.y/pitch))%pitch;
}
// Keep adjacent surface sites together when appending to the four
// disjoint lists. Each active SIMD group reserves one span per tier.
// No lane reads a neighbour's inactive tier, including on partial tiles.
inline void append_site(device atomic_uint *count, device uint *indices,
                        uint pixels, uint idx, uint tier) {
    for (uint t = 0; t < 4; ++t) {
        uint emit = uint(t == tier);
        uint n = simd_sum(emit);
        uint offset = simd_prefix_exclusive_sum(emit);
        uint base = 0u;
        if (simd_is_first() && n) base = atomic_fetch_add_explicit(count + t, n, memory_order_relaxed);
        base = simd_broadcast_first(base);
        if (emit) indices[pixels * t + base + offset] = idx;
    }
}
// Give extra paths to coverage changes and curved surfaces. On a moving
// set every visible part of the moving object needs fresh illumination.
kernel void find_detail(constant Inputs &p [[buffer(0)]], device const Surface *depth [[buffer(1)]],
    device const uint *moving [[buffer(2)]],device atomic_uint *count [[buffer(3)]],
    device uint *indices [[buffer(4)]],device const Surface *previous [[buffer(5)]],
    device const packed_float3 *guide [[buffer(6)]],device const packed_float3 *prior [[buffer(7)]],
    device float4 *lastRefresh [[buffer(8)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint idx=xy.y*p.size.x+xy.x;
    Surface a=depth[idx];
    uint flags = a.obj==0xffffffffu ? 0 : moving[a.obj];
    bool focus=(flags&1u)!=0u;
    bool complex=false, boundary=false, stable=p.size.w!=0;
    int radius=p.size.z==3 ? 3 : (p.size.z>0 ? 1 : 2);
    for(int y=-radius;y<=radius;y++) for(int x=-radius;x<=radius;x++){
        Surface b=depth[index_clamped(int2(xy)+int2(x,y),p.size.xy)];
        float3 delta=float3(a.normal.xyz-b.normal.xyz);
        if(p.size.z>0) focus |= a.obj!=b.obj && b.obj!=0xffffffffu && (moving[b.obj]&1u)!=0;
        boundary |= a.obj!=b.obj;
#if TEMPORAL_QUALITY
        if(stable && p.weights.z>0.f){
            Surface old=previous[index_clamped(int2(xy)+int2(x,y),p.size.xy)];
            stable &= b.obj==old.obj && abs(old.z-b.z)<.0001f*b.z && dot(float3(b.normal.xyz),float3(old.normal.xyz))>.999f;
        }
#endif
        complex |= a.obj!=b.obj || dot(delta,delta)>.0005f || abs(a.z-b.z)>.012f*a.z;
    }
    // A newly revealed contour cannot wait for the next high-sample time.
    // Smooth, revealed planes have a fresh illumination guide every frame.
    bool reveal=p.size.w!=0 && previous[idx].obj!=a.obj;
    if(p.weights.z>0.f && p.size.z==1u) {
        // Each pixel can enter exactly one queue. A moving silhouette,
        // newly exposed detail and a detected planar shadow edge retain
        // the full current-time budget. A highlight on a static rail
        // can move independently of its primary.
        uint tier=0;
#if TEMPORAL_QUALITY
        // A stable primary can contain a fast secondary. Compare paired
        // guide cells with the same random dimensions. Dilate the response
        // before reuse so a moving reflection cannot slip between probes.
        uint2 dim=uint2(p.weights.xy);
        int2 uv=int2((float2(xy)+.5f)*float2(dim)/float2(p.size.xy));
        float3 light=guide[index_clamped(uv,dim)];
        if(!focus && stable && a.obj!=0xffffffffu) {
            float peak=0.f;
            float3 trend=0.f;
            for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
                uint k=index_clamped(uv+int2(x,y),dim);
                float3 g=guide[k],h=prior[k];
                float3 delta=(g-h)/(g+h+.04f);
                peak=max(peak,dot(delta,delta));
                trend+=delta/9.f;
            }
            // Pairwise agreement alone lets slow changes accumulate.
            // Measure displacement from the last traced estimate as well.
            float3 old=lastRefresh[idx].rgb;
            float3 drift=(light-old)/(light+old+.04f);
            // A coherent light change is stronger evidence than a lone
            // noisy probe. Relax the peak test on a continuous curved
            // surface or an unmarked plane. Preserve the drift limit on
            // planes where a weak reflection can move for many frames.
            float error=max(0.34f*peak,dot(trend,trend));
            bool reliable=error<0.000107f && dot(drift,drift)<0.00034f;
            if(complex && !boundary && a.normal.w!=2.h && error<0.0014f && dot(drift,drift)<0.00084f)
                reliable=true;
            if(!complex && a.normal.w==0.h && error<0.0004f && dot(drift,drift)<0.00027f)
                reliable=true;
            if(reliable){
                lastRefresh[idx].w=0.f;
                return;
            }
        }
        lastRefresh[idx]=float4(light,1.f);
#endif
        if(focus) {
            if(!complex)tier=1;
        } else if(complex) {
            if(!reveal && !(boundary && a.normal.w==2.h))tier=2;
        } else if(reveal && a.obj!=0xffffffffu && a.normal.w!=2.h){
            // The raw history has been reset. Seed the exposed receiver
            // with a fresh bundle even when its primary normal is flat.
            tier=2;
#if TEMPORAL_QUALITY
        } else if(a.normal.w==5.h) {
            tier=2;
        } else if(a.normal.w!=2.h && a.obj!=0xffffffffu) {
            // A flat, front-facing receiver can persist from the very first
            // observation. Seed that history at the interior budget. Later
            // updates use the lower flat rate unless visibility changes.
            float facing=abs(dot(float3(a.normal.xyz),ray_for(p,xy)));
            tier=(p.size.w==0 && facing>0.48f)?1u:3u;
#else
        } else if(a.normal.w==5.h) {
            tier=2;
        } else if(!reveal && a.normal.w==3.h) {
            tier=3;
#endif
        } else if(a.normal.w!=2.h) {
#if TEMPORAL_QUALITY
            // Misses have no surface history. Preserve the normal prefix
            // for the image if any pixel still requires it.
            atomic_store_explicit(count+4,1u,memory_order_relaxed);
#endif
            return;
        }
        append_site(count, indices, p.size.x * p.size.y, idx, tier);
        return;
    }
    if(p.size.z!=1 || reveal) focus|=complex;
    if(a.normal.w==2.h && (!complex || p.weights.x>=float(p.size.x/3u)))focus=true;
    // A bright planar receiver beside a bevel may have a much higher
    // indirect variance than its zero normal gradient suggests.
    if((flags&2u)!=0 && !focus) {
        for(int k=0;k<4;k++){
            int2 offset=(k<2?int2(1,0):int2(0,1))*(k%2?28:-28);
            Surface b=depth[index_clamped(int2(xy)+offset,p.size.xy)];
            focus |= a.obj!=b.obj && abs(b.z-a.z)>.018f*a.z;
        }
    }
    // Keep a matching prefix at the film-space sites used to estimate
    // changes on smooth receivers. Misses and black absorbers have only
    // the background prefix unless the footprint crosses a contour.
    uint tier=0u;
    if(p.size.z==0u && !complex && a.obj!=0xffffffffu && (flags&8u)==0u){
        bool bright=(flags&2u)!=0u;
        bool site=probe_site(xy,bright);
        tier=(focus || (bright && site)) ? 1u : (bright ? 2u : 3u);
    }else if(!focus){
        return;
    }
    append_site(count, indices, p.size.x * p.size.y, idx, tier);
}
// Windowed sinc for small repeating geometry. Do not clamp each tap to
// the four closest samples: that would remove subpixel maxima.
inline float3 lanczos3(float3 x){
    float3 v=M_PI_F*x;
    return select(3.f*sin(v)*sin(v/3.f)/max(v*v,1.e-10f),float3(1),abs(x)<1.e-5f);
}
inline float4 project_color(constant View &v, float3 world, uint2 size,
    device const packed_float3 *color,device const Surface *depth,bool fine){
    float3 d=world-v.eye.xyz;
    float z=dot(d,v.fwd.xyz);
    if(z<=1.e-6f) return 0.f;
    float2 uv=(.5f+.5f*float2(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)/z)*float2(size)-.5f;
    if(any(uv<-.5f)||any(uv>float2(size)-.5f))return 0.f;
    int2 xy=int2(floor(uv));
    float2 t=uv-float2(xy);
    if(fine){
        // Constant-radiance interiors do not require the 36-tap footprint.
        uint4 taps=uint4(index_clamped(xy,size),index_clamped(xy+int2(1,0),size),
            index_clamped(xy+int2(0,1),size),index_clamped(xy+1,size));
        float3 a=color[taps.x],b=color[taps.y],u=color[taps.z],v2=color[taps.w];
        float3 span=(max(max(a,b),max(u,v2))-min(min(a,b),min(u,v2)))/(a+.016f);
        if(dot(span,span)<.004f &&
           max(max(abs(depth[taps.x].z-z),abs(depth[taps.y].z-z)),
               max(abs(depth[taps.z].z-z),abs(depth[taps.w].z-z)))<.003f*z){
            float nearest=INFINITY;
            for(int j=-1;j<3;j++)for(int i=-1;i<3;i++)
                nearest=min(nearest,depth[index_clamped(xy+int2(i,j),size)].z);
            return float4(sqrt(max(0.f,mix(mix(a,b,t.x),mix(u,v2,t.x),t.y))),
                          1.f-smoothstep(.004f,.025f,(z-nearest)/z));
        }
        float3 ax=lanczos3(float3(2,1,0)+t.x),bx=lanczos3(float3(1,2,3)-t.x);
        float3 ay=lanczos3(float3(2,1,0)+t.y),by=lanczos3(float3(1,2,3)-t.y);
        float3 c=0.f,lo=INFINITY,hi=0.f;
        float nearest=INFINITY,delta=INFINITY;
        for(int y=0;y<6;y++){
            float3 row=0.f;
            for(int x=0;x<6;x++){
                uint j=index_clamped(xy+int2(x-2,y-2),size);
                float3 v=sqrt(max(0.f,float3(color[j])));
                row+=v*(x<3?ax[x]:bx[x-3]);
                if(x>0&&x<5&&y>0&&y<5){
                    nearest=min(nearest,depth[j].z);
                    delta=min(delta,abs(depth[j].z-z));
                    lo=min(lo,v);hi=max(hi,v);
                }
            }
            c+=row*(y<3?ay[y]:by[y-3]);
        }
        c/=dot(ax+bx,float3(1.f))*dot(ay+by,float3(1.f));
        return float4(clamp(c,lo,hi),1.f-smoothstep(.004f,.025f,max(delta,z-nearest)/z));
    }
    float4 wx=cubic(t.x),wy=cubic(t.y);
    float3 rgb=0.f,lo=INFINITY,hi=0.f;
    float mismatch=INFINITY, nearest=INFINITY;
    for (int y=0;y<4;y++){
        float3 row=0.f;
        for(int x=0;x<4;x++){
            uint j=index_clamped(xy+int2(x-1,y-1),size);
            nearest=min(nearest,depth[j].z);
            float3 c=sqrt(max(0.f,float3(color[j])));
            row+=c*wx[x];
            if(x>=1&&x<=2&&y>=1&&y<=2){
                lo=min(lo,c); hi=max(hi,c);
                mismatch=min(mismatch,abs(depth[j].z-z));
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
inline float2 screen(constant View &v,float3 q,uint2 size){
    float3 d=q-v.eye.xyz;
    float z=dot(d,v.fwd.xyz);
    if(z<=1.e-5f) return float2(-100);
    return (.5f+.5f*float2(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)/z)*float2(size)-.5f;
}

#if TEMPORAL_QUALITY
// The dilated foreground predicts coverage. Validate the visible hit
// separately with a round trip through the endpoint depth buffer.
inline float edge_match(constant View &v, constant Inputs &p, uint2 xy,
                        device const Surface *depth, device const Surface *source,
                        thread float2 &uv){
    uint2 size=p.size.xy;
    Surface home=depth[xy.y*size.x+xy.x];
    float3 world=p.camera.eye.xyz+home.z*ray_for(p,xy);
    uv=screen(v,world,size);
    if(any(uv<0.f) || any(uv>float2(size-1u)))return 0.f;
    float flow=distance(uv,float2(xy));
    if(flow>=1.65f)return 0.f;
    int2 src=int2(round(uv));
    Surface prev=source[index_clamped(src,size)];
    float z=dot(world-v.eye.xyz,v.fwd.xyz);
    float mismatch=abs(prev.z-z)/max(z,1.e-6f);
    if(home.obj!=prev.obj || mismatch>.004f)return 0.f;
    if(home.obj!=0xffffffffu && dot(float3(home.normal.xyz),float3(prev.normal.xyz))<.98f)return 0.f;
    float2 coord=(float2(src)+.5f)*2.f/float2(size)-1.f;
    float3 ray=v.fwd.xyz+v.right.xyz*(coord.x*v.right.w)-v.up.xyz*(coord.y*v.up.w);
    float2 back=screen(p.camera,v.eye.xyz+prev.z*ray,size);
    if(distance(back,float2(xy))>.5f)return 0.f;
    uint same=0;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        int2 dr=int2(i,j);
        Surface a=depth[index_clamped(int2(xy)+dr,size)];
        Surface b=source[index_clamped(src+dr,size)];
        same+=uint(a.obj==b.obj);
    }
    float strength=smoothstep(4.f,9.f,float(same))*(1.f-smoothstep(.001f,.004f,mismatch));
    return strength*(1.f-smoothstep(0.16f,1.65f,flow));
}
#endif
kernel void resolve_frame(constant Inputs &p [[buffer(0)]], device const Surface *depth [[buffer(1)]],
    device const packed_float3 *left [[buffer(2)]], device const packed_float3 *right [[buffer(3)]],
    device const Surface *ld [[buffer(4)]],device const Surface *rd [[buffer(5)]],
    device atomic_uint *count [[buffer(6)]],device packed_float3 *out [[buffer(7)]],
    device uint *indices [[buffer(8)]],
    device const packed_float3 *prior [[buffer(9)]], device const packed_float3 *later [[buffer(10)]],
    device const Surface *pd [[buffer(11)]],device const Surface *nd [[buffer(12)]],
    device float4 *forecast [[buffer(13)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 size=p.size.xy;
    uint idx=xy.y*size.x+xy.x;
    // Dilate foreground motion into the narrow reconstruction footprint.
    float z=depth[idx].z;
    bool edge=false;
    for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++) {
        float d=depth[index_clamped(int2(xy)+int2(x,y),size)].z;
        if(abs(x)<=1&&abs(y)<=1) edge |= abs(d-depth[idx].z)>.022f*depth[idx].z;
        z=min(z,d);
    }
    bool bright=depth[idx].normal.w<0.h;
    if(!edge && (p.weights.w>0.f || bright)) z=depth[idx].z;
    float3 world=p.camera.eye.xyz+z*ray_for(p,xy);
    float4 a=project_color(p.left,world,size,left,ld,true), b=project_color(p.right,world,size,right,rd,true);
    if(bright && !edge && min(a.w,b.w)<.90f) {
        // At a bright receiver a large conservative footprint can touch a
        // foreground silhouette in only one view. Re-trace that narrow edge.
        edge=length(a.rgb-b.rgb)>.08f;
    }
    float t=p.weights.x;
    float2 w=float2((1.f-t)*a.w,t*b.w);
    float3 c=(a.rgb*w.x+b.rgb*w.y)/max(1.e-6f,w.x+w.y);
    // Adjacent observations can straddle the peak of a softbox
    // reflection. Use both neighbouring slopes to trigger probes.
    float peak=0.f, bend=0.f;
    if (!edge && min(a.w,b.w)>.99f) {
        float3 d=b.rgb-a.rgb;
        float3 start=d,end=d;
        if (p.weights.y>0.f) {
            float4 v=project_color(p.before,world,size,prior,pd,p.weights.w>0.f);
            if(bright && v.w>.99f) peak=max(peak,length((v.rgb-a.rgb)/(v.rgb+a.rgb+.12f)));
            if (v.w>.99f) start=tangent(d,(a.rgb-v.rgb)*p.weights.y);
        }
        if (p.weights.z>0.f) {
            float4 v=project_color(p.after,world,size,later,nd,p.weights.w>0.f);
            if(bright && v.w>.99f) peak=max(peak,length((v.rgb-b.rgb)/(v.rgb+b.rgb+.12f)));
            if (v.w>.99f) end=tangent(d,(v.rgb-b.rgb)*p.weights.z);
        }
#if TEMPORAL_QUALITY
        float3 curve=abs(start-d)+abs(end-d);
        bend=length(curve/(a.rgb+b.rgb+.12f));
#endif
        c+=t*(1.f-t)*((1.f-t)*(start-d)-t*(end-d));
        // At low radiance contrast both visible samples carry independent
        // information on the same surface. Reduce the variance of the
        // nearest view. Keep the original timing of large lighting changes.
        float contrast=length(d/(a.rgb+b.rgb+.05f));
        float agreement=1.f-smoothstep(.065f,.20f,contrast);
        c+=(.5f-t)*(p.weights.w>0.f ? p.weights.w : 0.12f)*agreement*d;
    }
    // At an occlusion the two pixel filters integrate different visible
    // surfaces. Trace this pixel again at the requested camera time.
    out[idx]=c*c;
    bool rejected=edge || w.x+w.y<.01f;
    if(rejected && p.weights.w==0.f && (t<.09f || t>.91f)) {
        // Do not flicker between a converged endpoint and a fresh edge
        // on a nearly stationary camera. Compare the actual image displacement.
        float3 offset=world-(t<.5f?p.left.eye.xyz:p.right.eye.xyz);
        float3 check=t<.5f ? p.left.fwd.xyz:p.right.fwd.xyz;
        float proj=dot(offset,check);
        float3 vx=t<.5f?p.left.right.xyz:p.right.right.xyz;
        float3 vy=t<.5f?p.left.up.xyz:p.right.up.xyz;
        float2 dx=(.5f+.5f*float2(dot(offset,vx)/p.camera.right.w,-dot(offset,vy)/p.camera.up.w)/max(proj,.00001f))*float2(size)-.5f;
        float visibility=1.f;
#if TEMPORAL_QUALITY
        float2 surface;
        visibility=t<.5f?edge_match(p.left,p,xy,depth,ld,surface):edge_match(p.right,p,xy,depth,rd,surface);
        if(distance(dx,surface)>.14f)visibility=0.f;
#endif
        if(visibility>.95f && proj>0.f && distance(dx,float2(xy))<.24f && (t<.5f?a.w:b.w)>.92f) {
            c=t<.5f?a.rgb:b.rgb;
            out[idx]=c*c;
            forecast[idx]=float4(c,0.f);
            return;
        }
    }
    // A moving reflection can be wrong even when both depths agree. Probe
    // the residual on a coarse lattice, never mix it across object seams.
    float change=length((a.rgb-b.rgb)/(a.rgb+b.rgb+.12f));
    float gain=(rejected || p.weights.w>0 || min(a.w,b.w)<.97f) ? 0.f : smoothstep(.12f,.28f,change);
    if(bright && !rejected && p.weights.w==0.f && min(a.w,b.w)>.97f)
        gain=max(gain,smoothstep(0.085f,0.172125f,max(peak*0.54f,change*1.57f)));
    bool glint=gain>0.f && change>.46f && length(a.rgb-b.rgb)>.18f && depth[idx].z<1.e9f &&
        length(float3(depth[idx].normal.xyz-depth[index_clamped(int2(xy)+int2(1,1),size)].normal.xyz))>.035f;
    // A reflected emitter sweeps across a smooth lens independently of
    // its primary hit. The normal gradient can be almost zero here.
    bool mirror=gain>0.f && depth[idx].normal.w>0.h && change>.60f && length(a.rgb-b.rgb)>.20f;
    glint |= mirror;
#if TEMPORAL_QUALITY
    // Trace a curved shoulder throughout the transition, including
    // pixels below the mirror threshold on the flanks.
    if(bright && gain>.02f && !rejected && min(t,1.f-t)>.015f){
        Surface home=depth[idx];
        for(int k=0;k<4;k++){
            int2 step=k<2 ? int2(1,0) : int2(0,1);
            Surface q=depth[index_clamped(int2(xy)+step*(k%2?-1:1),size)];
            float3 n=float3(home.normal.xyz-q.normal.xyz);
            if(q.obj==home.obj && dot(n,n)>.00004f)glint=true;
        }
    }
#endif
    // The fourth component stores confidence or a negative marker.
    // A glint uses [-1,0), a mirror -1.25 and a disocclusion -2.
    // A current-time bevel sample is marked with -3.
    // Discard low-confidence probes, then test for wider bevels. A
    // specular lobe can extend beyond the disocclusion footprint.
    if(!glint && gain<(bright?0.055f:0.065f))gain=0.f;
    bool flank=false;
    if(p.weights.w==0.f && !rejected && !glint && !bright && depth[idx].z<1.e9f){
        Surface h=depth[idx];
        float slope=0;
        for(int k=0;k<4;k++){
            int2 dr=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
            Surface v=depth[index_clamped(int2(xy)+dr*5,size)];
            float3 dv=float3(depth[index_clamped(int2(xy)+dr,size)].normal.xyz-h.normal.xyz);
            slope=max(slope,dot(dv,dv));
            flank |= v.z>h.z*(1.f+0.024f) && v.obj!=h.obj;
        }
        flank &= (slope>0.0009f && change>0.018f) || change>0.06f;
    }
    float fade=smoothstep(.008f,0.093f,min(t,1.f-t));
    flank &= fade>0.f;
    if(p.weights.w==0.f){
        if(flank) forecast[idx]=float4(c,-3.f);
        else if(rejected) forecast[idx]=float4(z,0.f,0.f,-2.f);
        else forecast[idx]=float4(c,mirror?-1.25f:(glint?-gain:gain));
    }
#if TEMPORAL_QUALITY
    // Flat receivers near occluders can show large secondary changes in
    // a narrow penumbra without a change of material, depth or normal.
    if (bright && p.weights.w==0.f && !rejected && !flank && !glint && depth[idx].z<1.e9f) {
        Surface home=depth[idx];
        bool plane=true;
        for(int k=0;k<4;k++){
            int2 dir=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
            Surface q=depth[index_clamped(int2(xy)+dir,size)];
            float3 dn=float3(home.normal.xyz-q.normal.xyz);
            plane &= q.obj==home.obj && dot(dn,dn)<.00003f;
        }
        float amount=smoothstep(.0001f,.045f,min(t,1.f-t));
        // Estimate the interior interpolation error using the two one-sided
        // slopes, endpoint contrast and distance from a lighting observation.
        float risk=4.f*t*(1.f-t)*max(.55f*bend,max(change,.52f*peak));
        if(plane && amount>0.f && max(change,.52f*peak)>0.035f) {
            bool nearX=false,nearY=false;
            for(int k=0;k<4;k++){
                int2 dir=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
                Surface q=depth[index_clamped(int2(xy)+dir*82,size)];
                if(q.obj!=home.obj && q.z<home.z*0.998f) {
                    nearX |= k<2;
                    nearY |= k>=2;
                }
            }
            if(nearX || nearY || (gain>.42f && change>.11f)) {
                // On dim receivers, alternate sites only if the two
                // projections have comparable coverage and mild curvature.
                // Deep shadows and fast changes keep all their sites.
                float signal=dot(c,float3(.2126f,.7152f,.0722f));
                bool dim=signal<.56f;
                bool supported=!dim || (signal>.28f && bend<.27f && abs(a.w-b.w)<.001f);
                bool skip=supported && risk<.15f && ((xy.x+xy.y)&1u)!=0u;
                forecast[idx]=float4(c,(nearX?4.f:5.f)+(skip?2.f:0.f));
                if(skip)return;
                uint tier=(dim || risk>.065f)?3u:1u;
                append_site(count, indices, p.size.x * p.size.y, idx, tier);
                return;
            }
        }
    }
#endif
    bool probe=probe_site(xy,bright);
    if (rejected || glint || flank || (gain>0.f && probe)) {
        uint tier=flank?2u:((rejected||glint)?0u:1u);
#if TEMPORAL_QUALITY
        if(glint && bright && !rejected && !mirror && !flank)tier=3u;
#endif
        append_site(count, indices, p.size.x * p.size.y, idx, tier);
    }
}

inline float3 transform_point(device const float4 *rows,uint id,float3 q) {
    rows+=3*id;
    float4 v=float4(q,1);
    return float3(dot(rows[0],v),dot(rows[1],v),dot(rows[2],v));
}
inline float4 history(constant View &v, device const float4 *worlds, float3 q, uint id,
    device const Surface *surface, device const packed_float3 *image, uint2 size, float3 current, float3 centre) {
    float3 world=transform_point(worlds,id,q);
    float3 d=world-v.eye.xyz;
    float z=dot(d,v.fwd.xyz);
    if(z<=1.e-6f) return 0.f;
    float2 uv=(.5f+.5f*float2(dot(d,v.right.xyz)/v.right.w,-dot(d,v.up.xyz)/v.up.w)/z)*float2(size)-.5f;
    if(any(uv<-.5f)||any(uv>float2(size)-.5f))return 0.f;
    int2 xy=int2(floor(uv));
    float2 t=uv-float2(xy);
    float3 c=0.f; float w=0.f;
    for(int y=0;y<2;y++)for(int x=0;x<2;x++){
        uint j=index_clamped(xy+int2(x,y),size);
        if(surface[j].obj!=id || abs(surface[j].z-z)>.002f*z) continue;
        float a=(x?t.x:1.f-t.x)*(y?t.y:1.f-t.y);
        c+=a*float3(image[j]);w+=a;
    }
    if(w<.97f) return 0.f;
    c/=w;
    float3 delta=(c-current)/(c+current+.012f);
    // Translated objects can have a moving specular lobe even when the
    // surface itself reprojects perfectly.
    float displacement=distance(world,centre)/z;
    float a=exp2(-(24.f+800.f*smoothstep(.001f,.012f,displacement))*dot(delta,delta));
    return float4(c*a,a);
}
inline bool same_view(constant View &a,constant View &b) {
    return all(a.eye==b.eye)&&all(a.fwd==b.fwd)&&all(a.right==b.right)&&all(a.up==b.up);
}
inline float4 plane_light(float3 current, float3 prior, float distance) {
    float3 delta=(prior-current)/(prior+current+.009f);
    float w=exp2(-distance*125.f*dot(delta,delta));
    return w*float4(max(0.f,prior),1.f);
}
// Both inputs are high-sample contours. Compare them with one another.
// A single jittered primary is too noisy to validate subpixel coverage.
inline float4 add_contour(float4 nearer, float3 farther) {
    if(nearer.w==0.f) return float4(farther,1.f);
    float3 a=nearer.rgb/nearer.w;
    float3 diff=(a-farther)/(a+farther+.05f);
    return nearer+float4(farther,1.f)*(1.f-smoothstep(.04f,.25f,dot(diff,diff)));
}
kernel void motion_filter(constant Inputs &p [[buffer(0)]],
    device const Surface *depth [[buffer(1)]],device const packed_float3 *now [[buffer(2)]],
    device const Surface *ld [[buffer(3)]],device const packed_float3 *l [[buffer(4)]],
    device const Surface *rd [[buffer(5)]],device const packed_float3 *r [[buffer(6)]],
    device const Surface *pd [[buffer(7)]],device const packed_float3 *prior [[buffer(8)]],
    device const Surface *nd [[buffer(9)]],device const packed_float3 *next [[buffer(10)]],
    device const float4 *inv [[buffer(11)]], device const float4 *lw [[buffer(12)]],
    device const float4 *rw [[buffer(13)]], device const float4 *pw [[buffer(14)]],
    device const float4 *nw [[buffer(15)]], device packed_float3 *out [[buffer(16)]],
    device atomic_uint *count [[buffer(17)]],
    device const packed_float3 *guide [[buffer(18)]],
    device const packed_float3 *gl [[buffer(19)]],device const packed_float3 *gr [[buffer(20)]],
    device const packed_float3 *gp [[buffer(21)]],device const packed_float3 *gn [[buffer(22)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 size=p.size.xy;
    uint idx=xy.y*size.x+xy.x;
    Surface a=depth[idx];
    float3 c=now[idx];
    float4 sum=float4(c,1.f);
    if(a.obj!=0xffffffffu){
        float3 world=p.camera.eye.xyz+a.z*ray_for(p,xy);
        float3 q=transform_point(inv,a.obj,world);
        if(p.weights.x>=1) sum+=history(p.left,lw,q,a.obj,ld,l,size,c,world);
        if(p.weights.y>=1) sum+=history(p.right,rw,q,a.obj,rd,r,size,c,world);
        if(p.weights.x>=2) sum+=history(p.before,pw,q,a.obj,pd,prior,size,c,world);
        if(p.weights.y>=2) sum+=history(p.after,nw,q,a.obj,nd,next,size,c,world);
    }
    // At a stationary edge, use well sampled observations of that exact
    // surface. Test identity and coverage in the 3x3 footprint before reuse.
    bool fixed=same_view(p.camera,p.left)&&same_view(p.camera,p.right)
        && same_view(p.camera,p.before)&&same_view(p.camera,p.after);
    bool fineGuide=p.size.z>=p.size.x/3u;
    bool protected_pixel=fineGuide&&a.normal.w>=1.h;
    bool stationary=p.weights.z>0.f;
    if(!stationary && fixed && !protected_pixel && a.normal.w!=1.h && !fineGuide && a.obj!=0xffffffffu){
        bool feature=false;
        uint valid=31;
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
            uint j=index_clamped(int2(xy)+int2(x,y),size);
            Surface b=depth[j];
            float3 diff=float3(a.normal.xyz-b.normal.xyz);
            feature |= b.obj!=a.obj || dot(diff,diff)>.0005f || abs(a.z-b.z)>.012f*a.z;
            if(ld[j].obj!=b.obj || abs(ld[j].z-b.z)>.0001f*b.z) valid&=~1u;
            if(rd[j].obj!=b.obj || abs(rd[j].z-b.z)>.0001f*b.z) valid&=~2u;
            if(pd[j].obj!=b.obj || abs(pd[j].z-b.z)>.0001f*b.z) valid&=~4u;
            if(nd[j].obj!=b.obj || abs(nd[j].z-b.z)>.0001f*b.z) valid&=~8u;
        }
        if(feature) {
            uint k=uint(p.weights.x)%3;
            float4 v=0;
            if(k==0)v=float4(c,1);
            if(k==1){
                if((valid&1u)&&p.weights.x>=1)v+=float4(l[idx],1)*2.f;
                if((valid&8u)&&p.weights.y>=2)v=add_contour(v,next[idx]);
            }
            if(k==2){
                if((valid&2u)&&p.weights.y>=1)v+=float4(r[idx],1)*2.f;
                if((valid&4u)&&p.weights.x>=2)v=add_contour(v,prior[idx]);
            }
            if(v.w>0)sum=v;
        }
    }
    // Reprojected appearance can lag moving light even when the
    // motion vector is exact. Only mix close radiance estimates here.
#if TEMPORAL_QUALITY
    if(stationary && ((a.normal.w>=1.h && a.normal.w<=4.h) || a.normal.w==5.h)) {
#else
    if(stationary && ((a.normal.w>=1.h && a.normal.w<=3.h) || a.normal.w==5.h)) {
#endif
        float3 avg=sum.rgb/sum.w;
        float3 dev=(avg-c)/(avg+c+.012f);
#if TEMPORAL_QUALITY
        float trust=a.normal.w>=3.h?.015f:(a.normal.w==1.h?0.32f:.82f);
        sum=mix(float4(c,1.f),sum,1.f-smoothstep(.0003f*trust,.0036f*trust,dot(dev,dev)));
#else
        float trust=a.normal.w==5.h?.05f:(a.normal.w==1.h?0.95f:1.f);
        sum=mix(float4(c,1.f),sum,1.f-smoothstep(.00003f*trust,.002f*trust,dot(dev,dev)));
#endif
    }
    // Rough reflections can move in screen space while the primary
    // plane does not. Use a current-time estimate only on smooth patches.
    float blend=0.f;
    bool light_reuse=false;
    float3 smooth=0.f;
    if(p.size.z>0u && !protected_pixel && (a.normal.w==0.h || a.normal.w>=3.h) && !fineGuide && a.obj!=0xffffffffu){
        uint2 dim=p.size.zw;
        float2 uv=(float2(xy)+.5f)*float2(dim)/float2(size)-.5f;
        int2 origin=int2(floor(uv));
        float2 t=uv-float2(origin);
        float4 wx=cubic(t.x),wy=cubic(t.y);
        float nearest=1.e6f;
        float3 left=0.f,right=0.f,earlier=0.f,later=0.f;
        uint visible=fixed?15:0;
        for(int j=0;j<4;j++) for(int i=0;i<4;i++){
            int2 site=origin+int2(i-1,j-1);
            uint k=index_clamped(site,dim);
            float2 sample=(float2(site)+.5f)*float2(size)/float2(dim)-.5f;
            uint tile=index_clamped(int2(round(sample)),size);
            Surface b=depth[tile];
            float3 diff=float3(a.normal.xyz-b.normal.xyz);
            if(b.obj!=a.obj || dot(diff,diff)>.0001f || abs(a.z-b.z)>.032f*a.z)
                nearest=min(nearest,distance(float2(xy),sample));
            float w=wx[i]*wy[j];
            smooth+=w*float3(guide[k]);
            if(fixed) {
                if(ld[tile].obj!=a.obj || abs(ld[tile].z-b.z)>.0001f*b.z) visible&=~1u;
                if(rd[tile].obj!=a.obj || abs(rd[tile].z-b.z)>.0001f*b.z) visible&=~2u;
                if(pd[tile].obj!=a.obj || abs(pd[tile].z-b.z)>.0001f*b.z) visible&=~4u;
                if(nd[tile].obj!=a.obj || abs(nd[tile].z-b.z)>.0001f*b.z) visible&=~8u;
                left+=w*float3(gl[k]);
                right+=w*float3(gr[k]);
                earlier+=w*float3(gp[k]);
                later+=w*float3(gn[k]);
            }
        }
        float3 avg=sum.rgb/sum.w;
        smooth=max(0.f,smooth);
        // Require a stable surface under all sixteen taps. A secondary
        // reflection can still move independently of that surface.
        float4 light=float4(smooth,1.f);
        if((visible&1u)&&p.weights.x>=1)light+=plane_light(smooth,left,1.f);
        if((visible&2u)&&p.weights.y>=1)light+=plane_light(smooth,right,1.f);
        if((visible&4u)&&p.weights.x>=2)light+=plane_light(smooth,earlier,1.6f);
        if((visible&8u)&&p.weights.y>=2)light+=plane_light(smooth,later,1.6f);
        smooth=light.rgb/light.w;
        float3 change=(smooth-avg)/(smooth+avg+.016f);
        blend=.94f*smoothstep(2.f,8.f,nearest)*(1.f-smoothstep(.12f,.47f,length(change)));
        // The raw path history already contributes to the full-resolution
        // estimate. Limit the lower-resolution guide to broad reflections.
#if TEMPORAL_QUALITY
        if(stationary)blend*=.15f*(a.normal.w==5.h?0.02f:(a.normal.w==3.h?0.18f:(a.normal.w==4.h?.06f:.01f)));
#else
        if(stationary)blend*=(a.normal.w==5.h?0.04f:(a.normal.w==3.h?.17f:(a.normal.w==4.h?.10f:.01f)));
#endif
        sum.rgb=mix(sum.rgb,smooth*sum.w,blend);
        light_reuse=light.w>1.001f&&blend>.001f;
    }
    if(stationary && a.normal.w==1.h) {
        // A smooth moving surface can use its own current-time neighbours.
        // Reject the far side of an occlusion and preserve sharp highlights.
        float3 base=sqrt(max(0.f,sum.xyz/sum.w));
        float4 local=0;
        for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
            uint at=index_clamped(int2(xy)+int2(i,j),size);
            Surface d=depth[at];
            if(a.obj!=d.obj || abs(a.z-d.z)>.01f*a.z ||
               dot(float3(a.normal.xyz),float3(d.normal.xyz))<.998f)continue;
            float3 v=sqrt(max(0.f,float3(now[at])));
            float3 e=(v-base)/(v+base+.035f);
#if TEMPORAL_QUALITY
            float w=exp2(-275.f*dot(e,e)-.16f*float(i*i+j*j));
#else
            float w=exp2(-120.f*dot(e,e)-.16f*float(i*i+j*j));
#endif
            local+=w*float4(v,1.f);
        }
#if TEMPORAL_QUALITY
        float3 res=mix(base,local.xyz/max(local.w,.01f),0.49f*smoothstep(4.f,10.f,local.w));
#else
        float3 res=mix(base,local.xyz/max(local.w,.01f),.71f*smoothstep(4.f,10.f,local.w));
#endif
        sum.xyz=res*res*sum.w;
    }
    if(stationary && a.obj!=0xffffffffu) {
        // Stabilise the camera-space irradiance field, with the sampling
        // footprint flattened along the larger principal normal gradient.
        float3 n=float3(a.normal.xyz);
        float2 grad=0;
        for(int k=0;k<4;k++){
            Surface h=depth[index_clamped(int2(xy)+(k<2?int2(1,0):int2(0,1))*(k%2?-1:1),size)];
            float3 dn=float3(h.normal.xyz)-n;
            grad[k/2]=max(grad[k/2],h.obj!=a.obj?1.f:dot(dn,dn));
        }
        float3 center=sum.rgb/sum.w;
        bool moving=a.normal.w==1.h;
        bool linear=max(grad.x,grad.y)>.00013f;
        float4 neighborhood=0;
        float3 base=sqrt(max(0.f,c));
        for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
            int2 off;
            int w=j*5+i;
            if(linear)off=grad.x>grad.y?int2(0,w):int2(w,0);
            else off=int2(i,j)*(moving?1:4);
            uint at=index_clamped(int2(xy)+off,size);
            Surface b=depth[at];
            float3 dn=n-float3(b.normal.xyz);
            float dd=dot(dn,dn);
            if(a.obj!=b.obj || abs(a.z-b.z)>.04f*a.z || dd>.003f)continue;
            float3 v=sqrt(max(0.f,float3(now[at])));
            float3 diff=(v-base)/(v+base+.085f);
            float weight=exp2(-(linear?.023f*float(w*w):.19f*float(j*j+i*i))-36.0f*dot(diff,diff)-800.f*dd);
            neighborhood+=weight*float4(v,1.f);
        }
        float3 mean=neighborhood.rgb/max(1.f,neighborhood.w);
#if TEMPORAL_QUALITY
        float gain=moving?0.31f:(linear?.89f:(a.normal.w>=3.h?0.68f:.54f));
#else
        float gain=moving?0.51f:(linear?0.92f:0.91f);
#endif
        gain*=smoothstep(3.f,linear?7.f:13.f,neighborhood.w);
        float3 delta=mean*mean-c;
        float3 filtered=mix(max(0.f,center+delta),mean*mean,0.5f);
        sum.rgb=mix(center,filtered,gain)*sum.w;
    }
    if(protected_pixel){
        sum=float4(c,1.f);
        light_reuse=false;
    }else if(fineGuide){
        float3 drift=(sum.xyz/sum.w-c)/(c+.035f);
        float trust=1.f-smoothstep(.000002f,.000045f,dot(drift,drift));
        sum=mix(float4(c,1.f),sum,trust);
    }
    uint n=simd_sum((light_reuse||(sum.w>1.001f&&blend<.999f))?1u:0u);
    if(simd_is_first()&&n)atomic_fetch_add_explicit(count,n,memory_order_relaxed);
    out[idx]=sum.rgb/sum.w;
}

// A subpixel chrome highlight has high path variance at an occlusion.
// Search first along the local contour and then in both independent
// observations. Compare the surrounding footprint in log luminance; a
// single noisy centre is not sufficient to match two different edges.
inline float tone(float3 c) {
    return 28.f*log2(1.f+66.f*dot(c,float3(.25f,.65f,.1f)));
}
inline float4 estimate(device const packed_float3 *source, float2 centre,uint2 size,
                       thread float *patch,int radius,bool spatial) {
    float4 sum=0;
    if(any(centre< -6.f) || any(centre>float2(size)+6.f))return sum;
    for(int y=-radius;y<=radius;y++)for(int x=-radius;x<=radius;x++){
        if(spatial && x==0 && y==0)continue;
        int2 pt=int2(round(centre))+int2(x,y);
        if(any(pt<1)||any(pt>=int2(size)-1))continue;
        uint j=uint(pt.y)*size.x+uint(pt.x);
        float3 c=source[j];
        float dc=tone(c)-patch[4];
        float cost=.20f*dc*dc;
        if(cost>3800.f)continue;
        for(int i=0;i<9;i++)if(i!=4){
            float v=tone(source[uint(pt.y+i/3-1)*size.x+uint(pt.x+i%3-1)])-patch[i];
            cost+=v*v;
        }
        float weight=exp2(-cost*.00145f-float(x*x+y*y)*.044f);
        sum+=weight*float4(sqrt(max(c,0.f)),1.f);
    }
    return sum;
}
#if TEMPORAL_QUALITY
// Estimate the lower side of a diffuse penumbra from the same material.
// Ignore discontinuities and unsupported forecasts. A negative power
// mean limits isolated bright contributions. The second estimate uses
// local contrast and the darkest supported forecast. Constant fields
// are unchanged and the correction is limited to 4.4% in radiance.
inline float3 trim_penumbra(device const Surface *depth, device const float4 *forecast,
                            uint2 size, uint2 xy, float3 value) {
    uint idx=xy.y*size.x+xy.x;
    Surface home=depth[idx];
    if(home.normal.w>=0.h)return value;
    float3 rgb=forecast[idx].rgb;
    float l=dot(rgb,rgb)/3.f;
    if(l>=0.245f || l<.001f)return value;
    float total=0.f, spread=0.f, minimum=l, low=0.f;
    for(int k=0;k<8;k++){
        int2 offset=(k&2?int2(1,0):int2(0,1))*(k&1?1:-1)*(k<4?3:6);
        uint j=index_clamped(int2(xy)+offset,size);
        float4 f=forecast[j];
        if(depth[j].obj!=home.obj || f.w<-1.f || abs(home.z-depth[j].z)>.025f*home.z)continue;
        float3 dn=float3(home.normal.xyz-depth[j].normal.xyz);
        float b=dot(f.rgb,f.rgb)/3.f;
        float rel=(l-b)/(l+b+.006f);
        float w=exp2(-15.f*rel*rel-2.f*dot(dn,dn))*(b<l?1.f:.66f);
        if(w>.15f)minimum=min(minimum,b);
        total+=w;
        spread+=w*rel*rel;
        low+=w*powr((l+.006f)/(b+.006f),5.f);
    }
    float cell=(l+.006f)*powr((total+1.f)/(low+1.f),.2f)-.006f;
    float envelope=max(minimum/l,1.f-16.f*spread/max(total,4.f));
    float ratio=max(0.956f,mix(clamp(cell/l,0.956f,1.f),envelope,0.66f));
    float mask=saturate(2.f-2.f*sqrt(l/0.245f))*smoothstep(.5f,2.5f,total);
    return value*mix(1.f,ratio,mask);
}
#endif
// Read the raw radiance only at lattice sites. Write to a separate buffer
// so that no lane sees the correction applied by a neighbouring lane.
kernel void light_residual(constant Inputs &p [[buffer(0)]], device const Surface *depth [[buffer(1)]],
    device const float4 *forecast [[buffer(2)]],device const packed_float3 *values [[buffer(3)]],
    device packed_float3 *result [[buffer(4)]], device const packed_float3 *left [[buffer(5)]],
    device const packed_float3 *right [[buffer(6)]],
    device const packed_float3 *lraw [[buffer(7)]],device const packed_float3 *rraw [[buffer(8)]],
    device const Surface *ls [[buffer(9)]],device const Surface *rs [[buffer(10)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint2 size=p.size.xy;
    uint idx=xy.y*size.x+xy.x;
    float4 f=forecast[idx];
    if(f.w==0.f) {
#if TEMPORAL_QUALITY
        result[idx]=trim_penumbra(depth,forecast,size,xy,float3(values[idx]));
#else
        result[idx]=values[idx];
#endif
        return;
    }
#if TEMPORAL_QUALITY
    // Reconstruct the shoulder from current traced samples of its own
    // surface. A sparse target next to a densely sampled patch must not
    // extrapolate a distant probe across the boundary. An unsupported
    // sparse target retains the visibility-tested prediction.
    bool shoulder=f.w<0.f && f.w>=-1.f;
    bool sparse=f.w>0.f && f.w<=1.f;
    // The shadow fit suppresses outliers but can flatten a well-lit
    // specular edge. Fade into the contour and sparse-probe estimates
    // as the projected radiance rises.
    float shadow=(shoulder || sparse) && depth[idx].normal.w<0.h
        ? 1.f-smoothstep(0.200f,0.420f,dot(f.rgb,f.rgb)/3.f) : 0.f;
    float3 penumbra=0.f;
    if(shadow>0.f){
        Surface home=depth[idx];
        float2 slope=0.f;
        for(int k=0;k<4;k++){
            int2 direction=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
            Surface h=depth[index_clamped(int2(xy)+direction,size)];
            float3 n=float3(h.normal.xyz-home.normal.xyz);
            slope[k/2]=max(slope[k/2],home.obj!=h.obj?1.f:dot(n,n));
        }
        bool lateral=slope.x>=slope.y;
        float3 sum=0.f,dx=0.f,dy=0.f;
        float2 sr=0.f,square=0.f;
        float sxy=0.f,weights=0.f;
        for(int y=-14;y<=14;y++)for(int x=-4;x<=4;x++){
            int2 offset=lateral?int2(x,y):int2(y,x);
            int2 site=int2(xy)+offset;
            if(any(site<0)||any(site>=int2(size)))continue;
            uint k=uint(site.y)*size.x+uint(site.x);
            float4 h=forecast[k];
            if(!((h.w>=4.f && h.w<6.f)||(h.w>=-1.f && h.w<0.f)) || depth[k].obj!=home.obj)continue;
            float3 diff=(h.rgb-f.rgb)/(h.rgb+f.rgb+.06f);
            float3 dn=float3(depth[k].normal.xyz-home.normal.xyz);
            float r=.13f*float(x*x)+.006f*float(y*y)+10.f*dot(diff,diff)+16.f*dot(dn,dn);
            if(r>16.f)continue;
            float w=exp2(-r);
            float3 raw=clamp(float3(values[k]),0.f,h.rgb*h.rgb*9.f+.045f);
            float3 value=raw+.40f*(f.rgb*f.rgb-h.rgb*h.rgb);
            float2 v=float2(offset);
            sum+=w*value; dx+=w*v.x*value; dy+=w*v.y*value;
            sr+=w*v; square+=w*v*v; sxy+=w*v.x*v.y; weights+=w;
        }
        float2 diag=square+1.f;
        float2 tilt=(sr*diag.yx-sxy*sr.yx)/max(1.f,diag.x*diag.y-sxy*sxy);
        float coverage=max(0.f,weights-dot(sr,tilt));
        float3 fit=max(0.f,(sum-dx*tilt.x-dy*tilt.y)/max(.001f,coverage));
        float phase=smoothstep(0.f,.066f,min(p.weights.x,1.f-p.weights.x));
        float trust=smoothstep(sparse?.5f:.8f,3.f,coverage);
        float a=dot(fit,float3(1.f/3.f)),b=dot(f.rgb,f.rgb)/3.f;
        float delta=abs(a-b)/(a+b+.025f);
        float retain=.45f*(1.f-smoothstep(.015f,.11f,delta));
        float3 color=mix(f.rgb,sqrt(fit),phase*(sparse?trust:.82f+.18f*trust)*(1.f-retain));
        penumbra=trim_penumbra(depth,forecast,size,xy,color*color);
        if(shadow>=1.f){result[idx]=penumbra;return;}
    }
    if(f.w>=4.f){
        Surface home=depth[idx];
        bool lateral=f.w==4.f || f.w==6.f;
        // Fit a local plane in linear radiance, favouring the tangent
        // to the occluder. The wider support estimates residual curvature.
        float signal=dot(f.rgb,float3(.2126f,.7152f,.0722f));
        float smooth=smoothstep(.56f,.64f,signal)*(1.f-smoothstep(.64f,.78f,signal));
        float3 sum=0.f,broad=0.f,dx=0.f,dy=0.f;
        float2 sr=0.f,square=0.f;
        float sxy=0.f,weights=0.f,bw=0.f;
        int2 center=int2(xy);
        float dark=1.f-smoothstep(.05f,.25f,dot(f.rgb,f.rgb)/3.f);
        for(int y=-13;y<=13;y++)for(int x=-5;x<=5;x++){
            if(dark==0.f && (abs(y)>10 || abs(x)>4))continue;
            int2 pt=center+(lateral?int2(x,y):int2(y,x));
            if(any(pt<0)||any(pt>=int2(size)))continue;
            uint j=uint(pt.y)*size.x+uint(pt.x);
            if(forecast[j].w<4.f || forecast[j].w>=6.f || depth[j].obj!=home.obj)continue;
            float2 dr=float2(pt)-float2(xy);
            float2 dist=lateral?dr:dr.yx;
            float3 dn=float3(depth[j].normal.xyz-home.normal.xyz);
            float3 pred=forecast[j].rgb;
            float3 e=(pred-f.rgb)/(pred+f.rgb+.06f);
            float w=exp2(-mix(mix(.66f,.33f,smooth),.24f,dark)*dist.x*dist.x
                         -mix(mix(.012f,.006f,smooth),.008f,dark)*dist.y*dist.y
                         -mix(49.f,28.f,dark)*dot(e,e)-1000.f*dot(dn,dn));
            float3 raw=values[j];
            float3 est=clamp(raw,0.f,9.f*pred*pred+.045f)+mix(.06f,.61f,dark)*(f.rgb*f.rgb-pred*pred);
            sum+=w*est;
            broad+=sqrt(w)*est; bw+=sqrt(w);
            dx+=w*dr.x*est; dy+=w*dr.y*est;
            sr+=w*dr; square+=w*dr*dr; sxy+=w*dr.x*dr.y;
            weights+=w;
        }
        float2 diag=square+1.f;
        float determinant=max(1.f,diag.x*diag.y-sxy*sxy);
        float2 slope=(sr*diag.yx-sxy*sr.yx)/determinant;
        float cover=max(0.f,weights-dot(sr,slope));
        // Interleaved patches can end at a seam. Never interpret absent
        // neighbours as a black illumination measurement.
        if(f.w>=6.f && cover<.5f){
            result[idx]=trim_penumbra(depth,forecast,size,xy,f.rgb*f.rgb);
            return;
        }
        float3 fit=(sum-dx*slope.x-dy*slope.y)/max(.001f,cover);
        fit+=(fit-broad/max(.001f,bw))*mix(mix(.55f,.26f,smooth),.05f,dark)*smoothstep(3.f,11.f,cover);
        float amount=smoothstep(.0001f,.045f,min(p.weights.x,1.f-p.weights.x));
        // Prefer stable endpoint radiance when the local measurement
        // agrees within the noise of a dark, low-variance receiver.
        float a=dot(max(0.f,fit),float3(1.f/3.f)),b=dot(f.rgb,f.rgb)/3.f;
        float delta=abs(a-b)/(a+b+.025f);
        float update=1.f-dark*.93f*(1.f-smoothstep(.02f,.10f,delta));
        result[idx]=trim_penumbra(depth,forecast,size,xy,mix(f.rgb*f.rgb,max(0.f,fit),powr(amount,.75f)*smoothstep(.8f,5.f,cover)*update));
        return;
    }
#endif
    if(f.w< -2.5f){
        float3 pred=f.rgb;
        Surface a=depth[idx];
        float2 gr=0.f;
        for(int k=0;k<4;k++){
            int2 dr=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
            Surface b=depth[index_clamped(int2(xy)+dr,size)];
            float3 n=float3(a.normal.xyz-b.normal.xyz);
            gr[k/2]=max(gr[k/2],a.obj!=b.obj?1.f:dot(n,n));
        }
        int2 dir=gr.x>gr.y?int2(0,1):int2(1,0);
        float4 avg=0.f;
        for(int k=-6;k<=6;k++){
            uint j=index_clamped(int2(xy)+k*dir,size);
            float4 h=forecast[j];
            if(h.w!=-3.f || a.obj!=depth[j].obj)continue;
            float3 err=(h.rgb-pred)/(h.rgb+pred+.03f);
            float3 dn=float3(a.normal.xyz-depth[j].normal.xyz);
            float3 l=values[j];
            float wt=exp2(-.065f*float(k*k)-32.f*dot(err,err)-110.f*dot(dn,dn));
            float3 q=l*mix(float3(1.f),clamp((pred*pred+.005f)/(h.rgb*h.rgb+.005f),.45f,2.2f),0.45f);
            avg+=wt*float4(q,1.f);
        }
        float3 color=sqrt(max(0.f,avg.xyz/max(avg.w,1.f)));
        float support=smoothstep(.65f,4.f,avg.w);
        float fade=smoothstep(.008f,0.093f,min(p.weights.x,1.f-p.weights.x));
        float3 value=mix(pred,color,fade*0.92f*(.43f+.57f*support));
        result[idx]=value*value;
        return;
    }
    if(f.w< -1.5f){
        float3 c=values[idx];
        float taps[9];
        for(int i=0;i<9;i++)taps[i]=tone(values[index_clamped(int2(xy)+int2(i%3-1,i/3-1),size)]);
        float4 sum=float4(sqrt(max(c,0.f)),1.f)*.55f;
        float3 q=p.camera.eye.xyz+f.x*ray_for(p,xy);
        sum+=estimate(values,float2(xy),size,taps,3,true);
        sum+=(1.f-p.weights.x)*estimate(left,screen(p.left,q,size),size,taps,3,false);
        sum+=p.weights.x*estimate(right,screen(p.right,q,size),size,taps,3,false);
        c=sum.rgb/sum.w;
        if(depth[idx].normal.w<0.h) {
            // A narrow vertical reveal has little horizontal support. No colour
            // from the neighbouring silhouette enters a newly exposed edge.
            float4 patch=0;
            for(int y=-5;y<=5;y++){
                uint j=index_clamped(int2(xy)+int2(0,y),size);
                if(depth[j].obj!=depth[idx].obj||forecast[j].w!=-2.f)continue;
                float3 v=values[j];
                float3 d=(v-c*c)/(v+c*c+.05f);
                patch+=float4(v,1.f)*exp2(-.07f*float(y*y)-.7f*dot(d,d));
            }
            c=mix(c,sqrt(max(0.f,patch.xyz/max(.001f,patch.w))),.83f*smoothstep(1.f,4.f,patch.w));
        }
        result[idx]=c*c;
        return;
    }
    if(f.w< -1.f) {
        float3 point=p.camera.eye.xyz+depth[idx].z*ray_for(p,xy);
        float3 a=project_color(p.left,point,size,left,depth,false).rgb;
        float3 b=project_color(p.right,point,size,right,depth,false).rgb;
        float3 fresh=clamp(sqrt(max(0.f,float3(values[idx]))),min(a,b),max(a,b));
        float3 c=mix(f.rgb,fresh,.88f);
        result[idx]=c*c;
        return;
    }
    if(f.w<0.f && depth[idx].normal.w<0.h){
        // The highlight on a rounded corner can cross a whole normal
        // lobe between anchors. At the glint use current paths along
        // the local tangent, without averaging across the lobe.
        Surface a=depth[idx];
        float2 gradient=0.f;
        for(int k=0;k<4;k++){
            int2 dir=(k<2?int2(1,0):int2(0,1))*(k%2?-1:1);
            Surface b=depth[index_clamped(int2(xy)+dir,size)];
            float3 dn=float3(a.normal.xyz-b.normal.xyz);
            gradient[k/2]=max(gradient[k/2],a.obj==b.obj?dot(dn,dn):1.f);
        }
        float4 pool=0.f;
        for(int i=-10;i<=10;i++)for(int j=-1;j<=1;j++){
            int2 offset=gradient.x>gradient.y?int2(j,i):int2(i,j);
            uint k=index_clamped(int2(xy)+offset,size);
            float4 pred=forecast[k];
            if(pred.w>=0.f || pred.w< -1.f || depth[k].obj!=a.obj) continue;
            float3 delta=(pred.rgb-f.rgb)/(pred.rgb+f.rgb+.02f);
            float3 dn=float3(depth[k].normal.xyz-a.normal.xyz);
#if TEMPORAL_QUALITY
            float w=exp2(-0.021f*float(i*i)-0.75f*float(j*j)-7.f*dot(delta,delta)-78.f*dot(dn,dn));
#else
            float w=exp2(-0.021f*float(i*i)-0.75f*float(j*j)-64.f*dot(delta,delta)-245.f*dot(dn,dn));
#endif
#if TEMPORAL_QUALITY
            float3 fresh=min(float3(values[k]),(pred.rgb*3.2f+.15f)*(pred.rgb*3.2f+.15f));
#else
            float3 fresh=min(float3(values[k]),(pred.rgb*1.85f+.01f)*(pred.rgb*1.85f+.01f));
#endif
            pool+=w*float4(fresh,1.f);
        }
        float3 fresh=sqrt(max(0.f,pool.rgb/max(1.f,pool.w)));
#if TEMPORAL_QUALITY
        float confidence=mix(0.81f,1.f,smoothstep(.8f,3.f,pool.w));
        float strength=0.99f*smoothstep(0.f,0.066f,min(p.weights.x,1.f-p.weights.x));
#else
        float confidence=smoothstep(.8f,5.f,pool.w);
        float strength=0.95f*smoothstep(0.f,0.12f,min(p.weights.x,1.f-p.weights.x));
#endif
        float3 c=mix(f.rgb,fresh,strength*confidence);
#if TEMPORAL_QUALITY
        result[idx]=mix(c*c,penumbra,shadow);
#else
        result[idx]=c*c;
#endif
        return;
    }
    if(f.w<0.f){
        // A curved, glossy surface can contain a strip of high-variance
        // samples. Filter current radiance within an agreement region in
        // the already denoised prediction, without mixing primary IDs.
        float4 sum=0;
        for(int y=-3;y<=3;y++)for(int x=-3;x<=3;x++){
            uint k=index_clamped(int2(xy)+int2(x,y),size);
            float4 pred=forecast[k];
            if(pred.w>=0.f || pred.w< -1.f || depth[k].obj!=depth[idx].obj) continue;
            float3 delta=(pred.rgb-f.rgb)/(pred.rgb+f.rgb+.02f);
            float w=exp2(-.11f*float(x*x+y*y)-82.f*dot(delta,delta));
            float3 raw=clamp(float3(values[k]),0.f,(pred.rgb*1.85f+.01f)*(pred.rgb*1.85f+.01f));
            sum+=float4(raw,1)*w;
        }
        float3 fresh=sqrt(sum.xyz/max(sum.w,1.f));
        float strength=.60f*min(1.f,5.f*p.weights.x*(1.f-p.weights.x))*smoothstep(.8f,6.f,sum.w);
        float3 c=mix(f.rgb,fresh,strength);
        result[idx]=c*c;
        return;
    }
    Surface s=depth[idx];
    // Locally fit the current illumination as a plane through the traced
    // probes. An affine fit remains unbiased for a ramp even when some
    // neighbours were hidden. Keep the original gradient at high contrast.
    float3 sum=0.f, dx=0.f,dy=0.f;
    float2 sr=0.f, square=0.f;
    float xy_sum=0.f, weights=0.f;
    bool bright=s.normal.w<0.h;
    const int pitch=PROBE_PITCH;
    int step=bright?2:0;
    int width=bright?2:3;
    int height=bright?7:3;
    // Preserve a moving highlight using a narrow fit and a broader
    // estimate of the same probes to compensate for lost curvature.
    float3 broad=0;float bw=0;
    for(int y=-height;y<=height;y++)for(int x=-width;x<=width;x++) {
        int2 pt=(int2(xy)/pitch)*pitch+pitch/2+int2(x,y)*pitch;
        if(pt.y>=0)pt.x+=(pitch/2+step*(pt.y/pitch))%pitch-pitch/2;
        if(any(pt<0)||any(pt>=int2(size))) continue;
        uint j=uint(pt.y)*size.x+uint(pt.x);
        float4 g=forecast[j];
        if(g.w<=0.f || g.w>1.f || bright!=(depth[j].normal.w<0.h) || s.obj!=depth[j].obj || abs(s.z-depth[j].z)>.006f*s.z)continue;
        float3 dn=float3(s.normal.xyz-depth[j].normal.xyz);
        float3 df=(f.rgb-g.rgb)/(f.rgb+g.rgb+.1f);
        float2 r=float2(pt)-float2(xy);
        float w=exp2(-dot(r,r)*.014f-24.f*dot(df,df)-900.f*dot(dn,dn));
        if(bright)w=exp2(-r.x*r.x*0.053f-r.y*r.y*0.0008f-24.0f*dot(df,df)-900.f*dot(dn,dn));
        float3 value=max(0.f,float3(values[j]));
        // Subtract the correlated part of the integration noise, in
        // linear light. Paths share the film coordinate, not the projected
        // location. Reject unmatched surfaces and cap the correction near
        // occlusions. Resident-only denoisers supply no raw observation.
        if(bright && p.size.z!=0u){
            uint at=(uint(pt.y)/PROBE_PITCH)*size.x+uint(pt.x);
            float3 lhs=left[j],rhs=right[j];
            float3 errA=float3(lraw[at])-lhs,errB=float3(rraw[at])-rhs;
            float3 blend=g.rgb*g.rgb;
            float t=p.weights.x;
            float a=ls[j].obj==s.obj && abs(ls[j].z-s.z)<.13f*s.z ? 1.f-t:0.f;
            float b=rs[j].obj==s.obj && abs(rs[j].z-s.z)<.13f*s.z ? t:0.f;
            float3 mean=mix(lhs,rhs,t);
            float3 scale=clamp((blend+.015f)/(mean+.015f),.5f,1.5f);
            errA*=scale;
            errB*=scale;
            float3 residual=a*errA+b*errB;
            float3 limit=.44f*(blend+.012f);
            value=max(0.f,value-0.88f*clamp(residual,-limit,limit));
        }
        float3 v=sqrt(value);
        v=clamp(v,g.rgb*.5f-.015f,g.rgb*1.5f+.015f);
        if(bright){
            v+=(f.rgb-g.rgb)*0.85f;
            float w2=sqrt(w);
            broad+=w2*v;
            bw+=w2;
        }
        sum+=w*v;
        dx+=w*r.x*v;
        dy+=w*r.y*v;
        sr+=w*r;
        square+=w*r*r;
        xy_sum+=w*r.x*r.y;
        weights+=w;
    }
    float2 diag=square+1.f;
    float determinant=max(1.f,diag.x*diag.y-xy_sum*xy_sum);
    float2 slope=(sr*diag.yx-xy_sum*sr.yx)/determinant;
    float coverage=max(0.f,weights-dot(sr,slope));
    float3 estimate=(sum-dx*slope.x-dy*slope.y)/max(.001f,coverage);
    float strength=f.w*smoothstep(1.f,4.f,coverage);
    if(bright) {
        float3 detail=estimate-broad/max(.001f,bw);
        estimate+=clamp(detail,-.075f,.075f)*0.25f*smoothstep(3.f,9.f,coverage);
        strength=f.w*smoothstep(.33f,2.1f,coverage)*1.04f;
    }
    float3 c=max(0.f,mix(f.rgb,max(0.f,estimate),strength));
#if TEMPORAL_QUALITY
    result[idx]=mix(c*c,penumbra,shadow);
#else
    result[idx]=c*c;
#endif
}

// Only the unfiltered radiance, albedo and normal sums are retained.
// Check every primary in the local footprint before accepting history.
// Use the same weight for all channels and their effective path count.
kernel void gather_radiance(constant uint4 &dims [[buffer(0)]],constant uint2 &state [[buffer(1)]],
    device float4 *color [[buffer(2)]],device float4 *albedo [[buffer(3)]],device float4 *normal [[buffer(4)]],
    device float4 *hc [[buffer(5)]],device float4 *ha [[buffer(6)]],device float4 *hn [[buffer(7)]],
    device const Surface *depth [[buffer(8)]],device const Surface *prior [[buffer(9)]],
    device const uint *flags [[buffer(10)]],device const packed_float3 *gl [[buffer(11)]],
    device const packed_float3 *old [[buffer(12)]],device const float4 *refresh [[buffer(13)]],
    uint2 xy [[thread_position_in_grid]]) {
    uint idx=xy.y*dims.x+xy.x;
#if TEMPORAL_QUALITY
    // An accepted guide test already includes the whole 3x3 visibility
    // check. No path touched these accumulator lanes in a compact pass.
    if(state.y==0u && refresh[idx].w==0.f){
        color[idx]=hc[idx];albedo[idx]=ha[idx];normal[idx]=hn[idx];
        return;
    }
#endif
    uint id=depth[idx].obj;
    bool valid=state.x==0 && id!=0xffffffffu && (flags[id]&1u)==0;
    if(valid) {
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
            uint j=index_clamped(int2(xy)+int2(x,y),dims.xy);
            valid &= depth[j].obj==prior[j].obj && abs(depth[j].z-prior[j].z)<.0001f*depth[j].z;
        }
    }
    float4 c=color[idx],a=albedo[idx],n=normal[idx];
#if TEMPORAL_QUALITY
    // Matching prefixes are correlated. Replace the short check with
    // the last converged estimate, never add those paths a second time.
    if(valid && a.w==float(state.y) && ha[idx].w>a.w){
        c=hc[idx];a=ha[idx];n=hn[idx];
    }
#else
    if(valid) {
        uint2 uv=min(uint2((float2(xy)+.5f)*float2(dims.zw)/float2(dims.xy)),dims.zw-1u);
        uint k=uv.y*dims.z+uv.x;
        float3 l=gl[k],q=old[k];
        // Estimate the local lighting change from matched guide paths.
        // Suppress noisy single-cell ratios before testing the history.
        if(depth[idx].normal.w>=3.h){
            float4 variation=0;
            for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
                uint target=index_clamped(int2(uv)+int2(x,y),dims.zw);
                float3 cur=gl[target],prev=old[target];
                float3 diff=(l-cur)/(l+cur+.025f);
                float wt=exp2(-60.f*dot(diff,diff));
                variation+=wt*float4((cur-prev)/(prev+.015f),1.f);
            }
            l=max(0.f,mix(l,q+(q+.015f)*variation.xyz/max(1.f,variation.w),.86f));
        }
        float3 delta=(l-q)/(l+q+.012f);
        // Only compensate changes on smooth, sparsely sampled receivers.
        // Common guide paths cancel much of the Monte Carlo noise in this
        // ratio. Near black, stabilize the denominator and bound the gain.
        bool receiver=a.w<=21.f && depth[idx].normal.w!=2.h;
        float change=dot(delta,delta);
        float confidence=receiver ? 1.f-smoothstep(0.0012f,0.016f,change)
                                  : 1.f-smoothstep(.003f,.018f,change);
        // During slow, sustained lighting changes each individual step can
        // clear the disocclusion test while the accumulated estimate drifts.
        // Reduce the effective history length as the step grows.
        float active=smoothstep(.000012f,0.001f,change);
        float cap=receiver ? mix(64.f,12.0f,active) : 64.f;
        float factor=confidence*min(1.f,cap/max(1.f,ha[idx].w));
        // A specular image can change faster than its diffuse guide.
        // Reduce history further on the two reflective classes.
        if(receiver && (depth[idx].normal.w==3.h || depth[idx].normal.w==5.h)) {
            factor*=1.f-0.64f*smoothstep(.0005f,.005f,change);
        }
        float3 ratio=receiver ? 1.f+1.26f*clamp((l-q)/(q+.009f),-.5f,1.f) : float3(1.f);
        float lum=dot(ratio,float3(.2126f,.7152f,.0722f));
        c+=factor*hc[idx]*float4(ratio,lum*lum);
        a+=factor*ha[idx];
        n+=factor*hn[idx];
    }
#endif
    color[idx]=c;albedo[idx]=a;normal[idx]=n;
    hc[idx]=c;ha[idx]=a;hn[idx]=n;
}
