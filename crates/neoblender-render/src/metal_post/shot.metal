// Appended to metal_post.metal for shot exports only.
#include <metal_raytracing>
using namespace raytracing;

struct ShotParams {
    PostParams post;            // flags = atlas width, height, view count, solid background
    Camera anchors[16];
    float4 time;                // x = fractional anchor number, yzw = constant background
    uint4 regions[32];           // final-film x,y,width,height
    uint4 options;              // second AS, (4x visibility | wider pool), patch count, use guide
    uint4 survey;               // textured, dynamic, survey stride, use reflection checks
    float4 sweptLo, sweptHi;    // swept world bounds for moving objects
    float4 mirror;              // world z limits, |normal.z|, reflection strength
    uint4 tune;                 // number of opaque triangles, edge correction, film filter, compressed interpolation
};

inline float2 film_project(Camera c, float3 v, float2 extent) {
    float z = dot(c.fwd.xyz, v);
    if (z <= 0.f) return -10.f;
    float2 q = float2(dot(c.right.xyz, v) / c.right.w, -dot(c.up.xyz, v) / c.up.w);
    return (.5f + .5f * q / z) * extent - .5f;
}

inline uchar4 shot_display(constant ShotParams &p, device const packed_float3 *lut,
                           float3 hdr, uint2 xy, device const packed_float3 *patch) {
    // Blend in radiance space, keeping the denoiser's crop boundary outside
    // the useful interior. A true film edge needs no feather.
    uint offset = p.options.w*p.post.size.x*p.post.size.y;
    for (uint j=p.options.w; j<p.options.z; ++j) {
        uint4 r = p.regions[j];
        uint2 pos = xy-r.xy;
        if (all(pos < r.zw)) {
            uint2 lo = select(pos, uint2(16), r.xy == uint2(0));
            uint2 hi = select(r.zw-1u-pos, uint2(16), r.xy+r.zw == p.post.size.xy);
            uint2 edge = min(lo,hi);
            float f = smoothstep(0.f,16.f,float(min(edge.x,edge.y)));
            hdr = mix(hdr,float3(patch[offset + pos.y*r.z + pos.x]),f);
        }
        offset += r.z*r.w;
    }
    return uchar4(uchar3(clamp(display_rgb(lut, p.post, hdr) * 255.f + .5f, 0.f, 255.f)), 255);
}

// Identical eye: L(eye, direction) includes every bounce, even through
// curved glass. No optical flow, no depths, no dependency on frame i-1.
kernel void angular_replay(constant ShotParams &p [[buffer(0)]],
                           device const packed_float3 *rgb [[buffer(1)]],
                           device const packed_float3 *lut [[buffer(2)]],
                           device uchar4 *dst [[buffer(3)]],
                           device const packed_float3 *patch [[buffer(8)]], uint2 xy [[thread_position_in_grid]]) {
    uint2 film = p.post.size.xy, a = p.post.flags.xy;
    float3 d = ray_dir(p.post.current, xy.x + .5f, xy.y + .5f, film.x, film.y);
    float2 uv = film_project(p.anchors[0], d, float2(a));
    float3 hdr = history_cr(rgb, a.x, a.y, uv.x, uv.y);
    dst[xy.y * film.x + xy.x] = shot_display(p, lut, hdr, xy, patch);
}

inline float primary(primitive_acceleration_structure as, float3 eye, float3 d) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    auto hit = it.intersect(ray(eye, d, 0.f, INFINITY), as);
    return hit.type == intersection_type::triangle ? hit.distance : 0.f;
}

// Alpha textures use their carrier triangles for parallax, not for
// shading. Clear holes and refraction can need explicit repair windows.
inline float closest(primitive_acceleration_structure as, primitive_acceleration_structure masks,
                     bool layered, float3 eye, float3 d) {
    float a = primary(as,eye,d);
    if (!layered) return a;
    float b = primary(masks,eye,d);
    return a==0.f || (b>0.f && b<a) ? b : a;
}

// Store the center-ray distance. The path tracer's average depth would
// produce a fictitious layer between the wall and the edge of a chair.
kernel void shot_depth(constant ShotParams &p [[buffer(0)]],
                       primitive_acceleration_structure as [[buffer(1)]],
                       device float *depth [[buffer(2)]],
                       primitive_acceleration_structure masks [[buffer(7)]], uint3 xyz [[thread_position_in_grid]]) {
    Camera c = p.anchors[xyz.z];
    uint2 a = p.post.flags.xy;
    float3 d = ray_dir(c, xyz.x + .5f, xyz.y + .5f, a.x, a.y);
    depth[(xyz.z * a.y + xyz.y) * a.x + xyz.x] = closest(as, masks, p.options.x != 0, c.eye.xyz, d);
}

// An AA/denoised anchor is a pixel integral, but shot_depth only represents
// its centre. In particular the far side of a silhouette contains a copy of
// the foreground. Replace that copy with the interior of the same layer
// BEFORE warping. The output camera integrates its own coverage exactly once.
kernel void unmix_edges(constant ShotParams &p [[buffer(0)]],
                        device const packed_float3 *source [[buffer(1)]],
                        device const float *z [[buffer(2)]],
                        device packed_float3 *dst [[buffer(3)]],
                        uint3 q [[thread_position_in_grid]]) {
    uint2 a=p.post.flags.xy;
    uint id=(q.z*a.y+q.y)*a.x+q.x;
    float3 orig=float3(source[id]);
    if(q.x<3u||q.y<3u||q.x+3u>=a.x||q.y+3u>=a.y) {dst[id]=orig;return;}
    float d=z[id];
    float tol=.019f*max(1.e-4f,d);
    int w=int(a.x);
    float2 away=0.f;
    float farSide=0.f;
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        float b=z[int(id)+y*w+x];
        if(abs(b-d)>tol) {
            away-=float2(float(x),float(y));
            if(b>0.f && (b<d || d==0.f)) farSide=1.f;
        }
    }
    float3 color=orig;
    if(dot(away,away)>0.f) {
        float2 unit=normalize(away);
        float3 sum=0.f;float mass=0.f;
        for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++){
            float2 v=float2(float(x),float(y));
            float angle=dot(v,unit);
            if(angle<.55f) continue;
            int k=int(id)+y*w+x;
            if(abs(z[k]-d)>tol) continue;
            float weight=angle/(dot(v,v)+.1f);
            sum+=weight*float3(source[k]);
            mass+=weight;
        }
        if(mass>0.f) color=mix(orig,sum/mass,mix(.72f,1.f,farSide));
    }
    dst[id]=color;
}

struct ShotTri {float4 gn; half4 n0,n1,n2; uint mat,obj;};

// For a planar mirror at P with unit normal N, the reflected hit R becomes
// R'=R-2N dot(R-P,N). R' is on the continuation of the camera ray. For each
// other eye, test visibility at its own intersection with the mirror plane,
// never against the depth of the virtual object behind the reflector.
inline float4 mirror_hit(primitive_acceleration_structure accel, primitive_acceleration_structure masks,
                         constant ShotParams &p, device const ShotTri* tris, device const uint *indices,
                         float3 d, thread float &t) {
    float3 eye=p.post.current.eye.xyz;
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    auto h=it.intersect(ray(eye,d,0.f,INFINITY),accel);
    t=h.type==intersection_type::triangle ? h.distance:0.f;
    if(p.options.x){
        float m=primary(masks,eye,d);
        if(m>0.f && (t==0.f||m<t)) {t=m;return 0.f;}
    }
    float3 pt=eye+d*t;
    if(t==0.f || pt.z<p.mirror.x || pt.z>p.mirror.y || h.primitive_id>=p.tune.x) return 0.f;
    ShotTri tri=tris[indices[h.primitive_id]];
    float3 n=tri.gn.xyz;
    if(abs(n.z)<p.mirror.z) return 0.f;
    if(dot(d,n)>0.f)n=-n;
    float3 r=reflect(d,n);
    float reach=closest(accel,masks,p.options.x!=0u,pt+n*.0003f,r);
    if(reach<=.001f) return 0.f;
    return float4(n,reach);
}

// Only the optional current-view guide can override a prediction. Large
// disagreement across anchors, depth rejection and new highlights lower
// trust in the cache. Use bounded values for the decision but retain HDR.
inline float bounded_y(float3 c) {
    float y = max(0.f,dot(c,float3(.2126f,.7152f,.0722f)));
    return y/(.18f+y);
}

inline float3 reconstruct(constant ShotParams &p, device const packed_float3 *rgb,
                          device const float *depth, device atomic_uint *misses, float3 d, float t, float4 plane, thread float &risk, float2 agreement, device const float4 *layers) {
    uint2 a = p.post.flags.xy;
    Camera c = p.post.current;
    // A newly opened window can show a direction that no anchor saw.
    // Use known background radiance instead of reprojecting the occluder.
    if (t == 0.f && p.post.flags.w != 0u) {
        return p.time.yzw;
    }
    float3 pos = c.eye.xyz + d * t;
    bool reflected = plane.w>0.f;
    float3 virtualPoint=pos+d*plane.w;
    float3 sum = 0.f, fallback = 0.f;
    float total = 0.f, best = INFINITY;
    float2 moments = 0.f;
    bool pool = (p.options.y & 2u) != 0u;
    float4 diffuse = 0.f;
    float2 spread = 0.f;
    for (uint j = 0; j < p.post.flags.z; ++j) {
        Camera q = p.anchors[j];
        float trust=1.f;
        if (reflected && p.survey.w) {
            uint left=min(uint(p.time.x),p.post.flags.z-2u);
            if (j!=left && j!=left+1u) continue;
            trust=agreement[j-left];
            if(trust<=.001f) continue;
        }
        float3 v = t == 0.f ? d : pos - q.eye.xyz;
        if(reflected){
            float3 path=virtualPoint-q.eye.xyz;
            float denom=dot(plane.xyz,path);
            if(denom>=-1.e-6f)continue;
            float f=dot(plane.xyz,v)/denom;
            if(f<=0.f||f>=1.f)continue;
            v=path*f;
        }
        float z = t == 0.f ? 0.f : length(v);
        float2 uv = film_project(q, v, float2(a));
        float2 clamped = clamp(uv, 0.f, float2(a) - 1.001f);
        uint2 ij = uint2(floor(clamped));
        float2 f = clamped - float2(ij);
        uint offset = (j * a.y + ij.y) * a.x + ij.x;
        float dt = abs(p.time.x - float(j));
        float weight = 1.f / (1.f + 3.f * dt * dt);
        float wide = 1.f / (1.f + .38f * dt * dt);
        float margin = length(clamped - uv);
        for (uint k = 0; k < 4; ++k) {
            uint u = k & 1u, b = k >> 1u;
            uint i = offset + b * a.x + u;
            float bilinear = (u ? f.x : 1.f-f.x) * (b ? f.y : 1.f-f.y);
            float error = abs(depth[i]-z) / max(z, 1.e-6f);
            float coverage=1.f;
            uint tap=i;
            if (p.survey.w) {
                // The original source colour is assigned to its centre
                // layer. Only promote the other layer when its independent
                // depths agree and a matching interior tap exists.
                float4 sides=layers[i];
                if(sides.z>0.f) {
                    float alt=abs(sides.y-z)/max(z,1.e-6f);
                    if(alt<error && sides.w!=0.f) {
                        error=alt;coverage=sides.z;
                        tap=uint(int(i)+int(sides.w));
                    } else coverage=1.f-sides.z;
                }
            }
            float cost = error + .006f * (dt + margin + 1.f - bilinear);
            float3 color = float3(rgb[tap]);
            if (cost < best) { best = cost; fallback = color; }
            float visible = (1.f - smoothstep(.008f, .024f, error)) * saturate(1.f - margin) * trust * coverage;
            float w = weight * weight * bilinear * visible;
            // Optional robust interpolation for the high contrast edge
            // between an emissive highlight and a dark diffuse material.
            if(p.tune.w) color=sqrt(max(color,0.f));
            sum += w * color;
            total += w;
            if (pool) {
                float w2 = wide * wide * bilinear * visible;
                float y = bounded_y(color);
                diffuse += w2 * float4(color,1.f);
                spread += w2 * float2(y,y*y);
            }
            if (p.options.w != 0u) {
                float y=bounded_y(color);
                moments += w*float2(y,y*y);
            }
        }
    }
    if (total < 1.e-5f) {
        if(reflected) return float3(-1.f);
        // No valid view. Count these pixels; do not propagate them as history.
        atomic_fetch_add_explicit(misses, 1u, memory_order_relaxed);
        risk += 1.f;
        return fallback;
    }
    if (p.options.w != 0u) {
        moments /= total;
        float variance=max(0.f,moments.y-moments.x*moments.x);
        risk += max(1.f-smoothstep(.02f,.22f,total),smoothstep(.0025f,.04f,variance));
    }
    float3 estimate = sum/total;
    // Approximate a diffuse surface only if the *wider* set of visible
    // observations agrees. Keep narrow angular support for glints/edges.
    if (pool && diffuse.w > 1.e-5f) {
        spread /= diffuse.w;
        float var = max(0.f,spread.y-spread.x*spread.x);
        float stable = 1.f-smoothstep(.0004f,.005f,var);
        estimate = mix(estimate, diffuse.xyz/diffuse.w, stable);
    }
    return p.tune.w ? estimate*estimate : estimate;
}

kernel void surface_replay(constant ShotParams &p [[buffer(0)]],
                           device const packed_float3 *rgb [[buffer(1)]],
                           device const packed_float3 *lut [[buffer(2)]],
                           device uchar4 *dst [[buffer(3)]],
                           primitive_acceleration_structure as [[buffer(4)]],
                           device const float *depth [[buffer(5)]],
                           device atomic_uint *misses [[buffer(6)]],
                           primitive_acceleration_structure masks [[buffer(7)]],
                           device const packed_float3 *patch [[buffer(8)]],
                           device const ShotTri *tris [[buffer(9)]],
                           device const uint *indices [[buffer(10)]],
                           uint2 xy [[thread_position_in_grid]]) {
    uint2 film = p.post.size.xy;
    // No prediction is needed when at least one patch is fully opaque.
    // shot_display still composites all overlaps in the original order.
    for(uint j=p.options.w; j<p.options.z; ++j) {
        uint4 r=p.regions[j];
        uint2 pos=xy-r.xy;
        if(all(pos<r.zw) && all((pos>=16u)|(r.xy==uint2(0))) &&
           all((r.zw-1u-pos>=16u)|(r.xy+r.zw==film))) {
            dst[xy.y*film.x+xy.x]=shot_display(p,lut,0.f,xy,patch);
            return;
        }
    }
    Camera c = p.post.current;
    uint count = (p.options.y & 1u) != 0u ? 4u : 1u;
    float3 hdr = 0.f;
    float risk = 0.f;
    const float2 offsets[4] = {float2(.375f,.125f),float2(.875f,.375f),
                               float2(.125f,.625f),float2(.625f,.875f)};
    // Four equal-probability rings of a Gaussian approximation to the
    // camera filter. Rotate each quartet so thin silhouettes do not all
    // snap to the same subpixel grid. Coverage is integrated in HDR.
    const float2 rings[4]={float2(.192f,.092f),float2(-.031f,.395f),
                           float2(.426f,.387f),float2(.795f,-.265f)};
    if (p.tune.z != 0u) count=16u;
    for (uint i=0; i<count; ++i) {
        float2 f = float2(xy)+.5f;
        if(count==16u) {
            float2 q=rings[i>>2u];
            if(i&1u) q=float2(-q.y,q.x);
            f+=(i&2u)?-q:q;
        } else if(count==4u) f+=offsets[i]-.5f;
        float3 d = ray_dir(c,f.x,f.y,film.x,film.y);
        float t;
        float4 plane=0.f;
        if(p.mirror.w>0.f)plane=mirror_hit(as,masks,p,tris,indices,d,t);
        else t=closest(as,masks,p.options.x!=0,c.eye.xyz,d);
        float3 estimate=reconstruct(p,rgb,depth,misses,d,t,0.f,risk,float2(1),nullptr);
        if(plane.w>0.f) {
            float dummy=0.f;
            float3 alt=reconstruct(p,rgb,depth,misses,d,t,plane,dummy,float2(1),nullptr);
            if(alt.x>=0.f) estimate=mix(estimate,alt,p.mirror.w);
        }
        hdr+=estimate;
    }
    hdr /= float(count);
    if (p.options.w != 0u) {
        float3 guide = float3(patch[xy.y*film.x+xy.x]);
        float delta = abs(bounded_y(hdr)-bounded_y(guide));
        float weight = max(smoothstep(.23f,.55f,delta), (risk/float(count))*smoothstep(.025f,.17f,delta));
        hdr = mix(hdr,guide,weight);
    }
    dst[xy.y*film.x+xy.x] = shot_display(p,lut,hdr,xy,patch);
}
