// Appended to metal_post.metal for shot exports only.
#include <metal_raytracing>
using namespace raytracing;

struct ShotParams {
    PostParams post;            // flags = atlas width, height, view count, solid background
    Camera anchors[16];
    float4 time;                // x = fractional anchor number, yzw = constant background
    uint4 regions[4];           // final-film x,y,width,height
    uint4 options;              // second AS, (4x visibility | wider pool), patch count, use guide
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
    return uchar4(uchar3(clamp(agx(lut, p.post, hdr) * 255.f + .5f, 0.f, 255.f)), 255);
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

// Only the optional current-view guide can override a prediction. Large
// disagreement across anchors, depth rejection and new highlights lower
// trust in the cache. Use bounded values for the decision but retain HDR.
inline float bounded_y(float3 c) {
    float y = max(0.f,dot(c,float3(.2126f,.7152f,.0722f)));
    return y/(.18f+y);
}

inline float3 reconstruct(constant ShotParams &p, device const packed_float3 *rgb,
                          device const float *depth, device atomic_uint *misses, float3 d, float t, thread float &risk) {
    uint2 a = p.post.flags.xy;
    Camera c = p.post.current;
    // A newly opened window can show a direction that no anchor saw.
    // Use known background radiance instead of reprojecting the occluder.
    if (t == 0.f && p.post.flags.w != 0u) {
        return p.time.yzw;
    }
    float3 pos = c.eye.xyz + d * t;
    float3 sum = 0.f, fallback = 0.f;
    float total = 0.f, best = INFINITY;
    float2 moments = 0.f;
    bool pool = (p.options.y & 2u) != 0u;
    float4 diffuse = 0.f;
    float2 spread = 0.f;
    for (uint j = 0; j < p.post.flags.z; ++j) {
        Camera q = p.anchors[j];
        float3 v = t == 0.f ? d : pos - q.eye.xyz;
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
            float cost = error + .006f * (dt + margin + 1.f - bilinear);
            float3 color = float3(rgb[i]);
            if (cost < best) { best = cost; fallback = color; }
            float visible = (1.f - smoothstep(.008f, .024f, error)) * saturate(1.f - margin);
            float w = weight * weight * bilinear * visible;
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
    return estimate;
}

kernel void surface_replay(constant ShotParams &p [[buffer(0)]],
                           device const packed_float3 *rgb [[buffer(1)]],
                           device const packed_float3 *lut [[buffer(2)]],
                           device uchar4 *dst [[buffer(3)]],
                           primitive_acceleration_structure as [[buffer(4)]],
                           device const float *depth [[buffer(5)]],
                           device atomic_uint *misses [[buffer(6)]],
                           primitive_acceleration_structure masks [[buffer(7)]],
                           device const packed_float3 *patch [[buffer(8)]], uint2 xy [[thread_position_in_grid]]) {
    uint2 film = p.post.size.xy;
    Camera c = p.post.current;
    uint count = (p.options.y & 1u) != 0u ? 4u : 1u;
    float3 hdr = 0.f;
    float risk = 0.f;
    const float2 offsets[4] = {float2(.375f,.125f),float2(.875f,.375f),
                               float2(.125f,.625f),float2(.625f,.875f)};
    for (uint i=0; i<count; ++i) {
        float2 f = float2(xy) + (count == 1u ? float2(.5f) : offsets[i]);
        float3 d = ray_dir(c,f.x,f.y,film.x,film.y);
        float t = closest(as,masks,p.options.x != 0,c.eye.xyz,d);
        hdr += reconstruct(p,rgb,depth,misses,d,t,risk);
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
