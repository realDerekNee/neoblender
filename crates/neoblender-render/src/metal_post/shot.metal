// Appended to metal_post.metal for shot exports only.
#include <metal_raytracing>
using namespace raytracing;

struct ShotParams {
    PostParams post;            // flags = atlas width, height, view count, solid background
    Camera anchors[8];
    float4 time;                // x = fractional anchor number, yzw = constant background
};

inline float2 film_project(Camera c, float3 v, float2 extent) {
    float z = dot(c.fwd.xyz, v);
    if (z <= 0.f) return -10.f;
    float2 q = float2(dot(c.right.xyz, v) / c.right.w, -dot(c.up.xyz, v) / c.up.w);
    return (.5f + .5f * q / z) * extent - .5f;
}

inline uchar4 shot_display(constant ShotParams &p, device const packed_float3 *lut, float3 hdr) {
    return uchar4(uchar3(clamp(agx(lut, p.post, hdr) * 255.f + .5f, 0.f, 255.f)), 255);
}

// Identical eye: L(eye, direction) includes every bounce, even through
// curved glass. No optical flow, no depths, no dependency on frame i-1.
kernel void angular_replay(constant ShotParams &p [[buffer(0)]],
                           device const packed_float3 *rgb [[buffer(1)]],
                           device const packed_float3 *lut [[buffer(2)]],
                           device uchar4 *dst [[buffer(3)]], uint2 xy [[thread_position_in_grid]]) {
    uint2 film = p.post.size.xy, a = p.post.flags.xy;
    float3 d = ray_dir(p.post.current, xy.x + .5f, xy.y + .5f, film.x, film.y);
    float2 uv = film_project(p.anchors[0], d, float2(a));
    float3 hdr = history_cr(rgb, a.x, a.y, uv.x, uv.y);
    dst[xy.y * film.x + xy.x] = shot_display(p, lut, hdr);
}

inline float primary(primitive_acceleration_structure as, float3 eye, float3 d) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    auto hit = it.intersect(ray(eye, d, 0.f, INFINITY), as);
    return hit.type == intersection_type::triangle ? hit.distance : 0.f;
}

// Store the center-ray distance. The path tracer's average depth would
// produce a fictitious layer between the wall and the edge of a chair.
kernel void shot_depth(constant ShotParams &p [[buffer(0)]],
                       primitive_acceleration_structure as [[buffer(1)]],
                       device float *depth [[buffer(2)]], uint3 xyz [[thread_position_in_grid]]) {
    Camera c = p.anchors[xyz.z];
    uint2 a = p.post.flags.xy;
    float3 d = ray_dir(c, xyz.x + .5f, xyz.y + .5f, a.x, a.y);
    depth[(xyz.z * a.y + xyz.y) * a.x + xyz.x] = primary(as, c.eye.xyz, d);
}

kernel void surface_replay(constant ShotParams &p [[buffer(0)]],
                           device const packed_float3 *rgb [[buffer(1)]],
                           device const packed_float3 *lut [[buffer(2)]],
                           device uchar4 *dst [[buffer(3)]],
                           primitive_acceleration_structure as [[buffer(4)]],
                           device const float *depth [[buffer(5)]],
                           device atomic_uint *misses [[buffer(6)]], uint2 xy [[thread_position_in_grid]]) {
    uint2 film = p.post.size.xy, a = p.post.flags.xy;
    Camera c = p.post.current;
    float3 d = ray_dir(c, xy.x + .5f, xy.y + .5f, film.x, film.y);
    float t = primary(as, c.eye.xyz, d);
    // A newly opened window can show a direction that no anchor saw.
    // Use known background radiance instead of reprojecting the occluder.
    if (t == 0.f && p.post.flags.w != 0u) {
        dst[xy.y * film.x + xy.x] = shot_display(p, lut, p.time.yzw);
        return;
    }
    float3 pos = c.eye.xyz + d * t;
    float3 sum = 0.f, fallback = 0.f;
    float total = 0.f, best = INFINITY;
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
        }
    }
    if (total < 1.e-5f) {
        // No valid view. Count these pixels; do not propagate them as history.
        atomic_fetch_add_explicit(misses, 1u, memory_order_relaxed);
        sum = fallback;
        total = 1.f;
    }
    dst[xy.y * film.x + xy.x] = shot_display(p, lut, sum / total);
}
