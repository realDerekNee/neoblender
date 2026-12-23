// Indexed two-level Metal RT. No scene tags, baked visibility or screen caches.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Params {
    float4 eye, forward, right, up, sun, sky;
    uint4 frame;  // width, height, seed, total samples
    uint4 batch;  // first sample, sample count
    uint4 limits; // total, diffuse, lamp count, reserved
    float4 lo, hi, stage;
};
struct Geometry {
    float4 color;
    uint vertexStart, index, uv, textureStart, size;
    uint affine, radii, material;
};
struct Instance {
    packed_float3 axes[3];
    packed_float3 offset;
    uint flags, mask, functionOffset, mesh;
};
struct Surface {
    float3 albedo, normal, origin, point;
    bool front;
};

inline uint hash32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float random01(uint x) { return float(hash32(x) >> 8) * 0x1p-24f; }

// A separately shifted Hammersley set per pixel. Permute the cosine
// samples relative to the lens so repeated subpixel positions do not
// select the same hemisphere directions on successive pixels.
inline float2 sequence(uint i, uint n, uint key) {
    return fract(float2(float(i) / float(n), float(reverse_bits(i)) * 0x1p-32f) +
                 float2(random01(key), random01(key + 1)));
}

// Randomly shifted rank-1 lattice for a complete group of 32 film samples.
inline float2 lattice32(uint i, uint key) {
    return fract(float2(i, (i * 13u) & 31u) * (1.f / 32.f) + float2(random01(key), random01(key + 1)));
}

inline float3 cosineDirection(float3 n, float2 uv) {
    float3 x = normalize(cross(abs(n.z) < 0.95f ? float3(0, 0, 1) : float3(0, 1, 0), n));
    float c;
    float s = sincos(2 * M_PI_F * uv.y, c);
    return sqrt(uv.x) * (c * x + s * cross(n, x)) + sqrt(1.0f - uv.x) * n;
}

inline float3 texel(const device uchar4 *data, uint index) { return float3(data[index].zyx) * (1.0f / 255.0f); }
inline float3 bilinear(const device uchar4 *data, uint side, float2 uv) {
    float2 t = fract(uv) * float(side) - 0.5f;
    uint2 a = uint2(int2(floor(t))) & (side - 1);
    uint2 b = (a + 1) & (side - 1);
    float2 d = fract(t);
    return mix(mix(texel(data, a.x + a.y * side), texel(data, b.x + a.y * side), d.x),
               mix(texel(data, a.x + b.y * side), texel(data, b.x + b.y * side), d.x), d.y);
}

using Hit = intersection_result<triangle_data, instancing, curve_data>;
inline Surface surface(Hit hit, ray r, const device Geometry *geometry, const device Instance *instances,
                       const device packed_float3 *positions, const device uint *indices, const device float2 *uv,
                       const device uchar4 *atlas, const device float *widths) {
    const device Instance &inst = instances[hit.instance_id];
    const device Geometry &g = geometry[inst.mesh];
    const device packed_float3 *p = positions + g.vertexStart;
    float3 point = r.origin + r.direction * hit.distance;
    float3 color = g.color.xyz;
    float3 n;
    float tolerance = 0;
    if (hit.type == intersection_type::curve) {
        uint i = hit.primitive_id * 2;
        float3 center = mix(float3(p[i]), float3(p[i + 1]), hit.curve_parameter);
        if (g.affine)
            center = float3(inst.axes[0]) * center.x + float3(inst.axes[1]) * center.y +
                     float3(inst.axes[2]) * center.z;
        float3 delta = (point - float3(inst.offset)) - center;
        // When finite hit precision places the point slightly inside its
        // own tapered fiber, first move it to the surface before spawning.
        float radius = mix(widths[g.radii + i], widths[g.radii + i + 1], hit.curve_parameter);
        tolerance = max(0.f, radius - length(delta)) + 8.f * FLT_EPSILON;
        n = dot(delta, delta) > 1e-18f ? normalize(delta) : -r.direction;
    } else {
        const device uint *tri = indices + g.index + 3 * hit.primitive_id;
        uint a = tri[0], b = tri[1], c = tri[2];
        float3 v = p[a];
        float3 e = float3(p[b]) - v, f = float3(p[c]) - v;
        if (g.affine) {
            float3x3 model(float3(inst.axes[0]), float3(inst.axes[1]), float3(inst.axes[2]));
            e = model * e;
            f = model * f;
        }
        n = normalize(cross(e, f));
        // A near hit on a very large triangle can lose far more than one
        // hit-distance ULP. Reproject to the plane and account for the
        // edge extent when spawning a secondary ray.
        if (g.affine) v = float3(inst.axes[0]) * v.x + float3(inst.axes[1]) * v.y + float3(inst.axes[2]) * v.z;
        point += n * dot(n, v - (point - float3(inst.offset)));
        float3 span = max(abs(e), abs(f));
        tolerance = 2 * FLT_EPSILON * max3(span.x, span.y, span.z);
        if (g.size) {
            float2 st = hit.triangle_barycentric_coord;
            float2 coord = uv[g.uv + a] * (1 - st.x - st.y) + uv[g.uv + b] * st.x + uv[g.uv + c] * st.y;
            color *= bilinear(atlas + g.textureStart, g.size, coord);
        }
    }
    bool front = dot(n, r.direction) <= 0;
    if (!front) n = -n;
    float epsilon = 8 * FLT_EPSILON * max(1.f, max(hit.distance, max3(abs(point.x), abs(point.y), abs(point.z))));
    return Surface{color, n, point + max(epsilon, tolerance) * n, point, front};
}

inline float direct(instance_acceleration_structure world, Surface surf, float4 sun) {
    float nl = dot(surf.normal, sun.xyz);
    if (nl <= 0.f) return 0.f;
    intersector<instancing> shadow;
    shadow.accept_any_intersection(true);
    ray r(surf.origin, sun.xyz, 0.f, INFINITY);
    return shadow.intersect(r, world, 0xff).type == intersection_type::none ? nl * sun.w : 0.f;
}

// Conservative broad phase for a simple stage. Only use a floor/sky
// result when no ray in this sample could meet any other geometry.
inline bool missBox(float3 o, float3 d, constant Params &p) {
    float3 a = (p.lo.xyz - o) / d, b = (p.hi.xyz - o) / d;
    float3 t0 = min(a, b), t1 = max(a, b);
    return max(0.f, max3(t0.x, t0.y, t0.z)) > min3(t1.x, t1.y, t1.z);
}
inline float3 indirectDir(float3 n, uint i, uint count, uint key) {
    uint j = (i + key % count) % count;
    if ((count & (count - 1)) == 0) j = (i * (hash32(key + 8) | 1u) + hash32(key + 7)) & (count - 1);
    return cosineDirection(n, sequence(j, count, key + 2));
}

struct Guide {
    float4 direct, bounce; // radiance sums, w = depth sum
    float4 albedo;         // w = number of primary fiber hits
    float4 angle;          // view/sun cosines, sampled view cosine, variation flag
};

inline __attribute__((always_inline)) void
trace_sun(instance_acceleration_structure world, constant Params &params, const device Geometry *geometry,
          const device Instance *instances, const device packed_float3 *positions, const device uint *indices,
          const device float2 *uv, const device uchar4 *atlas, const device float *widths, device float4 *image,
          device Guide *guide, uint2 xy, bool split) {
    uint lanes = params.batch.w;
    uint lane = lanes == 32 ? xy.x & 31u : 0;
    if (lanes == 32) xy.x >>= 5;
    uint w = params.frame.x, h = params.frame.y;
    uint px = xy.x + xy.y * w;
    uint key = hash32(px ^ hash32(params.frame.z));
    float3 sum = params.batch.x && lane == 0 ? image[px].xyz : float3(0);
    Guide g = {};
    if (split && params.batch.x) g = guide[px];
    intersector<triangle_data, instancing, curve_data> closest;
    for (uint slot = params.batch.x + lane; slot < params.batch.x + params.batch.y; slot += lanes) {
        uint i = slot;
        if (split && params.frame.w >= 8) {
            uint n = params.frame.w;
            // Both indirect samples occur within the first four. Stop only
            // when that pilot saw no curves and constant direct radiance.
            if (slot >= 4 && g.albedo.w == 0 && g.angle.w == 0) {
                if (slot == 4) {
                    g.direct *= float(n) * 0.25f;
                    g.albedo *= float(n) * 0.25f;
                    g.angle.xy *= float(n) * 0.25f;
                }
                break;
            }
            // Swap disjoint pairs to spread pilot locations across the film
            // footprint without ever repeating or dropping a later index.
            uint b = n / 2 + 1, c = n / 4, d = 3 * n / 4;
            if (slot == 1)
                i = b;
            else if (slot == b)
                i = 1;
            if (c > 3 && slot == 2)
                i = c;
            else if (c > 3 && slot == c)
                i = 2;
            if (slot == 3)
                i = d;
            else if (slot == d)
                i = 3;
        }
        // A randomly shifted rank-1 lattice separates adjacent lens samples
        // on the full 32-point film grid. Preserve the preview pilot order.
        float2 sub =
            !split && params.frame.w == 32
                ? lattice32(i, key)
                : sequence(i, params.frame.w, key);
        float2 film = (float2(xy) + sub - 0.5f * float2(w, h)) / float(w);
        float3 d = normalize(params.forward.xyz + params.right.xyz * film.x - params.up.xyz * film.y);
        float inv = params.forward.w / dot(params.forward.xyz, d);
        ray primary(params.eye.xyz + params.eye.w * inv * d, d, 0.f, (10000.f - params.eye.w) * inv);
        if (!split && params.lo.w > 0 && primary.origin.z > params.stage.z && missBox(primary.origin, d, params)) {
            float t = (params.stage.z - primary.origin.z) / d.z;
            if (d.z >= 0.f || t >= primary.max_distance) {
                sum += params.sky.xyz;
                continue;
            }
            float3 floorP = primary.origin + d * t;
            if (t >= 0.f && all(abs(floorP.xy) < params.stage.xy)) {
                floorP.z = params.stage.z + params.stage.w;
                if (missBox(floorP, params.sun.xyz, params) &&
                    missBox(floorP, indirectDir(float3(0, 0, 1), i, params.frame.w, key), params)) {
                    sum += geometry[0].color.xyz * (params.sky.xyz + max(0.f, params.sun.z) * params.sun.w);
                    continue;
                }
            }
        }
        Hit h1 = closest.intersect(primary, world, 0xff);
        if (h1.type == intersection_type::none) {
            if (split) {
                if (g.direct.w > 0) g.angle.w = 1;
                g.direct.xyz += params.sky.xyz;
            } else
                sum += params.sky.xyz;
            continue;
        }
        Surface a = surface(h1, primary, geometry, instances, positions, indices, uv, atlas, widths);
        float3 L = float3(direct(world, a, params.sun));
        if (split) {
            if (slot > 0 && slot < 4 &&
                (g.direct.w == 0 || any(abs(g.direct.xyz - a.albedo * L * float(slot)) > 0.0001f)))
                g.angle.w = 1;
            g.direct.xyz += a.albedo * L;
            g.direct.w += h1.distance;
            g.albedo.xyz += a.albedo;
            float2 angles = float2(-dot(a.normal, d), max(dot(a.normal, params.sun.xyz), 0.f));
            g.angle.xy += angles;
            g.albedo.w += float(h1.type == intersection_type::curve);
            // Random film shift makes either selected sample marginally uniform.
            if (i != 0 && i != params.frame.w / 2 + 1) continue;
            g.bounce.w += h1.distance;
            g.angle.z += angles.x;
            L = 0;
        }
        ray bounce(a.origin, indirectDir(a.normal, i, params.frame.w, key), 0.f, INFINITY);
        Hit h2 = closest.intersect(bounce, world, 0xff);
        if (h2.type == intersection_type::none) {
            L += params.sky.xyz;
        } else {
            Surface b = surface(h2, bounce, geometry, instances, positions, indices, uv, atlas, widths);
            // Cycles stops at the next surface after the diffuse limit.
            // A ray escaping from the last vertex still sees the world.
            float3 incoming = float3(direct(world, b, params.sun));
            uint q = hash32(key ^ i);
            float3 exitDir = cosineDirection(b.normal, float2(random01(q), random01(q + 1)));
            intersector<instancing> skyTest;
            skyTest.accept_any_intersection(true);
            ray escape(b.origin, exitDir, 0.f, INFINITY);
            if (skyTest.intersect(escape, world, 0xff).type == intersection_type::none) incoming += params.sky.xyz;
            L += b.albedo * incoming;
        }
        if (split)
            g.bounce.xyz += a.albedo * L;
        else
            sum += a.albedo * L;
    }
    if (split)
        guide[px] = g;
    else {
        if (lanes == 32) sum = simd_sum(sum);
        if (!lane) image[px] = float4(sum, 1);
    }
}

kernel void huge_trace(instance_acceleration_structure world [[buffer(0)]], constant Params &params [[buffer(1)]],
                       const device Geometry *geometry [[buffer(2)]],
                       const device Instance *instances [[buffer(3)]],
                       const device packed_float3 *positions [[buffer(4)]],
                       const device uint *indices [[buffer(5)]], const device float2 *uv [[buffer(6)]],
                       const device uchar4 *atlas [[buffer(7)]], const device float *widths [[buffer(12)]],
                       device float4 *image [[buffer(8)]], device Guide *guide [[buffer(9)]],
                       uint2 xy [[thread_position_in_grid]]) {
    if (params.batch.z != 0)
        trace_sun(world, params, geometry, instances, positions, indices, uv, atlas, widths, image, guide, xy,
                  true);
    else
        trace_sun(world, params, geometry, instances, positions, indices, uv, atlas, widths, image, guide, xy,
                  false);
}

// Regress the noisy lighting against depth and orientation. Use the less
// noisy full-sample features as predictors at the center pixel. The outgoing
// cosine helps distinguish the open sky from the underside of the fur.
inline float3 predict(float4 sum, float4 z, float4 a, float zz, float aa, float za, float ridge) {
    float3 avg = sum.xyz / sum.w;
    float vz = zz - z.w * z.w / sum.w + 0.055f * sum.w;
    float va = aa - a.w * a.w / sum.w + ridge * sum.w;
    float cov = za - z.w * a.w / sum.w;
    float3 dz = z.xyz - avg * z.w;
    float3 da = a.xyz - avg * a.w;
    float3 correction =
        ((va * dz - cov * da) * z.w + (vz * da - cov * dz) * a.w) / (sum.w * (vz * va - cov * cov));
    return clamp(avg - correction, avg * 0.05f, avg * 3.f);
}

// Filter indirect radiance across matching surfaces. Preserve direct-light
// edges, with a narrow extra filter for subpixel strand coverage.
kernel void reconstruct(constant Params &p [[buffer(0)]], const device Guide *input [[buffer(1)]],
                        device float4 *image [[buffer(2)]], uint2 xy [[thread_position_in_grid]]) {
    uint w = p.frame.x, h = p.frame.y, id = xy.x + xy.y * w;
    Guide center = input[id];
    float spp = float(p.frame.w);
    float4 a = center.albedo / spp;
    float depth = center.direct.w;
    float4 bounced = 0, lit = 0;
    float4 depthLight = 0, depthSun = 0;
    float second = 0, sunSecond = 0;
    float4 facingLight = 0, facingSun = 0;
    float2 interaction = 0, square = 0;
    float scale = 1000.f / (depth / spp + 0.0001f);
    for (int y = -4; y <= 4; ++y)
        for (int x = -4; x <= 4; ++x) {
            int2 t = clamp(int2(xy) + int2(x, y), int2(0), int2(w - 1, h - 1));
            Guide g = input[t.x + t.y * w];
            float4 d = a - g.albedo / spp;
            float dz = abs(g.direct.w - depth) / (0.01f * depth + 1.e-4f);
            float dist = float(x * x + y * y);
            float edge = 46 * dot(d, d) + dz;
            float sw = exp2(-0.094f * dist - edge);
            float lw = exp2(-0.65f * dist - edge);
            // Fit lighting versus the depth of the two actually traced samples,
            // then query at the less noisy full-coverage depth. Foreground
            // fibers tend to see more of the sky than fibers behind them.
            float z = clamp((g.bounce.w * 0.5f - depth / spp) * scale, -6.f, 6.f);
            float4 signal = float4(g.bounce.xyz, 1);
            bounced += signal * sw;
            depthLight += signal * (sw * z);
            second += sw * z * z;
            float cameraZ = clamp((g.direct.w - depth) * scale / spp, -6.f, 6.f);
            float4 visible = float4(g.direct.xyz, 1);
            lit += visible * lw;
            depthSun += visible * (lw * cameraZ);
            sunSecond += lw * cameraZ * cameraZ;
            float2 projected = float2(0.5f * g.angle.z, g.angle.y / spp) - center.angle.xy / spp;
            interaction += float2(sw * z, lw * cameraZ) * projected;
            square += float2(sw, lw) * projected * projected;
            facingLight += signal * (sw * projected.x);
            facingSun += visible * (lw * projected.y);
        }
    float3 avg = bounced.xyz / bounced.w;
    float3 sunPredict = predict(lit, depthSun, facingSun, sunSecond, square.y, interaction.y, 0.006f);
    float3 skyPredict = predict(bounced, depthLight, facingLight, second, square.x, interaction.x, 0.02f);
    float3 sun = mix(center.direct.xyz, sunPredict, a.w * min(0.7f, 8.f / spp));
    float3 indirect = mix(avg, skyPredict, a.w);
    image[id] = float4(sun + 0.5f * spp * indirect, 1);
}

// Extended transport for static opaque emitters, ideal metal, clear dielectric,
// Lambert and Christensen-Burley diffusion.
struct Closure {
    float4 emission; // w is the interior index
    float4 radius;   // mean free path in scene units
    uint kind, veins, pad[2];
};
struct Lamp {
    float4 position;
    float4 flux; // RGB power / (4 pi^2), w = sum
};

inline float pointFactor(float3 v, float3 n) {
    float inv = rsqrt(max(dot(v, v), 1e-20f));
    return max(dot(n, v), 0.f) * inv * inv * inv;
}

// An untransformed, single triangle asset can traverse the BLAS directly.
inline Hit closestHit(instance_acceleration_structure world, ray r) {
    intersector<triangle_data, instancing, curve_data> it;
    return it.intersect(r, world, 0xff);
}
inline Hit closestHit(primitive_acceleration_structure world, ray r) {
    intersector<triangle_data> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    auto t = it.intersect(r, world);
    Hit hit;
    hit.type = t.type;
    if (t.type != intersection_type::none) {
        hit.primitive_id = t.primitive_id;
        hit.instance_id = 0;
        hit.distance = t.distance;
        hit.triangle_barycentric_coord = t.triangle_barycentric_coord;
    }
    return hit;
}
inline bool unblocked(instance_acceleration_structure world, ray r) {
    intersector<instancing> it;
    it.accept_any_intersection(true);
    return it.intersect(r, world, 0xff).type == intersection_type::none;
}
inline bool unblocked(primitive_acceleration_structure world, ray r) {
    intersector<> it;
    it.assume_geometry_type(geometry_type::triangle);
    it.force_opacity(forced_opacity::opaque);
    it.accept_any_intersection(true);
    return it.intersect(r, world).type == intersection_type::none;
}

// Draw one delta light proportional to its unoccluded RGB sum. This only
// changes the proposal density. Visibility is always tested at the shading point.
template <typename World>
inline float3 lightSample(World world, Surface a, float4 sun, constant Lamp *lights, uint count, float xi) {
    float sunWeight = 3.f * max(0.f, dot(a.normal, sun.xyz)) * sun.w;
    float total = sunWeight;
    for (uint j = 0; j < count; ++j) {
        total += lights[j].flux.w * pointFactor(lights[j].position.xyz - a.point, a.normal);
    }
    if (total <= 0) return 0;
    float target = total * xi;
    float3 direction = sun.xyz;
    float3 value = 1.f / 3.f;
    float farT = INFINITY;
    if (target >= sunWeight) {
        float cdf = sunWeight;
        for (uint j = 0; j < count; ++j) {
            float3 v = lights[j].position.xyz - a.point;
            float q = lights[j].flux.w * pointFactor(v, a.normal);
            if (q <= 0) continue;
            cdf += q;
            value = lights[j].flux.xyz / lights[j].flux.w;
            float3 shadow = lights[j].position.xyz - a.origin;
            farT = length(shadow);
            direction = shadow / max(farT, 1e-12f);
            if (cdf > target) break;
        }
    }
    return unblocked(world, ray(a.origin, direction, 0.f, farT)) ? total * value : float3(0);
}

inline float fresnel(float cosI, float eta, float cosT) {
    float s = (eta * cosI - cosT) / (eta * cosI + cosT);
    float p = (cosI - eta * cosT) / (cosI + eta * cosT);
    return 0.5f * (s * s + p * p);
}

// Invert 1 - (3 exp(-x/3) + exp(-x))/4 via the triple-angle identity.
// 2 sinh(asinh(2u)/3) solves t^3 + 3t = 4u for t = exp(-x/3).
inline float diskRadius(float x) {
    float y = 2.f * (1.f - x * 0.99637900937f);
    float k = powr(y + sqrt(y * y + 1.f), 1.f / 3.f);
    return max(-3.f * log(k - 1.f / k), 0.f);
}
inline float3 profile(float3 d, float r) {
    float3 t = exp(-r / (3.f * d));
    return select(float3(0), t * (1.f + t * t) / d, r < 16.f * d);
}

// Project a radially sampled disk along one of three axes. Traverse all
// crossings of the owning instance. Stream their weighted reservoir in
// registers, without storing a hit list or retracing a selected crossing.
template <typename World>
inline bool diffuseExit(World world, thread Surface &a, uint owner, float3 d, float2 u, uint key,
                        thread float3 &weight, const device Geometry *geometry, const device Instance *instances,
                        const device packed_float3 *positions, const device uint *indices, const device float2 *uv,
                        const device uchar4 *atlas, const device float *widths) {
    float3 n = a.normal;
    float3 tangent = cross(float3(1), n);
    if (dot(tangent, tangent) < 1e-12f) tangent = cross(float3(-1, 1, 1), n);
    float3 x = normalize(tangent), y = cross(n, x);
    float3 axis = n, t = x, b = y;
    float phi = 2.f * u.y;
    if (u.y >= 0.75f) {
        axis = y;
        b = n;
        phi = 4.f * u.y - 3.f;
    } else if (u.y >= 0.5f) {
        axis = x;
        t = n;
        phi = 4.f * u.y - 2.f;
    }
    float s = 3.f * u.x;
    float scale = d[min(uint(s), 2u)];
    float rad = scale * diskRadius(fract(s));
    float h = sqrt(max(0.f, 256.f * scale * scale - rad * rad));
    float c;
    float sine = sincos(phi * (2.f * M_PI_F), c);
    float3 start = a.point + axis * h + rad * (c * t + sine * b);
    ray probe(start, -axis, 0.f, 2.f * h);
    float3 disk = profile(d, rad);
    float pdf = (disk.x + disk.y + disk.z) / 3.f;
    if (pdf <= 0) return false;
    float mass = 0;
    float3 chosenColor = 0, chosenN = 0, chosenP = 0;
    while (probe.min_distance < probe.max_distance) {
        Hit hit = closestHit(world, probe);
        if (hit.type == intersection_type::none) break;
        probe.min_distance = hit.distance + max(1e-7f, hit.distance * 4.f * FLT_EPSILON);
        if (hit.instance_id != owner) continue;
        Surface exit = surface(hit, probe, geometry, instances, positions, indices, uv, atlas, widths);
        float3 ng = exit.front == a.front ? exit.normal : -exit.normal;
        float3 pdf3 = abs(float3(dot(n, ng) * 0.5f, dot(x, ng) * 0.25f, dot(y, ng) * 0.25f));
        float mis = pdf3[u.y < 0.5f ? 0 : (u.y < 0.75f ? 1 : 2)] / dot(pdf3, pdf3);
        float3 energy = profile(d, length(exit.point - a.point)) * (mis / pdf);
        float w = energy.x + energy.y + energy.z;
        if (w <= 0) continue;
        mass += w;
        if (random01(key++) * mass < w) {
            chosenColor = energy / w;
            chosenN = ng;
            chosenP = exit.point;
        }
    }
    if (mass <= 0) return false;
    weight *= mass * chosenColor;
    a.normal = chosenN;
    a.point = chosenP;
    a.origin = chosenP + 8.f * FLT_EPSILON * max(1.f, length(chosenP)) * chosenN;
    return true;
}

inline float veins(float3 p) {
    float phase = dot(p, float3(9, 3, 22)) + 1.6f * sin(dot(p, float3(13, 21, 6)));
    return 1.f - 0.43f * powr(saturate(0.5f + 0.5f * sin(phase)), 12.f);
}
inline float uniformStratum(uint i, uint count, uint key) {
    // Independent random rotation of each dimension of a rank-1 lattice.
    if (count & (count - 1)) return random01(key ^ hash32(i));
    return fract(float((i * (hash32(key) | 1u)) & (count - 1)) / float(count) + random01(key + 1));
}

template <bool matte = false, typename World>
inline void transport(World world, constant Params &params, const device Geometry *geometry,
                      const device Instance *instances, const device packed_float3 *positions,
                      const device uint *indices, const device float2 *uv, const device uchar4 *atlas,
                      const device float *widths, device float4 *image, const device Closure *materials,
                      constant Lamp *lights, uint2 xy) {
    uint lanes = params.batch.w;
    uint lane = lanes == 32 ? xy.x & 31u : 0;
    if (lanes == 32) xy.x >>= 5;
    uint w = params.frame.x, h = params.frame.y;
    uint px = xy.x + w * xy.y;
    uint key = hash32(px ^ hash32(params.frame.z)), count = params.frame.w;
    float3 sum = params.batch.x && !lane ? image[px].xyz : float3(0);
    for (uint i = params.batch.x + lane; i < params.batch.x + params.batch.y; i += lanes) {
        float2 sub = matte && count == 32 ? lattice32(i, key) : sequence(i, count, key);
        float2 film = (float2(xy) + sub - 0.5f * float2(w, h)) / float(w);
        float3 view = normalize(params.forward.xyz + params.right.xyz * film.x - params.up.xyz * film.y);
        float inv = params.forward.w / dot(params.forward.xyz, view);
        ray r(params.eye.xyz + params.eye.w * inv * view, view, 0.f, (10000.f - params.eye.w) * inv);
        uint diffuse = 0;
        float3 beta = 1;
        for (uint depth = 0; depth <= params.limits.x + 1; ++depth) {
            // After the last diffuse bounce, only the constant sky can
            // contribute in an entirely matte, non-emissive scene.
            if (matte && (depth > params.limits.x || diffuse > params.limits.y)) {
                if (unblocked(world, r)) sum += beta * params.sky.xyz;
                break;
            }
            Hit hit = closestHit(world, r);
            if (hit.type == intersection_type::none) {
                sum += beta * params.sky.xyz;
                break;
            }
            const device Closure &m = materials[geometry[instances[hit.instance_id].mesh].material];
            if (!matte) sum += beta * m.emission.xyz;
            if (depth > params.limits.x || diffuse > params.limits.y) break;
            Surface a = surface(hit, r, geometry, instances, positions, indices, uv, atlas, widths);
            beta *= a.albedo;
            if (!matte && m.veins) beta *= veins(a.point);
            uint seq = hash32(key + depth + 17);
            float xi = uniformStratum(i, count, seq);
            if (!matte && (m.kind == 1 || m.kind == 2)) {
                float3 out = reflect(r.direction, a.normal);
                float3 origin = a.origin;
                if (m.kind == 2) {
                    float eta = a.front ? 1.f / m.emission.w : m.emission.w;
                    float cosI = saturate(-dot(a.normal, r.direction));
                    float cos2 = 1.f - eta * eta * (1.f - cosI * cosI);
                    if (eta == 1.f || (cos2 > 0.f && xi >= fresnel(cosI, eta, sqrt(cos2)))) {
                        out = eta == 1.f ? r.direction : eta * r.direction + (eta * cosI - sqrt(cos2)) * a.normal;
                        origin = 2.f * a.point - origin;
                    }
                }
                r = ray(origin, normalize(out), 0.f, INFINITY);
                continue;
            }
            if (!matte && m.kind == 3 && !diffuse) {
                uint j =
                    (count & (count - 1)) ? i : ((i * (hash32(seq + 2) | 1u) + hash32(seq + 3)) & (count - 1));
                if (!diffuseExit(world, a, hit.instance_id, m.radius.xyz, sequence(j, count, seq + 4),
                                 hash32(seq ^ i), beta, geometry, instances, positions, indices, uv, atlas,
                                 widths))
                    break;
            }
            sum += beta * lightSample(world, a, params.sun, lights, params.limits.z, xi);
            uint q = hash32(hash32(i) + seq + 31);
            float2 direction = float2(random01(q), random01(q + 1));
            r = ray(a.origin, cosineDirection(a.normal, direction), 0.f, INFINITY);
            ++diffuse;
        }
    }
    if (lanes == 32) sum = simd_sum(sum);
    if (!lane) image[px] = float4(sum, 1);
}

kernel void huge_path(instance_acceleration_structure world [[buffer(0)]], constant Params &params [[buffer(1)]],
                      const device Geometry *geometry [[buffer(2)]],
                      const device Instance *instances [[buffer(3)]],
                      const device packed_float3 *positions [[buffer(4)]],
                      const device uint *indices [[buffer(5)]], const device float2 *uv [[buffer(6)]],
                      const device uchar4 *atlas [[buffer(7)]], const device float *widths [[buffer(12)]],
                      device float4 *image [[buffer(8)]], const device Closure *materials [[buffer(10)]],
                      constant Lamp *lights [[buffer(11)]], uint2 xy [[thread_position_in_grid]]) {
    transport(world, params, geometry, instances, positions, indices, uv, atlas, widths, image, materials, lights,
              xy);
}

kernel void huge_mesh(primitive_acceleration_structure world [[buffer(0)]], constant Params &params [[buffer(1)]],
                      const device Geometry *geometry [[buffer(2)]],
                      const device Instance *instances [[buffer(3)]],
                      const device packed_float3 *positions [[buffer(4)]],
                      const device uint *indices [[buffer(5)]], const device float2 *uv [[buffer(6)]],
                      const device uchar4 *atlas [[buffer(7)]], const device float *widths [[buffer(12)]],
                      device float4 *image [[buffer(8)]], const device Closure *materials [[buffer(10)]],
                      constant Lamp *lights [[buffer(11)]], uint2 xy [[thread_position_in_grid]]) {
    transport(world, params, geometry, instances, positions, indices, uv, atlas, widths, image, materials, lights,
              xy);
}

kernel void huge_matte(instance_acceleration_structure world [[buffer(0)]], constant Params &params [[buffer(1)]],
                      const device Geometry *geometry [[buffer(2)]],
                      const device Instance *instances [[buffer(3)]],
                      const device packed_float3 *positions [[buffer(4)]],
                      const device uint *indices [[buffer(5)]], const device float2 *uv [[buffer(6)]],
                      const device uchar4 *atlas [[buffer(7)]], const device float *widths [[buffer(12)]],
                      device float4 *image [[buffer(8)]], const device Closure *materials [[buffer(10)]],
                      constant Lamp *lights [[buffer(11)]], uint2 xy [[thread_position_in_grid]]) {
    transport<true>(world, params, geometry, instances, positions, indices, uv, atlas, widths, image, materials, lights,
              xy);
}
