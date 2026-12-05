// HyperBlend Metal path tracer: a line-by-line port of pathtracer.rs (Cycles-matched shading) that uses the
// GPU's ray-tracing hardware for intersection. Keep it in sync with the CPU tracer; the Rust side checks the
// two agree statistically (tests/gpu_parity).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

#define PI_F 3.14159265358979323846f
#define TAU_F 6.28318530717958647692f
#define INV_PI_F 0.31830988618379067154f

constant uint MAX_DIFFUSE = 4;
constant uint MAX_GLOSSY = 4;
constant uint MAX_TRANSMISSION = 12;
constant uint MAX_TRANSPARENT = 8;
constant uint MAX_VOLUME = 0;
constant float CLAMP_INDIRECT = 30.0f;
constant float FILTER_GLOSSY = 1.0f;
constant float COAT_IOR = 1.5f;
constant float WEIGHT_CUTOFF = 1e-5f;
constant uint TAB_RES = 16;

struct Params {
    uint width, height, sample_start, sample_count;
    uint seed, max_bounce, n_lights, n_mesh;
    int env_entry, mesh_entry;
    uint env_w, env_h;
    float env_strength, env_total;
    uint env_solid, n_sel;
    float4 env_solid_color;
    float4 eye, fwd, right, up;
    float half_w, half_h, aperture, focus;
    float pixel_spread, fog_anisotropy; uint has_transparent, n_opaque;
    float4 fog_color_density;
};

struct TriG { float4 n0, n1, n2, gn; uint mat, obj, pad0, pad1; };
struct TriV { float4 v0, e1, e2; };
// base = (rgb, roughness); p1 = (metallic, ior, transmission, coat); p2 = (coat_rough, transparency, bump_strength, bump_distance)
struct MatG { float4 base, p1, p2, emis, color2; uint proc; float pscale; float pa; uint flags; };
// kind 0 rect: a=(c, lu) b=(u, lv) c=(v,0) d=(n,0); kind 1 point/spot: a=(p, r) b=(axis, cos_half) c=(smooth,..); kind 2 sun: a=(d, cos_half) b=(t,0) c=(bt,0)
struct LightG { uint kind, has_spot, pad0, pad1; float4 a, b, c, d, le; };
struct MeshL { uint tri; float area; uint pad0, pad1; float4 le; };

struct Ctx {
    constant Params *P;
    device const TriG *tris;
    device const TriV *triv;
    device const MatG *mats;
    device const float4 *objinv;
    device const LightG *lights;
    device const float *sel_cdf;
    device const float *sel_pdf;
    device const MeshL *meshl;
    device const float *mesh_cdf;
    device const uint *tri_to_mesh;
    device const float4 *env_px;
    device const float *env_marg;
    device const float *env_cond;
    device const float *tab; // e[256] | e_avg[16] | s_ior[4096] | glass_e[4096] | glass_e_inv[4096] | glass_e_avg[256] | glass_e_inv_avg[256]
    device const uint *sobol;
    device const float *ftab;
    device const uint *prim_to_tri;
};

// ------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------

inline float avg3(float3 a) { return (a.x + a.y + a.z) * (1.0f / 3.0f); }
inline float maxc(float3 a) { return max(a.x, max(a.y, a.z)); }
inline bool is_zero(float3 a) { return a.x == 0.0f && a.y == 0.0f && a.z == 0.0f; }
inline float3 safe_normalize(float3 a) {
    float l = length(a);
    return l > 1e-20f ? a / l : float3(0, 0, 1);
}
inline void make_frame(float3 n, thread float3 &t, thread float3 &b) {
    float s = copysign(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}
inline float3 to_local(float3 v, float3 t, float3 b, float3 n) { return float3(dot(v, t), dot(v, b), dot(v, n)); }
inline float3 to_world(float3 v, float3 t, float3 b, float3 n) { return v.x * t + v.y * b + v.z * n; }
inline float power_heuristic(float a, float b) {
    float a2 = a * a, b2 = b * b;
    if (a2 + b2 <= 0.0f || !isfinite(a2)) return 1.0f;
    return a2 / (a2 + b2);
}
inline float2 sample_disk(float u1, float u2) {
    float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) return float2(0);
    float r, phi;
    if (a * a > b * b) { r = a; phi = (PI_F / 4.0f) * (b / a); }
    else { r = b; phi = (PI_F / 2.0f) - (PI_F / 4.0f) * (a / b); }
    return float2(r * cos(phi), r * sin(phi));
}
inline float3 sample_cos_hemisphere(float u1, float u2) {
    float2 d = sample_disk(u1, u2);
    return float3(d.x, d.y, sqrt(max(1.0f - d.x * d.x - d.y * d.y, 0.0f)));
}
inline float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cos_theta, 1e-6f);
    return (1.0f - g2) / (4.0f * PI_F * denom * sqrt(denom));
}
inline float3 sample_hg(float3 d, float g, float u1, float u2, thread float &pdf) {
    float cos_theta;
    if (fabs(g) < 1e-3f) {
        cos_theta = 1.0f - 2.0f * u1;
    } else {
        float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cos_theta = clamp((1.0f + g * g - sq * sq) / (2.0f * g), -1.0f, 1.0f);
    }
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float phi = TAU_F * u2;
    float3 t, b;
    make_frame(d, t, b);
    pdf = hg_phase(cos_theta, g);
    return safe_normalize(to_world(float3(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta), t, b, d));
}
inline float3 ensure_valid_specular_reflection(float3 ng, float3 i, float3 n) {
    float iz = dot(i, ng);
    if (iz <= 0.0f) return ng;
    float ndi = dot(n, i);
    if (ndi <= 1e-4f) {
        float t = clamp((1e-3f - ndi) / max(iz - ndi, 1e-6f), 0.0f, 1.0f);
        n = safe_normalize(n * (1.0f - t) + ng * t);
        ndi = dot(n, i);
    }
    float3 r = n * (2.0f * ndi) - i;
    float threshold = min(0.9f * iz, 0.01f);
    if (dot(ng, r) >= threshold) return n;
    float3 xv = n - ng * dot(n, ng);
    if (dot(xv, xv) < 1e-12f) return ng;
    float3 x = safe_normalize(xv);
    float ix = dot(i, x);
    float a = ix * ix + iz * iz;
    float b = 2.0f * (a + iz * threshold);
    float c = (threshold + iz) * (threshold + iz);
    float disc = sqrt(max(b * b - 4.0f * a * c, 0.0f));
    float nz2 = ix < 0.0f ? 0.25f * (b + disc) / a : 0.25f * (b - disc) / a;
    float nx = sqrt(max(1.0f - nz2, 0.0f));
    float nz = sqrt(max(nz2, 0.0f));
    return safe_normalize(x * nx + ng * nz);
}
// Ray Tracing Gems ch. 6: robust origin offset along the (ray-side) geometric normal.
inline float3 offset_ray(float3 p, float3 n) {
    const float origin = 1.0f / 32.0f;
    const float float_scale = 1.0f / 65536.0f;
    const float int_scale = 256.0f;
    int3 of_i = int3(int_scale * n.x, int_scale * n.y, int_scale * n.z);
    float3 p_i = float3(as_type<float>(as_type<int>(p.x) + ((p.x < 0) ? -of_i.x : of_i.x)),
                        as_type<float>(as_type<int>(p.y) + ((p.y < 0) ? -of_i.y : of_i.y)),
                        as_type<float>(as_type<int>(p.z) + ((p.z < 0) ? -of_i.z : of_i.z)));
    return float3(fabs(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
                  fabs(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
                  fabs(p.z) < origin ? p.z + float_scale * n.z : p_i.z);
}

// ------------------------------------------------------------------------------------------------
// Owen-scrambled Sobol (identical integer math to sampler.rs)
// ------------------------------------------------------------------------------------------------

inline uint hash_u32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
inline uint hash_combine(uint seed, uint v) { return seed ^ (v + 0x9e3779b9u + (seed << 6) + (seed >> 2)); }
inline uint laine_karras(uint x, uint seed) {
    x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x;
}
inline uint nus(uint x, uint seed) { return reverse_bits(laine_karras(reverse_bits(x), seed)); }
inline float to_unit(uint x) { return min(float(x >> 8) * (1.0f / 16777216.0f), 0.99999994f); }

struct Sampler { uint pixel_seed; uint sample_index; uint group; };
inline Sampler sampler_new(uint px, uint py, uint frame_seed, uint si) {
    Sampler s;
    s.pixel_seed = hash_u32(hash_combine(hash_u32((px * 0x8da6b343u) ^ (py * 0xd8163841u)), frame_seed));
    s.sample_index = si;
    s.group = 0;
    return s;
}
inline uint sobol(device const uint *T, uint index, uint dim) {
    device const uint *t = T + dim * 1024u;
    return t[index & 0xffu] ^ t[256u + ((index >> 8) & 0xffu)] ^ t[512u + ((index >> 16) & 0xffu)] ^ t[768u + (index >> 24)];
}
inline float4 next4(thread Sampler &s, device const uint *T) {
    uint seed = hash_u32(hash_combine(s.pixel_seed, s.group));
    s.group += 1;
    uint idx = nus(s.sample_index, seed);
    float4 o;
    for (uint d = 0; d < 4; d++) {
        uint sv = sobol(T, idx, d);
        uint dseed = hash_u32(hash_combine(seed, d + 1));
        o[d] = to_unit(nus(sv, dseed));
    }
    return o;
}
inline float next1(thread Sampler &s) {
    uint seed = hash_u32(hash_combine(s.pixel_seed ^ 0xa511e9b3u, s.group));
    s.group += 1;
    uint idx = nus(s.sample_index, seed);
    return to_unit(nus(reverse_bits(idx), hash_u32(seed ^ 0x68e31da4u)));
}

// ------------------------------------------------------------------------------------------------
// Cycles procedural textures (cycles_tex.rs)
// ------------------------------------------------------------------------------------------------

inline uint rotl(uint x, uint k) { return (x << k) | (x >> (32u - k)); }
inline uint hash_uint3(uint kx, uint ky, uint kz) {
    uint init = 0xdeadbeefu + (3u << 2) + 13u;
    uint a = init + kx, b = init + ky, c = init + kz;
    c ^= b; c -= rotl(b, 14);
    a ^= c; a -= rotl(c, 11);
    b ^= a; b -= rotl(a, 25);
    c ^= b; c -= rotl(b, 16);
    a ^= c; a -= rotl(c, 4);
    b ^= a; b -= rotl(a, 14);
    c ^= b; c -= rotl(b, 24);
    return c;
}
inline float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
inline float grad3(uint hash, float x, float y, float z) {
    uint h = hash & 15u;
    float u = h < 8u ? x : y;
    float vt = (h == 12u || h == 14u) ? x : z;
    float v = h < 4u ? y : vt;
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}
inline float bi_mix(float v0, float v1, float v2, float v3, float x, float y) {
    float x1 = 1.0f - x;
    return (1.0f - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x);
}
inline float perlin_3d(float x, float y, float z) {
    float flx = floor(x), fly = floor(y), flz = floor(z);
    float fx = x - flx, fy = y - fly, fz = z - flz;
    uint x0 = uint(int(flx)), y0 = uint(int(fly)), z0 = uint(int(flz));
    uint x1 = x0 + 1u, y1 = y0 + 1u, z1 = z0 + 1u;
    float u = fade(fx), v = fade(fy), w = fade(fz);
    float a = bi_mix(grad3(hash_uint3(x0, y0, z0), fx, fy, fz),
                     grad3(hash_uint3(x1, y0, z0), fx - 1.0f, fy, fz),
                     grad3(hash_uint3(x0, y1, z0), fx, fy - 1.0f, fz),
                     grad3(hash_uint3(x1, y1, z0), fx - 1.0f, fy - 1.0f, fz), u, v);
    float b = bi_mix(grad3(hash_uint3(x0, y0, z1), fx, fy, fz - 1.0f),
                     grad3(hash_uint3(x1, y0, z1), fx - 1.0f, fy, fz - 1.0f),
                     grad3(hash_uint3(x0, y1, z1), fx, fy - 1.0f, fz - 1.0f),
                     grad3(hash_uint3(x1, y1, z1), fx - 1.0f, fy - 1.0f, fz - 1.0f), u, v);
    return (1.0f - w) * a + w * b;
}
inline float snoise_3d(float3 p) {
    float r = perlin_3d(p.x, p.y, p.z);
    return 0.9820f * (isfinite(r) ? r : 0.0f);
}
inline float noise_fbm(float3 p, float detail, float roughness, float lacunarity) {
    float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
    int n = int(detail);
    for (int i = 0; i <= n; i++) {
        float t = snoise_3d(fscale * p);
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    float rmd = detail - floor(detail);
    if (rmd != 0.0f) {
        float t = snoise_3d(fscale * p);
        float sum2 = sum + t * amp;
        float a = 0.5f * sum / maxamp + 0.5f;
        float b = 0.5f * sum2 / (maxamp + amp) + 0.5f;
        return (1.0f - rmd) * a + rmd * b;
    }
    return 0.5f * sum / maxamp + 0.5f;
}
inline float tex_noise_fac(float3 co, float scale, float detail, float roughness, float lacunarity) {
    return noise_fbm(co * scale, clamp(detail, 0.0f, 15.0f), max(roughness, 0.0f), lacunarity);
}
// kind: 0 rings Z, 1 bands diagonal
inline float wave_sin(uint kind, float3 p_in, float distortion, float detail, float dscale, float droughness) {
    float3 p = (p_in + 0.000001f) * 0.999999f;
    float n = kind == 0u ? sqrt(p.x * p.x + p.y * p.y) * 20.0f : (p.x + p.y + p.z) * 10.0f;
    if (distortion != 0.0f) {
        n += distortion * (noise_fbm(p * dscale, clamp(detail, 0.0f, 15.0f), clamp(droughness, 0.0f, 1.0f), 2.0f) * 2.0f - 1.0f);
    }
    return 0.5f + 0.5f * sin(n - PI_F * 0.5f);
}
inline float svm_checker(float3 p) {
    float x = (p.x + 0.000001f) * 0.999999f, y = (p.y + 0.000001f) * 0.999999f, z = (p.z + 0.000001f) * 0.999999f;
    uint xi = uint(abs(int(floor(x)))), yi = uint(abs(int(floor(y)))), zi = uint(abs(int(floor(z))));
    return (uint((xi % 2u) == (yi % 2u)) == (zi % 2u)) ? 1.0f : 0.0f;
}
inline float eval_height(device const MatG &m, float3 co) {
    switch (m.proc) {
        case 1: return tex_noise_fac(co, m.pscale, m.pa, 0.55f, 2.0f);
        case 2: return svm_checker(co * m.pscale);
        case 3: {
            float s = max(m.pscale, 0.1f);
            return wave_sin(0u, float3(co.x * s, co.y * s, co.z * 0.22f * s), max(m.pa * 0.45f, 1.0f), 4.5f, 2.0f, 0.55f);
        }
        case 4: {
            float s = max(m.pscale, 0.1f);
            return wave_sin(1u, co * s, 8.5f, 6.0f, 2.0f, 0.6f);
        }
        case 5: {
            float3 q = float3(co.x * m.pscale, co.y * max(m.pscale * 0.08f, 1.0f), co.z * m.pscale);
            return tex_noise_fac(q, 1.0f, 8.0f, 0.65f, 2.0f);
        }
        default: return 0.0f;
    }
}
inline float3 color_ramp2(float fac, float p0, float3 c0, float p1, float3 c1) {
    if (fac <= p0) return c0;
    if (fac >= p1) return c1;
    return c0 + (c1 - c0) * ((fac - p0) / (p1 - p0));
}
inline float map_range01(float v, float to_min, float to_max) {
    float r = to_min + v * (to_max - to_min);
    return clamp(r, min(to_min, to_max), max(to_min, to_max));
}
inline void graph_from_fac(device const MatG &m, float f, thread float3 &albedo, thread float &rough) {
    float3 base = m.base.xyz;
    float r = m.base.w;
    albedo = base;
    rough = r;
    switch (m.proc) {
        case 1: albedo = base + (m.color2.xyz - base) * clamp(f, 0.0f, 1.0f); break;
        case 2: albedo = f == 1.0f ? base : m.color2.xyz; break;
        case 3:
            albedo = color_ramp2(f, 0.2f, m.color2.xyz, 0.8f, base);
            rough = map_range01(f, max(r - 0.10f, 0.05f), min(r + 0.10f, 0.98f));
            break;
        case 4: albedo = color_ramp2(f, 0.25f, base, 0.85f, m.color2.xyz); break;
        case 5: {
            float delta = clamp(m.pa * 0.6f, 0.02f, 0.35f);
            rough = map_range01(f, max(r - delta, 0.02f), min(r + delta, 0.95f));
            break;
        }
        default: break;
    }
}

// ------------------------------------------------------------------------------------------------
// microfacet (microfacet.rs)
// ------------------------------------------------------------------------------------------------

inline float ggx_d(float cos_nh, float a2) {
    float c2 = cos_nh * cos_nh;
    float d = c2 * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI_F * d * d, 1e-30f);
}
inline float ggx_lambda(float c, float a2) {
    float c2 = max(c * c, 1e-12f);
    float tan2 = max((1.0f - c2) / c2, 0.0f);
    return 0.5f * (sqrt(1.0f + a2 * tan2) - 1.0f);
}
inline float2 fresnel_dielectric(float cos_i, float eta) {
    float ci = clamp(cos_i, 0.0f, 1.0f);
    float sin_t2 = (1.0f - ci * ci) / (eta * eta);
    if (sin_t2 >= 1.0f) return float2(1.0f, 0.0f);
    float ct = sqrt(1.0f - sin_t2);
    float rs = (ci - eta * ct) / (ci + eta * ct);
    float rp = (eta * ci - ct) / (eta * ci + ct);
    return float2(0.5f * (rs * rs + rp * rp), ct);
}
inline float f0_from_ior(float ior) { float r = (ior - 1.0f) / (ior + 1.0f); return r * r; }
inline float fresnel_dielectric_fss(float eta) {
    if (eta < 1.0f) return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
    return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}
inline float3 sample_vndf(float3 wi, float alpha, float u1, float u2) {
    float3 v = float3(alpha * wi.x, alpha * wi.y, wi.z);
    v /= max(length(v), 1e-12f);
    float phi = TAU_F * u1;
    float z = (1.0f - u2) * (1.0f + v.z) - v.z;
    float st = sqrt(max(1.0f - z * z, 0.0f));
    float3 h = float3(st * cos(phi) + v.x, st * sin(phi) + v.y, z + v.z);
    float3 m = float3(alpha * h.x, alpha * h.y, max(h.z, 1e-7f));
    return m / length(m);
}
inline void lerp_idx(float x, thread uint &i0, thread uint &i1, thread float &t) {
    float xx = clamp(x, 0.0f, 1.0f) * float(TAB_RES - 1);
    i0 = min(uint(xx), TAB_RES - 1);
    i1 = min(i0 + 1, TAB_RES - 1);
    t = xx - float(i0);
}
inline float2 tab_e(device const float *tab, float alpha, float mu) {
    uint r0, r1, y0, y1; float tr, ty;
    lerp_idx(sqrt(max(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y0, y1, ty);
    float a = tab[r0 * TAB_RES + y0] * (1.0f - ty) + tab[r0 * TAB_RES + y1] * ty;
    float b = tab[r1 * TAB_RES + y0] * (1.0f - ty) + tab[r1 * TAB_RES + y1] * ty;
    float e = a * (1.0f - tr) + b * tr;
    device const float *ea = tab + TAB_RES * TAB_RES;
    float eav = ea[r0] * (1.0f - tr) + ea[r1] * tr;
    return float2(e, eav);
}
inline float tab_s_ior(device const float *tab, float alpha, float mu, float ior) {
    device const float *s = tab + TAB_RES * TAB_RES + TAB_RES;
    uint r[2], y[2], z[2]; float tr, ty, tz;
    lerp_idx(sqrt(max(alpha, 0.0f)), r[0], r[1], tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y[0], y[1], ty);
    lerp_idx(sqrt(fabs((ior - 1.0f) / (ior + 1.0f))), z[0], z[1], tz);
    float wr[2] = {1.0f - tr, tr}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
    float acc = 0.0f;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
                acc += s[(r[a] * TAB_RES + y[b]) * TAB_RES + z[c]] * wr[a] * wy[b] * wz[c];
    return acc;
}
inline float3 energy_multiplier(device const float *tab, float alpha, float mu, float3 fss) {
    float2 ee = tab_e(tab, alpha, mu);
    float missing = (1.0f - ee.x) / ee.x;
    float3 out;
    for (int k = 0; k < 3; k++) {
        float f = fss[k];
        float fms = f * ee.y / max(1.0f - f * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return out;
}
inline float2 tab_glass_e(device const float *tab, float alpha, float mu, float eta) {
    const uint OFF_GE = TAB_RES * TAB_RES + TAB_RES + TAB_RES * TAB_RES * TAB_RES;
    const uint OFF_GE_INV = OFF_GE + TAB_RES * TAB_RES * TAB_RES;
    const uint OFF_GE_AVG = OFF_GE_INV + TAB_RES * TAB_RES * TAB_RES;
    const uint OFF_GE_INV_AVG = OFF_GE_AVG + TAB_RES * TAB_RES;
    device const float *tbl = eta >= 1.0f ? (tab + OFF_GE) : (tab + OFF_GE_INV);
    device const float *tavg = eta >= 1.0f ? (tab + OFF_GE_AVG) : (tab + OFF_GE_INV_AVG);
    uint r[2], y[2], z[2]; float tr, ty, tz;
    lerp_idx(sqrt(max(alpha, 0.0f)), r[0], r[1], tr);
    lerp_idx(sqrt(max(mu, 0.0f)), y[0], y[1], ty);
    lerp_idx(sqrt(fabs((eta - 1.0f) / (eta + 1.0f))), z[0], z[1], tz);
    float wr[2] = {1.0f - tr, tr}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
    float acc = 0.0f;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++)
            for (int c = 0; c < 2; c++)
                acc += tbl[(r[a] * TAB_RES + y[b]) * TAB_RES + z[c]] * wr[a] * wy[b] * wz[c];
    float eav = 0.0f;
    for (int a = 0; a < 2; a++)
        for (int c = 0; c < 2; c++)
            eav += tavg[r[a] * TAB_RES + z[c]] * wr[a] * wz[c];
    return float2(clamp(acc, 1e-3f, 1.0f), clamp(eav, 1e-3f, 1.0f));
}
inline float3 glass_energy_multiplier(device const float *tab, float alpha, float mu, float eta, float3 tint_t) {
    if (alpha <= 1e-4f) return float3(1.0f);
    float2 ee = tab_glass_e(tab, alpha, mu, eta);
    float missing = (1.0f - ee.x) / ee.x;
    float fss = fresnel_dielectric_fss(eta);
    float3 out;
    for (int k = 0; k < 3; k++) {
        float c = tint_t[k] + (1.0f - tint_t[k]) * fss;
        float fms = c * ee.y / max(1.0f - c * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------
// Principled closure
// ------------------------------------------------------------------------------------------------

#define K_DIFFUSE 0u
#define K_SPEC 1u
#define K_METAL 2u
#define K_COAT 3u
#define K_GLASS 4u
#define L_DIFFUSE 0u
#define L_GLOSSY 1u
#define L_TRANSMIT 2u
#define MAX_LOBES 5

// tint: metal F0 (Schlick base) or glass transmission tint; unused by the other lobes.
struct Lobe { uint kind; float alpha; float eta; float sw; float3 n; float3 tint; float3 weight; };
struct Closure { Lobe lobes[MAX_LOBES]; uint n; float sw_sum; float3 emission; float3 ng; };
// Denoiser-guide accumulation (Cycles: diffuse-ish lobes' albedo, specular chains pass through).
struct Aov { float3 diff_alb; float3 spec_alb; float3 nsum; float sum_w; float nonspec_w; };

inline void push_lobe(thread Closure &c, Lobe l, float3 albedo, bool want_aov, thread Aov &aov) {
    if (c.n < MAX_LOBES && l.sw > 0.0f) {
        c.lobes[c.n] = l;
        c.n += 1;
        c.sw_sum += l.sw;
        if (want_aov) {
            float rough_sq = l.kind == K_DIFFUSE ? 1.0f : l.alpha * l.alpha;
            if (rough_sq > 0.075f * 0.075f) {
                aov.diff_alb += albedo;
                aov.nonspec_w += l.sw;
            } else {
                aov.spec_alb += albedo;
            }
            aov.nsum += l.n * l.sw;
            aov.sum_w += l.sw;
        }
    }
}

inline Closure build_closure(device const MatG &m, device const float *tab, float3 base, float rough_in, float3 n, float3 ng,
                             float3 wi, bool backfacing, float blur, bool want_aov, thread Aov &aov) {
    Closure c;
    c.n = 0; c.sw_sum = 0.0f; c.emission = float3(0); c.ng = ng;
    float3 w = float3(1.0f);
    float rough = clamp(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float metallic_in = m.p1.x, ior_in = m.p1.y, trans_in = m.p1.z, coat_in = m.p1.w;

    float coat_w = max(coat_in, 0.0f);
    if (coat_w > WEIGHT_CUTOFF) {
        float3 cn = ensure_valid_specular_reflection(ng, wi, n);
        float cr = clamp(m.p2.x, 0.0f, 1.0f);
        float ca = cr * cr;
        float mu = max(dot(wi, cn), 0.0f);
        float f0 = f0_from_ior(COAT_IOR);
        float albedo = mix(f0, 1.0f, tab_s_ior(tab, ca, mu, COAT_IOR));
        float3 em = energy_multiplier(tab, ca, mu, float3(fresnel_dielectric_fss(COAT_IOR)));
        float3 cw = w * coat_w;
        Lobe l; l.kind = K_COAT; l.n = cn; l.alpha = max(ca, blur); l.eta = COAT_IOR; l.tint = float3(1);
        l.weight = cw * em; l.sw = avg3(cw) * albedo;
        push_lobe(c, l, cw * albedo, want_aov, aov);
        float a = coat_w * albedo;
        w = max(w - a * w, float3(0));
    }
    if (!is_zero(m.emis.xyz)) c.emission = m.emis.xyz * w;

    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    float mu = max(dot(wi, sn), 0.0f);
    float3 cb = clamp(base, 0.0f, 1.0f);

    float metallic = clamp(metallic_in, 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 fss = mix(cb, float3(1.0f), 1.0f / 21.0f);
        float3 em = energy_multiplier(tab, alpha0, mu, fss);
        float3 mw = w * metallic;
        float s = pow(1.0f - mu, 5.0f);
        float3 alb = mix(cb, float3(1.0f), s);
        Lobe l; l.kind = K_METAL; l.n = sn; l.alpha = max(alpha0, blur); l.eta = 1.0f; l.tint = cb;
        l.weight = mw * em; l.sw = avg3(mw) * avg3(alb);
        push_lobe(c, l, mw * alb, want_aov, aov);
        w *= (1.0f - metallic);
    }

    float ior = max(ior_in, 1e-5f);
    float trans = clamp(trans_in, 0.0f, 1.0f);
    if (trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float3 tint_t = sqrt(cb);
        float eta = backfacing ? 1.0f / ior : ior;
        float3 em = glass_energy_multiplier(tab, alpha0, mu, eta, tint_t);
        float refl = mix(f0_from_ior(ior), 1.0f, tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior)));
        float alb = refl + (1.0f - refl) * avg3(tint_t);
        Lobe l; l.kind = K_GLASS; l.n = sn; l.alpha = max(alpha0, blur); l.eta = eta; l.tint = tint_t;
        l.weight = tw * em; l.sw = avg3(tw) * alb;
        push_lobe(c, l, tw * alb, want_aov, aov);
        w *= (1.0f - trans);
    }

    if (fabs(ior - 1.0f) > 1e-6f && maxc(w) > 0.0f) {
        float f0 = f0_from_ior(ior);
        float s = tab_s_ior(tab, alpha0, mu, max(ior, 1.0f / ior));
        float albedo = mix(f0, 1.0f, s);
        float3 em = energy_multiplier(tab, alpha0, mu, float3(fresnel_dielectric_fss(ior)));
        Lobe l; l.kind = K_SPEC; l.n = sn; l.alpha = max(alpha0, blur); l.eta = ior; l.tint = float3(1);
        l.weight = w * em; l.sw = avg3(w) * albedo;
        push_lobe(c, l, w * albedo, want_aov, aov);
        w = max(w * (1.0f - albedo), float3(0));
    }

    float3 dw = max(base, float3(0)) * w;
    if (maxc(dw) > 0.0f) {
        Lobe l; l.kind = K_DIFFUSE; l.n = n; l.alpha = 1.0f; l.eta = 1.0f; l.tint = float3(1);
        l.weight = dw; l.sw = avg3(dw);
        push_lobe(c, l, dw, want_aov, aov);
    }
    return c;
}

// returns f*cos in xyz, pdf in w
inline float4 eval_lobe(thread const Lobe &l, float3 wi, float3 wo, bool geo_trans) {
    float3 n = l.n;
    if (l.kind == K_DIFFUSE) {
        if (geo_trans) return float4(0);
        float c = dot(n, wo);
        if (c <= 0.0f) return float4(0);
        return float4(l.weight * (c * INV_PI_F), c * INV_PI_F);
    }
    if (l.kind != K_GLASS) {
        if (geo_trans) return float4(0);
        float cni = dot(n, wi), cno = dot(n, wo);
        if (cni <= 0.0f || cno <= 0.0f) return float4(0);
        float3 h = safe_normalize(wi + wo);
        float chi = max(dot(h, wi), 0.0f);
        float3 f;
        if (l.kind == K_METAL) {
            float s = pow(1.0f - chi, 5.0f);
            f = mix(l.tint, float3(1.0f), s);
        } else {
            f = float3(fresnel_dielectric(chi, l.eta).x);
        }
        float a2 = max(l.alpha * l.alpha, 1e-12f);
        float d = ggx_d(dot(n, h), a2);
        float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
        float common = d / cni * 0.25f;
        float pdf = common / (1.0f + li);
        float g = common / (1.0f + li + lo);
        return float4(l.weight * f * g, pdf);
    }
    float cni = dot(n, wi);
    if (cni <= 0.0f) return float4(0);
    float cno = dot(n, wo);
    bool is_trans = cno < 0.0f;
    if (is_trans != geo_trans) return float4(0);
    float eta = l.eta;
    float3 hu = is_trans ? -(wo * eta + wi) : (wi + wo);
    float hl = length(hu);
    if (hl <= 1e-12f) return float4(0);
    float3 h = hu / hl;
    if (dot(h, n) < 0.0f) h = -h;
    float chi = dot(h, wi), cho = dot(h, wo);
    if (chi <= 0.0f || (is_trans && cho >= 0.0f) || (!is_trans && cho <= 0.0f)) return float4(0);
    float fr = fresnel_dielectric(chi, eta).x;
    float3 refl = float3(fr);
    float3 tr = l.tint * (1.0f - fr);
    float pr = avg3(refl) / max(avg3(refl) + avg3(tr), 1e-12f);
    float a2 = max(l.alpha * l.alpha, 1e-12f);
    float d = ggx_d(dot(n, h), a2);
    float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
    float common = d / cni * (is_trans ? (eta / hl) * (eta / hl) * fabs(chi * cho) : 0.25f);
    float lobe_pdf = is_trans ? 1.0f - pr : pr;
    float pdf = common * lobe_pdf / (1.0f + li);
    float g = common / (1.0f + li + lo);
    return float4(l.weight * (is_trans ? tr : refl) * g, pdf);
}

inline float4 eval_closure(thread const Closure &c, float3 wi, float3 wo) {
    bool geo_trans = dot(c.ng, wo) < 0.0f;
    float3 f = float3(0);
    float pdf = 0.0f;
    for (uint i = 0; i < c.n; i++) {
        float4 r = eval_lobe(c.lobes[i], wi, wo, geo_trans);
        f += r.xyz;
        pdf += c.lobes[i].sw * r.w;
    }
    return float4(f, c.sw_sum > 0.0f ? pdf / c.sw_sum : 0.0f);
}

inline bool sample_closure(thread const Closure &c, float3 wi, float4 u, thread float3 &wo, thread float3 &f, thread float &pdf, thread uint &label) {
    if (c.n == 0 || c.sw_sum <= 0.0f) return false;
    float target = u.x * c.sw_sum;
    float acc = 0.0f;
    uint li = c.n - 1;
    for (uint i = 0; i < c.n; i++) {
        acc += c.lobes[i].sw;
        if (target < acc) { li = i; break; }
    }
    Lobe l = c.lobes[li];
    float3 t, b;
    make_frame(l.n, t, b);
    if (l.kind == K_DIFFUSE) {
        wo = to_world(sample_cos_hemisphere(u.y, u.z), t, b, l.n);
        label = L_DIFFUSE;
    } else {
        float3 wil = to_local(wi, t, b, l.n);
        if (wil.z <= 0.0f) return false;
        float3 hl = sample_vndf(wil, max(l.alpha, 1e-4f), u.y, u.z);
        float3 h = to_world(hl, t, b, l.n);
        float chi = dot(wi, h);
        if (chi <= 0.0f) return false;
        if (l.kind == K_GLASS) {
            float2 fc = fresnel_dielectric(chi, l.eta);
            float refl = fc.x;
            float tr = avg3(l.tint * (1.0f - fc.x));
            float pr = refl / max(refl + tr, 1e-12f);
            if (u.w < pr) {
                wo = h * (2.0f * chi) - wi;
                label = L_GLOSSY;
            } else {
                float inv = 1.0f / l.eta;
                wo = safe_normalize(h * (chi * inv - fc.y) - wi * inv);
                label = L_TRANSMIT;
            }
        } else {
            wo = h * (2.0f * chi) - wi;
            label = L_GLOSSY;
        }
    }
    bool gtrans = dot(c.ng, wo) < 0.0f;
    if ((label == L_TRANSMIT) != gtrans) return false;
    float4 e = eval_closure(c, wi, wo);
    if (!(e.w > 0.0f) || is_zero(e.xyz)) return false;
    f = e.xyz;
    pdf = e.w;
    return true;
}

// ------------------------------------------------------------------------------------------------
// World map (envmap.rs)
// ------------------------------------------------------------------------------------------------

inline float2 dir_to_uv(float3 d) {
    float len = max(length(d), 1e-12f);
    float u = 0.5f - atan2(d.y, d.x) / TAU_F;
    float v = 1.0f - acos(clamp(d.z / len, -1.0f, 1.0f)) / PI_F;
    return float2(u - floor(u), v);
}
inline float3 uv_to_dir(float u, float v) {
    float phi = (0.5f - u) * TAU_F;
    float theta = (1.0f - v) * PI_F;
    float st = sin(theta);
    return float3(st * cos(phi), st * sin(phi), cos(theta));
}
inline bool env_black(thread const Ctx &c) { return c.P->env_strength <= 0.0f || c.P->env_total <= 0.0f; }
inline float3 env_texel(thread const Ctx &c, int i, int j) {
    int w = int(c.P->env_w), h = int(c.P->env_h);
    int ii = ((i % w) + w) % w;
    int jj = clamp(j, 0, h - 1);
    return c.env_px[jj * w + ii].xyz;
}
inline float3 env_eval(thread const Ctx &c, float3 d) {
    if (c.P->env_solid != 0u) return c.P->env_solid_color.xyz * c.P->env_strength;
    float2 uv = dir_to_uv(d);
    float x = uv.x * float(c.P->env_w) - 0.5f;
    float y = (1.0f - uv.y) * float(c.P->env_h) - 0.5f;
    float x0 = floor(x), y0 = floor(y);
    float fx = x - x0, fy = y - y0;
    int i0 = int(x0), j0 = int(y0);
    float3 a = env_texel(c, i0, j0), b = env_texel(c, i0 + 1, j0), cc = env_texel(c, i0, j0 + 1), e = env_texel(c, i0 + 1, j0 + 1);
    float3 top = a + (b - a) * fx;
    float3 bot = cc + (e - cc) * fx;
    return (top + (bot - top) * fy) * c.P->env_strength;
}
inline uint find_cdf(device const float *cdf, uint n, float u) {
    // largest i with cdf[i] <= u within [0, n-1]; cdf has n+1 entries
    uint lo = 0, hi = n;
    while (lo + 1 < hi) {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] <= u) lo = mid; else hi = mid;
    }
    return min(lo, n > 0 ? n - 1 : 0u);
}
inline float env_pdf_texel(thread const Ctx &c, uint i, uint j) {
    uint w = c.P->env_w, h = c.P->env_h;
    float theta = (float(j) + 0.5f) / float(h) * PI_F;
    float st = sin(theta);
    if (st <= 0.0f || c.P->env_total <= 0.0f) return 0.0f;
    float3 px = c.env_px[j * w + i].xyz;
    float lum = max(0.2126f * px.x + 0.7152f * px.y + 0.0722f * px.z, 0.0f) + 1e-6f;
    float p_uv = lum * st / c.P->env_total * float(w * h);
    return p_uv / (2.0f * PI_F * PI_F * st);
}
inline float env_pdf(thread const Ctx &c, float3 d) {
    if (env_black(c)) return 0.0f;
    if (c.P->env_solid != 0u) return 1.0f / (4.0f * PI_F);
    float2 uv = dir_to_uv(d);
    uint i = min(uint(uv.x * float(c.P->env_w)), c.P->env_w - 1);
    uint j = min(uint((1.0f - uv.y) * float(c.P->env_h)), c.P->env_h - 1);
    return env_pdf_texel(c, i, j);
}
inline bool env_sample(thread const Ctx &c, float u1, float u2, thread float3 &d, thread float3 &le, thread float &pdf) {
    if (env_black(c)) return false;
    if (c.P->env_solid != 0u) {
        float z = 1.0f - 2.0f * u1;
        float r = sqrt(max(1.0f - z * z, 0.0f));
        float phi = TAU_F * u2;
        d = float3(r * cos(phi), r * sin(phi), z);
        le = env_eval(c, d);
        pdf = 1.0f / (4.0f * PI_F);
        return true;
    }
    uint w = c.P->env_w, h = c.P->env_h;
    uint j = find_cdf(c.env_marg, h, u1);
    device const float *row = c.env_cond + j * (w + 1);
    uint i = find_cdf(row, w, u2);
    float dm = c.env_marg[j + 1] - c.env_marg[j];
    float fy = dm > 0.0f ? clamp((u1 - c.env_marg[j]) / dm, 0.0f, 1.0f) : 0.5f;
    float dc = row[i + 1] - row[i];
    float fx = dc > 0.0f ? clamp((u2 - row[i]) / dc, 0.0f, 1.0f) : 0.5f;
    float u = (float(i) + fx) / float(w);
    float v = 1.0f - (float(j) + fy) / float(h);
    d = uv_to_dir(u, v);
    pdf = env_pdf_texel(c, i, j);
    if (pdf <= 0.0f) return false;
    le = env_eval(c, d);
    return true;
}

// ------------------------------------------------------------------------------------------------
// Lights
// ------------------------------------------------------------------------------------------------

inline float rect_sample(float3 p, float3 cc, float3 axu, float lu, float3 axv, float lv, bool has_rand, float r1, float r2, thread float3 &out) {
    float3 corner = cc - axu * (lu * 0.5f) - axv * (lv * 0.5f);
    float3 x = axu, y = axv;
    float3 z = cross(x, y);
    float3 dir = corner - p;
    float z0 = dot(dir, z);
    if (z0 > 0.0f) { z = -z; z0 = -z0; }
    float x0 = dot(dir, x), y0 = dot(dir, y);
    float x1 = x0 + lu, y1 = y0 + lv;
    float diff[4] = {x0 - x1, y1 - y0, x1 - x0, y0 - y1};
    float base[4] = {y0, x1, y1, x0};
    float nz[4];
    for (int k = 0; k < 4; k++) {
        float v = base[k] * diff[k];
        nz[k] = v / max(sqrt(z0 * z0 * diff[k] * diff[k] + v * v), 1e-30f);
    }
    float g0 = acos(clamp(-nz[0] * nz[1], -1.0f, 1.0f));
    float g1 = acos(clamp(-nz[1] * nz[2], -1.0f, 1.0f));
    float g2 = acos(clamp(-nz[2] * nz[3], -1.0f, 1.0f));
    float g3 = acos(clamp(-nz[3] * nz[0], -1.0f, 1.0f));
    float b0 = nz[0], b1 = nz[2];
    float b0sq = b0 * b0;
    float k = TAU_F - g2 - g3;
    float s = g0 + g1 - k;
    out = cc;
    if (!(s > 1e-9f)) return 0.0f;
    if (has_rand) {
        float au = r1 * s + k;
        float fu = (cos(au) * b0 - b1) / sin(au);
        float cu = 1.0f / sqrt(fu * fu + b0sq) * (fu > 0.0f ? 1.0f : -1.0f);
        cu = clamp(cu, -1.0f, 1.0f);
        float xu = -(cu * z0) / max(sqrt(1.0f - cu * cu), 1e-7f);
        xu = clamp(xu, x0, x1);
        float z0sq = z0 * z0;
        float dd = sqrt(xu * xu + z0sq);
        float h0 = y0 / sqrt(dd * dd + y0 * y0);
        float h1 = y1 / sqrt(dd * dd + y1 * y1);
        float hv = h0 + r2 * (h1 - h0);
        float hv2 = hv * hv;
        float yv = hv2 < 1.0f - 1e-6f ? (hv * dd) / sqrt(1.0f - hv2) : y1;
        out = p + x * xu + y * yv + z * z0;
    }
    return 1.0f / s;
}
inline bool rect_intersect(float3 o, float3 d, float3 cc, float3 u, float3 v, float lu, float lv, float3 n, thread float &t) {
    float dn = dot(d, n);
    if (dn >= 0.0f) return false;
    t = dot(cc - o, n) / dn;
    if (!(t > 0.0f)) return false;
    float3 q = o + d * t - cc;
    return fabs(dot(q, u)) <= lu * 0.5f && fabs(dot(q, v)) <= lv * 0.5f;
}

struct LightSample { float3 dir; float dist; float3 le; float pdf; bool mis; };

inline bool sample_light(thread const Ctx &c, float3 p, float4 u, thread LightSample &out) {
    uint n = c.P->n_sel;
    if (n == 0) return false;
    uint idx = find_cdf(c.sel_cdf, n, u.x);
    float psel = c.sel_pdf[idx];
    if (psel <= 0.0f) return false;
    if (int(idx) == c.P->env_entry) {
        float3 d, le; float pdf;
        if (!env_sample(c, u.y, u.z, d, le, pdf)) return false;
        out.dir = d; out.dist = INFINITY; out.le = le; out.pdf = pdf * psel; out.mis = true;
        return true;
    }
    if (int(idx) == c.P->mesh_entry) {
        uint mi = find_cdf(c.mesh_cdf, c.P->n_mesh, u.w);
        MeshL ml = c.meshl[mi];
        float pm = c.mesh_cdf[mi + 1] - c.mesh_cdf[mi];
        TriV tv = c.triv[ml.tri];
        float a = u.y, b = u.z;
        if (a + b > 1.0f) { a = 1.0f - a; b = 1.0f - b; }
        float3 q = tv.v0.xyz + tv.e1.xyz * a + tv.e2.xyz * b;
        float3 to = q - p;
        float d2 = dot(to, to);
        if (d2 <= 1e-12f) return false;
        float dist = sqrt(d2);
        float3 dir = to / dist;
        float cos_l = fabs(dot(c.tris[ml.tri].gn.xyz, dir));
        if (cos_l <= 1e-6f) return false;
        out.dir = dir; out.dist = dist; out.le = ml.le.xyz; out.pdf = psel * pm / ml.area * d2 / cos_l; out.mis = true;
        return true;
    }
    LightG l = c.lights[idx];
    if (l.kind == 0u) {
        float3 cc = l.a.xyz, au = l.b.xyz, av = l.c.xyz, ln = l.d.xyz;
        float lu = l.a.w, lv = l.b.w;
        if (dot(p - cc, ln) <= 0.0f) return false;
        float3 q;
        float pdf = rect_sample(p, cc, au, lu, av, lv, true, u.y, u.z, q);
        if (pdf <= 0.0f) return false;
        float3 to = q - p;
        float dist = length(to);
        if (dist <= 1e-7f) return false;
        out.dir = to / dist; out.dist = dist; out.le = l.le.xyz; out.pdf = pdf * psel; out.mis = true;
        return true;
    }
    if (l.kind == 1u) {
        float3 lp = l.a.xyz;
        float r = l.a.w;
        float3 q = lp;
        float3 lightn = safe_normalize(p - lp);
        float pdf_area_fac = 1.0f;
        if (r > 0.0f) {
            float3 t, b;
            make_frame(lightn, t, b);
            float2 dd = sample_disk(u.y, u.z);
            q = q + t * (dd.x * r) + b * (dd.y * r);
            pdf_area_fac = 1.0f / (PI_F * r * r);
        }
        float3 to = q - p;
        float d2 = dot(to, to);
        if (d2 <= 1e-12f) return false;
        float dist = sqrt(d2);
        float3 dir = to / dist;
        float3 le = l.le.xyz;
        if (l.has_spot != 0u) {
            float cs = dot(-dir, l.b.xyz);
            float cos_half = l.b.w, smooth = l.c.x;
            float att;
            if (smooth > 0.0f) {
                float t = clamp((cs - cos_half) / smooth, 0.0f, 1.0f);
                att = t * t * (3.0f - 2.0f * t);
            } else {
                att = cs > cos_half ? 1.0f : 0.0f;
            }
            if (att <= 0.0f) return false;
            le *= att;
        }
        float pdf = r > 0.0f ? pdf_area_fac * d2 / max(fabs(dot(lightn, -dir)), 1e-6f) : d2;
        out.dir = dir; out.dist = dist; out.le = le; out.pdf = pdf * psel; out.mis = false;
        return true;
    }
    // sun
    float3 sd = l.a.xyz;
    float cos_half = l.a.w;
    float3 dir = sd;
    if (cos_half < 0.999999f) {
        float z = mix(1.0f, cos_half, u.y);
        float r = sqrt(max(1.0f - z * z, 0.0f));
        float phi = TAU_F * u.z;
        dir = safe_normalize(to_world(float3(r * cos(phi), r * sin(phi), z), l.b.xyz, l.c.xyz, sd));
    }
    out.dir = dir; out.dist = INFINITY; out.le = l.le.xyz; out.pdf = psel; out.mis = false;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Ray queries
// ------------------------------------------------------------------------------------------------

// Two acceleration structures: `accel` holds opaque triangles, `taccel` the alpha-transparent ones (only
// valid when has_transparent). prim_to_tri = [opaque ids..., transparent ids...].
struct Accels { primitive_acceleration_structure opaque; primitive_acceleration_structure transp; };

struct HitG { bool hit; float t; float u; float v; uint tri; };

inline HitG closest_hit(thread const Accels &A, thread const Ctx &c, float3 o, float3 d, uint skip_tri) {
    HitG out;
    out.hit = false;
    float tmax = INFINITY;
    if (skip_tri == 0xffffffffu) {
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        if (c.P->n_opaque > 0u) {
            auto h = it.intersect(ray(o, d, 0.0f, tmax), A.opaque);
            if (h.type == intersection_type::triangle) {
                out.hit = true; out.t = h.distance; tmax = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[h.primitive_id];
            }
        }
        if (c.P->has_transparent != 0u) {
            auto h = it.intersect(ray(o, d, 0.0f, tmax), A.transp);
            if (h.type == intersection_type::triangle && h.distance < tmax) {
                out.hit = true; out.t = h.distance;
                out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
                out.tri = c.prim_to_tri[c.P->n_opaque + h.primitive_id];
            }
        }
        return out;
    }
    // After a transparent pass-through, trace from exact `o` skipping `skip_tri` so thin gaps (e.g. 10um)
    // between glass and a floor behind it are never teleported across by an origin offset.
    if (c.P->n_opaque > 0u) {
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        auto h = it.intersect(ray(o, d, 1e-7f, tmax), A.opaque);
        if (h.type == intersection_type::triangle) {
            out.hit = true; out.t = h.distance; tmax = h.distance;
            out.u = h.triangle_barycentric_coord.x; out.v = h.triangle_barycentric_coord.y;
            out.tri = c.prim_to_tri[h.primitive_id];
        }
    }
    if (c.P->has_transparent != 0u) {
        intersection_params ip;
        ip.assume_geometry_type(geometry_type::triangle);
        intersection_query<triangle_data> q;
        q.reset(ray(o, d, 0.0f, tmax), A.transp, ip);
        while (q.next()) {
            if (q.get_candidate_intersection_type() == intersection_type::triangle) {
                uint tri = c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()];
                if (tri != skip_tri && q.get_candidate_triangle_distance() > 1e-7f) {
                    q.commit_triangle_intersection();
                }
            }
        }
        if (q.get_committed_intersection_type() == intersection_type::triangle && q.get_committed_distance() < tmax) {
            out.hit = true; out.t = q.get_committed_distance();
            out.u = q.get_committed_triangle_barycentric_coord().x;
            out.v = q.get_committed_triangle_barycentric_coord().y;
            out.tri = c.prim_to_tri[c.P->n_opaque + q.get_committed_primitive_id()];
        }
    }
    return out;
}

// Only alpha transparency lets light through (glass blocks shadow rays, like Cycles).
// Opaque blockers use `so` (offset from surface); transparent surfaces trace from `p - d*1e-6` skipping
// `skip_tri` so coplanar glass resting on opaque geometry still attenuates shadows cleanly.
inline float shadow_tr(thread const Accels &A, thread const Ctx &c, float3 p, float3 so, float3 d, float tmax, uint skip_tri) {
    if (c.P->n_opaque > 0u) {
        ray r(so, d, 0.0f, tmax);
        intersector<triangle_data> it;
        it.assume_geometry_type(geometry_type::triangle);
        it.force_opacity(forced_opacity::opaque);
        it.accept_any_intersection(true);
        if (it.intersect(r, A.opaque).type == intersection_type::triangle) return 0.0f;
    }
    if (c.P->has_transparent == 0u) return 1.0f;
    float eps = 1e-6f;
    ray rt(p - d * eps, d, 0.0f, isfinite(tmax) ? tmax + eps : INFINITY);
    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    ip.accept_any_intersection(true);
    intersection_query<triangle_data> q;
    q.reset(rt, A.transp, ip);
    float trans = 1.0f;
    uint crossings = 0;
    while (q.next()) {
        if (q.get_candidate_intersection_type() == intersection_type::triangle) {
            uint tri = c.prim_to_tri[c.P->n_opaque + q.get_candidate_primitive_id()];
            if (tri == skip_tri) continue;
            float pass = c.mats[c.tris[tri].mat].p2.y;
            trans *= pass;
            crossings += 1;
            if (pass <= 0.0f || crossings > MAX_TRANSPARENT || trans < 1e-4f) {
                q.abort();
                return 0.0f;
            }
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) return 0.0f;
    return trans;
}

inline void add_clamped(thread float3 &L, float3 cc, int bounce_for_clamp) {
    if (!(isfinite(cc.x) && isfinite(cc.y) && isfinite(cc.z))) return;
    if (bounce_for_clamp > 0) {
        float s = fabs(cc.x) + fabs(cc.y) + fabs(cc.z);
        if (s > CLAMP_INDIRECT) cc *= CLAMP_INDIRECT / s;
    }
    L += cc;
}

inline float3 xform_point(thread const Ctx &c, uint obj, float3 p) {
    float4 r0 = c.objinv[obj * 3], r1 = c.objinv[obj * 3 + 1], r2 = c.objinv[obj * 3 + 2];
    return float3(r0.x * p.x + r0.y * p.y + r0.z * p.z + r0.w,
                  r1.x * p.x + r1.y * p.y + r1.z * p.z + r1.w,
                  r2.x * p.x + r2.y * p.y + r2.z * p.z + r2.w);
}
inline float3 xform_dir(thread const Ctx &c, uint obj, float3 v) {
    float4 r0 = c.objinv[obj * 3], r1 = c.objinv[obj * 3 + 1], r2 = c.objinv[obj * 3 + 2];
    return float3(r0.x * v.x + r0.y * v.y + r0.z * v.z, r1.x * v.x + r1.y * v.y + r1.z * v.z, r2.x * v.x + r2.y * v.y + r2.z * v.z);
}

// Per-lane path state; path_step advances one segment (exactly the CPU tracer's loop body).
struct PathState {
    float3 o, d, tp, L, albedo, normal, aov_tp;
    float mis_pdf, min_ray_pdf, path_len;
    uint bounce, n_diff, n_gloss, n_trans, n_transp, n_vol, guard, skip_tri;
    bool camera_ray, terminate_next, aov_open;
};

inline void path_init(thread PathState &st, float3 o, float3 d) {
    st.o = o; st.d = d;
    st.tp = float3(1); st.L = float3(0); st.albedo = float3(0); st.normal = float3(0); st.aov_tp = float3(1);
    st.mis_pdf = 0.0f; st.min_ray_pdf = FLT_MAX; st.path_len = 0.0f;
    st.bounce = 0; st.n_diff = 0; st.n_gloss = 0; st.n_trans = 0; st.n_transp = 0; st.n_vol = 0; st.guard = 0;
    st.skip_tri = 0xffffffffu;
    st.camera_ray = true; st.terminate_next = false; st.aov_open = true;
}

// Returns false once the path has terminated (its result is in st.L / st.albedo / st.normal).
inline bool path_step(thread const Accels &accel, thread const Ctx &c, thread PathState &st, thread Sampler &s) {
    if (st.guard >= 64) return false;
    st.guard += 1;
    constant Params &P = *c.P;
    float3 o = st.o, d = st.d;
    {
        HitG h = closest_hit(accel, c, o, d, st.skip_tri);
        st.skip_tri = 0xffffffffu;
        float t_geo = h.hit ? h.t : INFINITY;

        float3 sigma_t = P.fog_color_density.xyz * P.fog_color_density.w;
        bool has_vol = maxc(sigma_t) > 1e-6f;
        float t_vol = INFINITY;
        if (has_vol) {
            uint ch = min(uint(next1(s) * 3.0f), 2u);
            float sc = sigma_t[ch];
            if (sc > 1e-6f) t_vol = -log(max(1.0f - next1(s), 1e-7f)) / sc;
        }
        float t_limit = min(t_geo, t_vol);

        if (!st.camera_ray) {
            for (uint li = 0; li < P.n_lights; li++) {
                LightG l = c.lights[li];
                if (l.kind != 0u) continue;
                float t;
                if (rect_intersect(o, d, l.a.xyz, l.b.xyz, l.c.xyz, l.a.w, l.b.w, l.d.xyz, t) && t < t_limit) {
                    float3 dummy;
                    float pdf_sa = rect_sample(o, l.a.xyz, l.b.xyz, l.a.w, l.c.xyz, l.b.w, false, 0.0f, 0.0f, dummy);
                    float lp = pdf_sa * c.sel_pdf[li];
                    float w = st.mis_pdf > 0.0f ? power_heuristic(st.mis_pdf, lp) : 1.0f;
                    float3 clt = st.tp * l.le.xyz * w;
                    if (has_vol) {
                        float3 tr = exp(-sigma_t * t);
                        clt *= tr / max(avg3(tr), 1e-8f);
                    }
                    add_clamped(st.L, clt, int(st.bounce) - 1);
                }
            }
        }

        if (has_vol && t_vol < t_geo) {
            float3 pv = o + d * t_vol;
            st.path_len += t_vol;
            float3 tr = exp(-sigma_t * t_vol);
            float3 st_tr = sigma_t * tr;
            float pdf_t = avg3(st_tr);
            if (pdf_t <= 1e-12f) return false;
            st.tp *= st_tr / pdf_t;
            if (st.terminate_next) return false;
            if (st.bounce > 1) {
                float prob = min(sqrt(maxc(st.tp)), 1.0f);
                if (prob <= 0.0f) return false;
                if (prob < 1.0f) {
                    if (next1(s) >= prob) return false;
                    st.tp *= 1.0f / prob;
                }
            }
            float4 u_light = next4(s, c.sobol);
            float4 u_phase = next4(s, c.sobol);
            LightSample ls;
            if (sample_light(c, pv, u_light, ls)) {
                if (ls.pdf > 0.0f && isfinite(ls.dist) && !is_zero(ls.le)) {
                    float3 tr_med = exp(-sigma_t * ls.dist);
                    if (maxc(tr_med) > 1e-6f) {
                        float tmax = ls.dist * (1.0f - 1e-4f);
                        float vis = shadow_tr(accel, c, pv, pv, ls.dir, tmax, 0xffffffffu);
                        if (vis > 0.0f) {
                            float ph = hg_phase(dot(d, ls.dir), P.fog_anisotropy);
                            float w = ls.mis ? power_heuristic(ls.pdf, ph) : 1.0f;
                            add_clamped(st.L, st.tp * tr_med * ls.le * (ph * vis * w / ls.pdf), int(st.bounce));
                        }
                    }
                }
            }
            if (st.n_vol >= MAX_VOLUME || st.bounce >= P.max_bounce) return false;
            float pdf;
            float3 wo = sample_hg(d, P.fog_anisotropy, u_phase.x, u_phase.y, pdf);
            st.n_vol += 1;
            st.bounce += 1;
            if (st.bounce > P.max_bounce) st.terminate_next = true;
            st.mis_pdf = pdf;
            st.min_ray_pdf = min(st.min_ray_pdf, pdf);
            st.camera_ray = false;
            st.o = pv;
            st.d = wo;
            return true;
        }
        if (has_vol && isfinite(t_geo)) {
            float3 tr = exp(-sigma_t * t_geo);
            float pm = avg3(tr);
            if (pm <= 1e-12f) return false;
            st.tp *= tr / pm;
        }

        if (!h.hit) {
            float3 le = env_eval(c, d);
            float w = 1.0f;
            if (!st.camera_ray && st.mis_pdf > 0.0f && P.env_entry >= 0) {
                w = power_heuristic(st.mis_pdf, env_pdf(c, d) * c.sel_pdf[P.env_entry]);
            }
            add_clamped(st.L, st.tp * le * w, int(st.bounce) - 1);
            if (st.aov_open) st.albedo = st.aov_tp * min(le, float3(1.0f));
            return false;
        }

        TriG tri = c.tris[h.tri];
        device const MatG &m = c.mats[tri.mat];
        float3 p = o + d * h.t;
        st.path_len += h.t;
        float3 wi = -d;
        float3 gn = tri.gn.xyz;
        bool backfacing = dot(gn, wi) < 0.0f;
        float3 ng = backfacing ? -gn : gn;
        float wgt = 1.0f - h.u - h.v;
        float3 nraw = wgt * tri.n0.xyz + h.u * tri.n1.xyz + h.v * tri.n2.xyz;
        float nl = length(nraw);
        float3 n = nl > 1e-7f ? nraw / nl : gn;

        float transparency = m.p2.y;
        if (transparency > 0.0f) {
            float ua = next1(s);
            if (ua < transparency) {
                st.n_transp += 1;
                if (st.n_transp >= MAX_TRANSPARENT) return false;
                st.o = p;
                st.skip_tri = h.tri;
                return true;
            }
        }

        float3 base = m.base.xyz;
        float rough = m.base.w;
        if (m.proc != 0u) {
            float3 co = xform_point(c, tri.obj, p);
            float hc = eval_height(m, co);
            graph_from_fac(m, hc, base, rough);
            if ((m.flags & 1u) != 0u && st.min_ray_pdf >= 1.0f) {
                float strength = m.p2.z, distance = m.p2.w;
                float eps = max(0.1f * st.path_len * P.pixel_spread, 1e-5f);
                float3 tt, bb;
                make_frame(n, tt, bb);
                float hx = eval_height(m, co + xform_dir(c, tri.obj, tt * eps));
                float hy = eval_height(m, co + xform_dir(c, tri.obj, bb * eps));
                float3 grad = tt * ((hx - hc) / eps) + bb * ((hy - hc) / eps);
                float3 nb = safe_normalize(n - grad * distance);
                n = safe_normalize(nb * strength + n * (1.0f - strength));
            }
        }
        if (backfacing) n = -n;

        float blur_pdf = FILTER_GLOSSY * st.min_ray_pdf;
        float blur = blur_pdf < 1.0f ? sqrt(1.0f - blur_pdf) * 0.5f : 0.0f;

        Aov aov;
        aov.diff_alb = float3(0); aov.spec_alb = float3(0); aov.nsum = float3(0); aov.sum_w = 0.0f; aov.nonspec_w = 0.0f;
        Closure cl = build_closure(m, c.tab, base, rough, n, ng, wi, backfacing, blur, st.aov_open, aov);

        if (!is_zero(cl.emission)) {
            float w = 1.0f;
            if (!st.camera_ray && st.mis_pdf > 0.0f && P.mesh_entry >= 0) {
                uint mli = c.tri_to_mesh[h.tri];
                if (mli != 0xffffffffu) {
                    MeshL ml = c.meshl[mli];
                    float pm = c.mesh_cdf[mli + 1] - c.mesh_cdf[mli];
                    float cos_l = max(fabs(dot(gn, d)), 1e-6f);
                    float lp = c.sel_pdf[P.mesh_entry] * pm / ml.area * h.t * h.t / cos_l;
                    w = power_heuristic(st.mis_pdf, lp);
                }
            }
            add_clamped(st.L, st.tp * cl.emission * w, int(st.bounce) - 1);
        }

        if (st.aov_open) {
            if (aov.sum_w == 0.0f || aov.nonspec_w * 4.0f > aov.sum_w) {
                st.albedo = st.aov_tp * aov.diff_alb;
                st.normal = safe_normalize(dot(aov.nsum, aov.nsum) > 0.0f ? aov.nsum : n);
                st.aov_open = false;
            } else {
                st.aov_tp *= aov.spec_alb;
            }
        }

        if (st.terminate_next) return false;

        if (st.bounce > 1) {
            float prob = min(sqrt(maxc(st.tp)), 1.0f);
            if (prob <= 0.0f) return false;
            if (prob < 1.0f) {
                if (next1(s) >= prob) return false;
                st.tp *= 1.0f / prob;
            }
        }

        if (cl.n == 0) return false;

        float4 u_light = next4(s, c.sobol);
        float4 u_bsdf = next4(s, c.sobol);

        LightSample ls;
        if (sample_light(c, p, u_light, ls)) {
            if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                float4 fe = eval_closure(cl, wi, ls.dir);
                if (!is_zero(fe.xyz)) {
                    float3 so = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                    float tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : INFINITY;
                    float3 tr_med = has_vol ? (isfinite(ls.dist) ? exp(-sigma_t * ls.dist) : float3(0.0f)) : float3(1.0f);
                    if (maxc(tr_med) > 1e-6f) {
                        float vis = shadow_tr(accel, c, p, so, ls.dir, tmax, h.tri);
                        if (vis > 0.0f) {
                            float w = ls.mis ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                            add_clamped(st.L, st.tp * tr_med * fe.xyz * ls.le * (vis * w / ls.pdf), int(st.bounce));
                        }
                    }
                }
            }
        }

        float3 wo, f; float pdf; uint label;
        if (!sample_closure(cl, wi, u_bsdf, wo, f, pdf, label)) return false;
        st.tp *= f * (1.0f / pdf);
        if (maxc(st.tp) <= 0.0f || !isfinite(st.tp.x)) return false;
        st.bounce += 1;
        if (st.bounce > P.max_bounce) st.terminate_next = true;
        if (label == L_DIFFUSE) { st.n_diff += 1; if (st.n_diff > MAX_DIFFUSE) st.terminate_next = true; }
        else if (label == L_GLOSSY) { st.n_gloss += 1; if (st.n_gloss > MAX_GLOSSY) st.terminate_next = true; }
        else { st.n_trans += 1; if (st.n_trans > MAX_TRANSMISSION) st.terminate_next = true; }
        st.mis_pdf = pdf;
        st.min_ray_pdf = min(st.min_ray_pdf, pdf);
        st.camera_ray = false;
        st.o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
        st.d = wo;
    }
    return true;
}

inline float filter_offset(device const float *t, float u) {
    float x = u * 1023.0f;
    uint i = min(uint(x), 1022u);
    float f = x - float(i);
    return t[i] * (1.0f - f) + t[i + 1] * f;
}

kernel void render(primitive_acceleration_structure accel [[buffer(0)]],
                   constant Params &P [[buffer(1)]],
                   device const TriG *tris [[buffer(2)]],
                   device const TriV *triv [[buffer(3)]],
                   device const MatG *mats [[buffer(4)]],
                   device const float4 *objinv [[buffer(5)]],
                   device const LightG *lights [[buffer(6)]],
                   device const float *sel_cdf [[buffer(7)]],
                   device const float *sel_pdf [[buffer(8)]],
                   device const MeshL *meshl [[buffer(9)]],
                   device const float *mesh_cdf [[buffer(10)]],
                   device const uint *tri_to_mesh [[buffer(11)]],
                   device const float4 *env_px [[buffer(12)]],
                   device const float *env_marg [[buffer(13)]],
                   device const float *env_cond [[buffer(14)]],
                   device const float *tab [[buffer(15)]],
                   device const uint *sobol_t [[buffer(16)]],
                   device const float *ftab [[buffer(17)]],
                   device const uint *prim_to_tri [[buffer(18)]],
                   primitive_acceleration_structure taccel [[buffer(19)]],
                   device float4 *acc_c [[buffer(20)]],
                   device float4 *acc_a [[buffer(21)]],
                   device float4 *acc_n [[buffer(22)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= P.width || gid.y >= P.height) return;
    Ctx c;
    c.P = &P; c.tris = tris; c.triv = triv; c.mats = mats; c.objinv = objinv; c.lights = lights;
    c.sel_cdf = sel_cdf; c.sel_pdf = sel_pdf; c.meshl = meshl; c.mesh_cdf = mesh_cdf; c.tri_to_mesh = tri_to_mesh;
    c.env_px = env_px; c.env_marg = env_marg; c.env_cond = env_cond; c.tab = tab; c.sobol = sobol_t; c.ftab = ftab;
    c.prim_to_tri = prim_to_tri;
    Accels A;
    A.opaque = accel; A.transp = taccel;

    uint px = gid.x, py = gid.y;
    float W = float(P.width), H = float(P.height);
    float3 eye = P.eye.xyz, fwd = P.fwd.xyz, right = P.right.xyz, up = P.up.xyz;
    float3 sc = float3(0), sa = float3(0), sn = float3(0);
    // One sample at a time for the whole SIMD group: lanes start camera rays together, which keeps rays and
    // shading coherent (measured faster than regenerating finished lanes with new samples).
    for (uint k = 0; k < P.sample_count; k++) {
        Sampler s = sampler_new(px, py, P.seed, P.sample_start + k);
        float4 uc = next4(s, sobol_t);
        float fx = float(px) + 0.5f + filter_offset(ftab, uc.x);
        float fy = float(py) + 0.5f + filter_offset(ftab, uc.y);
        float sx = (2.0f * fx / W - 1.0f) * P.half_w;
        float sy = (1.0f - 2.0f * fy / H) * P.half_h;
        float3 dir = safe_normalize(fwd + right * sx + up * sy);
        float3 o = eye, d = dir;
        if (P.aperture > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * P.aperture) + up * (dd.y * P.aperture);
            float ft = P.focus / max(dot(dir, fwd), 1e-6f);
            float3 pf = eye + dir * ft;
            o = eye + lens;
            d = safe_normalize(pf - o);
        }
        PathState st;
        path_init(st, o, d);
        while (path_step(A, c, st, s)) {}
        sc += st.L; sa += st.albedo; sn += st.normal;
    }
    uint idx = py * P.width + px;
    acc_c[idx] += float4(sc, 0.0f);
    acc_a[idx] += float4(sa, 0.0f);
    acc_n[idx] += float4(sn, 0.0f);
}
