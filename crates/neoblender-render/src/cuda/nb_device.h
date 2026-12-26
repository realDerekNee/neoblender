// Device code shared by the OptiX programs (nb_pt.cu) and the wavefront CUDA kernels (nb_wf.cu): a line-by-line
// port of metal_pt.metal (itself a port of the CPU tracer in pathtracer.rs). Keep the three in sync; the Rust tests
// check the NVIDIA image against the CPU one (tests::gpu_matches_cpu).
//
// Each translation unit declares `params` (NbLaunch, constant memory) before including this file. In the OptiX
// module the feature switches (FC_HAS_*) are bound at module compile time, so unused code paths disappear.
#pragma once
#include "nb_math.h"
#include "nb_shared.h"

#define MAX_DIFFUSE 4u
#define MAX_GLOSSY 4u
#define MAX_TRANSMISSION 12u
#define MAX_TRANSPARENT 8u
#define CLAMP_INDIRECT 30.0f
#define FILTER_GLOSSY 1.0f
#define COAT_IOR 1.5f
#define WEIGHT_CUTOFF 1e-5f
#define TAB_RES 16u
#define NO_TRI 0xffffffffu
// Skip-triangle word of a ray (PBR_PARITY rounds 10-11, contact continuation): a real BSDF scatter on a
// transmissive material continues from the exact point on the triangle and excludes exactly that source triangle
// (EXACT_SURFACE_BIT; SOURCE_ALPHA_BIT: the source is in the alpha / any-hit acceleration structure). Without the
// bit the word is the alpha/null continuation's skip triangle (or NO_TRI).
#define EXACT_SURFACE_BIT 0x80000000u
#define SOURCE_ALPHA_BIT 0x40000000u
// The source is one face of a validated coincident pair: the next intersection first visits its partner at zero
// distance (round 13 ordered contact events).
#define CONTACT_SOURCE_BIT 0x20000000u
#define SURFACE_TRI_MASK 0x1fffffffu

#if defined(NB_FC_X)
// Extended wavefront kernels (captured three.js scenes: image maps, camera background, source-light replay, depth
// fog). One module for all of them, so the other switches are read at run time.
#define FC_HAS_TRANSPARENT (params.fc_transparent != 0u)
#define FC_HAS_VOLUME (params.fc_volume != 0u)
#define FC_HAS_TRANSMISSION (params.fc_transmission != 0u)
#define FC_HAS_EXT true
#elif defined(NB_FC_T) && defined(NB_FC_V) && defined(NB_FC_S)
// Wavefront kernels: one PTX module per feature combination (build.rs), so the switches are compile-time constants.
#define FC_HAS_TRANSPARENT (NB_FC_T != 0)
#define FC_HAS_VOLUME (NB_FC_V != 0)
#define FC_HAS_TRANSMISSION (NB_FC_S != 0)
#define FC_HAS_EXT false
#else
// OptiX module: the switches are launch parameters bound at module compile time (OptixModuleCompileBoundValueEntry).
#define FC_HAS_TRANSPARENT (params.fc_transparent != 0u)
#define FC_HAS_VOLUME (params.fc_volume != 0u)
#define FC_HAS_TRANSMISSION (params.fc_transmission != 0u)
#define FC_HAS_EXT (params.fc_ext != 0u)
#endif
#define FC_HAS_TEXTURE (FC_HAS_EXT && params.has_texture != 0u)
#define FC_HAS_RASTER (FC_HAS_EXT && (PP().raster_lighting[0] != 0.0f || PP().raster_lighting[1] != 0.0f || \
                                      PP().raster_lighting[2] != 0.0f || PP().raster_lighting[3] != 0.0f))

NB_INLINE const NbParams &PP() { return params.P; }
// Frame pixel of a buffer pixel, and the frame size the camera spans (NbParams win_xy / film_wh).
NB_INLINE uint32_t film_x(const NbParams &P, uint32_t x) { return x + (P.win_xy & 0xffffu); }
NB_INLINE uint32_t film_y(const NbParams &P, uint32_t y) { return y + (P.win_xy >> 16); }
NB_INLINE float film_w(const NbParams &P) { return P.film_wh ? (float)(P.film_wh & 0xffffu) : (float)P.width; }
NB_INLINE float film_h(const NbParams &P) { return P.film_wh ? (float)(P.film_wh >> 16) : (float)P.height; }
NB_INLINE const NbTriG &TRI(uint32_t i) { return ((const NbTriG *)params.tris)[i]; }
NB_INLINE const NbTriV &TRIV(uint32_t i) { return ((const NbTriV *)params.triv)[i]; }
NB_INLINE const NbMatG &MAT(uint32_t i) { return ((const NbMatG *)params.mats)[i]; }
NB_INLINE float4 OBJINV(uint32_t i) { return __ldg(((const float4 *)params.objinv) + i); }
NB_INLINE const NbLightG &LIGHT(uint32_t i) { return ((const NbLightG *)params.lights)[i]; }
NB_INLINE float SEL_CDF(uint32_t i) { return __ldg(((const float *)params.sel_cdf) + i); }
NB_INLINE float SEL_PDF(uint32_t i) { return __ldg(((const float *)params.sel_pdf) + i); }
NB_INLINE const NbMeshL &MESHL(uint32_t i) { return ((const NbMeshL *)params.meshl)[i]; }
NB_INLINE NbAlias MESH_ALIAS(uint32_t i) { return ((const NbAlias *)params.mesh_alias)[i]; }
NB_INLINE uint32_t TRI_TO_MESH(uint32_t i) { return __ldg(((const uint32_t *)params.tri_to_mesh) + i); }
NB_INLINE float3 ENV_PX(uint32_t i) { return xyz(__ldg(((const float4 *)params.env_px) + i)); }
NB_INLINE NbAlias ENV_ALIAS(uint32_t i) { return ((const NbAlias *)params.env_alias)[i]; }
NB_INLINE float TAB(uint32_t i) { return __ldg(((const float *)params.tab) + i); }
NB_INLINE uint32_t SOBOL(uint32_t i) { return __ldg(((const uint32_t *)params.sobol) + i); }
NB_INLINE float FTAB(uint32_t i) { return __ldg(((const float *)params.ftab) + i); }
NB_INLINE uint32_t PRIM_TO_TRI(uint32_t i) { return __ldg(((const uint32_t *)params.prim_to_tri) + i); }
NB_INLINE float3 v3(const float *p) { return make_float3(p[0], p[1], p[2]); }

// ------------------------------------------------------------------------------------------------
// Image maps (metal_pt.metal tex_* / sample_surface; CPU parity: the UV transform and wrapping come first, sRGB
// texels are decoded before interpolation, every map picks its own UV channel)
// ------------------------------------------------------------------------------------------------

NB_INLINE const NbImageDesc &IMG(uint32_t i) { return ((const NbImageDesc *)params.tex_desc)[i]; }
NB_INLINE const NbTexMat &TEXMAT(uint32_t i) { return ((const NbTexMat *)params.tex_mats)[i]; }
NB_INLINE const NbTexTri &TEXTRI(uint32_t i) { return ((const NbTexTri *)params.tex_uv)[i]; }
NB_INLINE float4 MAT_THIN(uint32_t i) { return __ldg(((const float4 *)params.mat_thin) + i); }

// ------------------------------------------------------------------------------------------------
// Coincident dielectric / opaque contacts (PBR_PARITY round 13, pathtracer.rs beauty_hit, contact_pair.rs)
// ------------------------------------------------------------------------------------------------

// Contact flag of `tri` (nb_shared.h NbContactList).
NB_INLINE uint32_t CONTACT_FLAG(uint32_t tri) {
    return params.contact_tri ? ((const uint32_t *)params.contact_tri)[tri] >> 30 : 0u;
}
// The coincident partner of `source` containing `p` (as contact_pair::partner_at). Partners are screened in single
// precision (bounding box, then barycentric projection); only points within 1e-4 of a triangle edge are decided by
// the double-precision projection the CPU uses, so a float tie never decides the event order while the common
// clear-in / clear-out case stays cheap (FP64 runs at 1/64 rate on GeForce / RTX PRO GPUs).
NB_COLD bool partner_at(uint32_t source, float3 p, uint32_t &tri, float &u, float &v) {
    if (!params.contact_tri) return false;
    const uint32_t li = ((const uint32_t *)params.contact_tri)[source] & NB_NO_LIST;
    if (li == NB_NO_LIST) return false;
    const NbContactList &L = ((const NbContactList *)params.contact_lists)[li];
    // Most hits on a paired face (a plinth top around a resting vase) are nowhere near its partners.
    if (p.x < L.lo[0] || p.y < L.lo[1] || p.z < L.lo[2] || p.x > L.hi[0] || p.y > L.hi[1] || p.z > L.hi[2])
        return false;
    const uint32_t *ids = (const uint32_t *)params.contact_idx;
    for (uint32_t k = L.first; k < L.first + L.count; k++) {
        const uint32_t t = ids[k];
        const NbTriV &tv = TRIV(t);
        const float3 v0 = v3(tv.v0), e1 = v3(tv.e1), e2 = v3(tv.e2);
        const float3 lo = min3(v0, min3(v0 + e1, v0 + e2)), hi = max3(v0, max3(v0 + e1, v0 + e2));
        const float tol = 1e-4f * fmaxf(maxc(hi - lo), 1e-6f) + 1e-6f;
        if (p.x < lo.x - tol || p.y < lo.y - tol || p.z < lo.z - tol || p.x > hi.x + tol || p.y > hi.y + tol ||
            p.z > hi.z + tol)
            continue;
        const float3 q = p - v0;
        const float aa = dot(e1, e1), ab = dot(e1, e2), bb = dot(e2, e2), aq = dot(e1, q), bq = dot(e2, q);
        const float det = aa * bb - ab * ab;
        if (det > 1e-20f) {
            const float fu = (bb * aq - ab * bq) / det, fv = (aa * bq - ab * aq) / det;
            const float m = 1e-4f;
            if (fu < -m || fv < -m || fu + fv > 1.0f + m) continue;  // clearly outside
            if (fu > m && fv > m && fu + fv < 1.0f - m) {            // clearly inside
                tri = t;
                u = fu;
                v = fv;
                return true;
            }
        }
        const double ax = tv.e1[0], ay = tv.e1[1], az = tv.e1[2];
        const double bx = tv.e2[0], by = tv.e2[1], bz = tv.e2[2];
        const double qx = (double)p.x - tv.v0[0], qy = (double)p.y - tv.v0[1], qz = (double)p.z - tv.v0[2];
        const double daa = ax * ax + ay * ay + az * az, dab = ax * bx + ay * by + az * bz, dbb = bx * bx + by * by + bz * bz;
        const double daq = ax * qx + ay * qy + az * qz, dbq = bx * qx + by * qy + bz * qz;
        const double ddet = daa * dbb - dab * dab;
        if (ddet <= 1e-30) continue;
        const double du = (dbb * daq - dab * dbq) / ddet, dv = (daa * dbq - dab * daq) / ddet;
        if (du >= -1e-7 && dv >= -1e-7 && du + dv <= 1.0 + 1e-7) {
            tri = t;
            u = (float)fmax(du, 0.0);
            v = (float)fmax(dv, 0.0);
            return true;
        }
    }
    return false;
}
NB_INLINE float3 tri_point(uint32_t tri, float u, float v) {
    const NbTriV &tv = TRIV(tri);
    return v3(tv.v0) + v3(tv.e1) * u + v3(tv.e2) * v;
}
// The triangle lives in the any-hit (alpha) acceleration structure (cuda_pt.rs mat_transparent).
NB_INLINE bool source_in_alpha_as(uint32_t tri) {
    const uint32_t mat = TRI(tri).mat;
    bool a = MAT(mat).p2[1] > 0.0f;
    if (FC_HAS_TEXTURE) {
        const NbTexMat &tm = TEXMAT(mat);
        a = a || (tm.ids1[3] & 2u) != 0u || tm.factors[3] > 0.0f;
    }
    return a;
}

NB_INLINE float2 tex_transform(const NbImageDesc &m, float2 uv) {
    return make_float2(m.row0[0] * uv.x + m.row0[1] * uv.y + m.row0[2], m.row1[0] * uv.x + m.row1[1] * uv.y + m.row1[2]);
}
NB_INLINE int tex_index(int i, int n, uint32_t wrap) {
    if (wrap == 0u) return ((i % n) + n) % n;
    if (wrap == 2u) {
        int x = ((i % (2 * n)) + 2 * n) % (2 * n);
        return x >= n ? 2 * n - 1 - x : x;
    }
    return i < 0 ? 0 : (i > n - 1 ? n - 1 : i);
}
NB_INLINE float srgb_decode(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }
NB_INLINE float4 texel(const NbImageDesc &m, int x, int y) {
    uint32_t off = m.info[0] + (uint32_t)tex_index(y, (int)m.info[2], (m.info[3] >> 6) & 3u) * m.info[1] +
                   (uint32_t)tex_index(x, (int)m.info[1], (m.info[3] >> 4) & 3u);
    uint32_t p = __ldg(((const uint32_t *)params.tex_px) + off);
    float4 r = make_float4((float)(p & 255u), (float)((p >> 8) & 255u), (float)((p >> 16) & 255u), (float)(p >> 24)) *
               (1.0f / 255.0f);
    if (m.info[3] & 1u) {
        r.x = srgb_decode(r.x);
        r.y = srgb_decode(r.y);
        r.z = srgb_decode(r.z);
    }
    return r;
}
NB_INLINE float4 lerp4(float4 a, float4 b, float t) { return a + (b - a) * t; }
NB_INLINE float4 sample_image(uint32_t id, float2 uv) {
    if (id == NO_TRI) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const NbImageDesc &m = IMG(id);
    uv = tex_transform(m, uv);
    if (m.info[3] & 2u) uv.y = 1.0f - uv.y;
    if (!isfinite(uv.x) || !isfinite(uv.y)) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float xs = uv.x * (float)m.info[1] - 0.5f, ys = uv.y * (float)m.info[2] - 0.5f;
    if (m.info[3] & 4u) return texel(m, (int)floorf(xs + 0.5f), (int)floorf(ys + 0.5f));
    float fx0 = floorf(xs), fy0 = floorf(ys);
    int x0 = (int)fx0, y0 = (int)fy0;
    float fx = xs - fx0, fy = ys - fy0;
    return lerp4(lerp4(texel(m, x0, y0), texel(m, x0 + 1, y0), fx), lerp4(texel(m, x0, y0 + 1), texel(m, x0 + 1, y0 + 1), fx),
                 fy);
}
NB_INLINE float2 map_uv(float4 uv, uint32_t flags) { return (flags & 8u) ? make_float2(uv.z, uv.w) : make_float2(uv.x, uv.y); }
NB_INLINE float4 tri_uv(const NbTexTri &t, float u, float v) {
    float w = 1.0f - u - v;
    return make_float4(w * t.a[0] + u * t.b[0] + v * t.c[0], w * t.a[1] + u * t.b[1] + v * t.c[1],
                       w * t.a[2] + u * t.b[2] + v * t.c[2], w * t.a[3] + u * t.b[3] + v * t.c[3]);
}
NB_INLINE float4 sample_map(uint32_t id, uint32_t tri, float u, float v) {
    if (id == NO_TRI) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    return sample_image(id, map_uv(tri_uv(TEXTRI(tri), u, v), IMG(id).info[3]));
}
// Probability that a path passes through the surface at (u, v): the material's transparency, or with image maps
// the base/alpha-map alpha (alpha test = hard cutout, otherwise blended when the material is transparent).
NB_INLINE float texture_alpha(uint32_t tri, float u, float v);
// Image-map shading inputs at the hit (multiplied at the hit, not baked): base colour (times AO), roughness G,
// metalness B, emission (base for unlit), normal map in the selected UV channel's tangent frame.
NB_INLINE void sample_surface(uint32_t tri, float u, float v, float3 &base, float &rough, float &metal, float3 &emission,
                              float3 &n, bool &unlit);

NB_INLINE bool has_mapped_alpha(const NbTexMat &tm) {
    return (tm.ids1[3] & 2u) != 0u || tm.factors[3] > 0.0f;
}
NB_INLINE float texture_alpha(uint32_t tri, float u, float v) {
    uint32_t mid = TRI(tri).mat;
    float tr = MAT(mid).p2[1];
    if (FC_HAS_TEXTURE) {
        const NbTexMat &tm = TEXMAT(mid);
        if (has_mapped_alpha(tm)) {
            float a = (1.0f - tr) * sample_map(tm.ids0[0], tri, u, v).w * sample_map(tm.ids1[0], tri, u, v).y;
            a = a < 0.0f ? 0.0f : (a > 1.0f ? 1.0f : a);
            if (tm.factors[3] > 0.0f && a < tm.factors[3]) return 1.0f;
            return (tm.ids1[3] & 2u) ? 1.0f - a : 0.0f;
        }
    }
    return tr;
}

NB_INLINE void sample_surface(uint32_t tri, float u, float v, float3 &base, float &rough, float &metal, float3 &emission,
                              float3 &n, bool &unlit) {
    const NbTexMat &tm = TEXMAT(TRI(tri).mat);
    if (!(tm.ids1[3] & 1u)) return;
    float4 b = sample_map(tm.ids0[0], tri, u, v);
    unlit = (tm.ids1[3] & 4u) != 0u;
    float ao_k = tm.factors[2] < 0.0f ? 0.0f : (tm.factors[2] > 1.0f ? 1.0f : tm.factors[2]);
    float ao = 1.0f + (sample_map(tm.ids1[2], tri, u, v).x - 1.0f) * ao_k;
    base = base * xyz(b) * ao;
    rough *= sample_map(tm.ids0[1], tri, u, v).y;
    metal *= sample_map(tm.ids0[2], tri, u, v).z;
    emission = emission * (unlit ? xyz(b) : xyz(sample_map(tm.ids0[3], tri, u, v)));
    if (tm.ids1[1] != NO_TRI) {
        const NbImageDesc &m = IMG(tm.ids1[1]);
        const NbTexTri &t = TEXTRI(tri);
        const NbTriV &g = TRIV(tri);
        float2 p0 = tex_transform(m, map_uv(make_float4(t.a[0], t.a[1], t.a[2], t.a[3]), m.info[3]));
        float2 p1 = tex_transform(m, map_uv(make_float4(t.b[0], t.b[1], t.b[2], t.b[3]), m.info[3]));
        float2 p2 = tex_transform(m, map_uv(make_float4(t.c[0], t.c[1], t.c[2], t.c[3]), m.info[3]));
        float2 du = make_float2(p1.x - p0.x, p1.y - p0.y), dv = make_float2(p2.x - p0.x, p2.y - p0.y);
        float det = du.x * dv.y - du.y * dv.x;
        if (fabsf(det) > 1e-10f) {
            float3 e1 = v3(g.e1), e2 = v3(g.e2);
            float3 tr = (e1 * dv.y - e2 * du.y) / det, br = (e2 * du.x - e1 * dv.x) / det;
            float3 tang = tr - n * dot(tr, n);
            float len = length(tang);
            tang = len > 1e-12f ? tang / len : f3(0.0f);
            float3 bitang = cross(n, tang);
            if (dot(bitang, br) < 0.0f) bitang = -bitang;
            float3 l = xyz(sample_map(tm.ids1[1], tri, u, v)) * 2.0f - f3(1.0f);
            l.x *= tm.factors[0];
            l.y *= tm.factors[1];
            float3 bumped = tang * l.x + bitang * l.y + n * l.z;
            float bl = length(bumped);
            if (bl > 1e-12f) n = bumped / bl;
        }
    }
}

// ------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------

NB_INLINE void make_frame(float3 n, float3 &t, float3 &b) {
    float s = copysignf(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    t = f3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    b = f3(bb, s + n.y * n.y * a, -n.y);
}
NB_INLINE float3 to_local(float3 v, float3 t, float3 b, float3 n) { return f3(dot(v, t), dot(v, b), dot(v, n)); }
NB_INLINE float3 to_world(float3 v, float3 t, float3 b, float3 n) { return v.x * t + v.y * b + v.z * n; }
NB_INLINE float power_heuristic(float a, float b) {
    float a2 = a * a, b2 = b * b;
    if (a2 + b2 <= 0.0f || !isfinite(a2)) return 1.0f;
    return a2 / (a2 + b2);
}
NB_INLINE float2 sample_disk(float u1, float u2) {
    float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) return make_float2(0.0f, 0.0f);
    float r, phi;
    if (a * a > b * b) { r = a; phi = (PI_F / 4.0f) * (b / a); }
    else { r = b; phi = (PI_F / 2.0f) - (PI_F / 4.0f) * (a / b); }
    return make_float2(r * cosf(phi), r * sinf(phi));
}
NB_INLINE float3 sample_cos_hemisphere(float u1, float u2) {
    float2 d = sample_disk(u1, u2);
    return f3(d.x, d.y, sqrtf(fmaxf(1.0f - d.x * d.x - d.y * d.y, 0.0f)));
}
NB_INLINE float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_theta, 1e-6f);
    return (1.0f - g2) / (4.0f * PI_F * denom * sqrtf(denom));
}
NB_INLINE float3 ensure_valid_specular_reflection(float3 ng, float3 i, float3 n) {
    float iz = dot(i, ng);
    if (iz <= 0.0f) return ng;
    float ndi = dot(n, i);
    if (ndi <= 1e-4f) {
        float t = clampf((1e-3f - ndi) / fmaxf(iz - ndi, 1e-6f), 0.0f, 1.0f);
        n = safe_normalize(n * (1.0f - t) + ng * t);
        ndi = dot(n, i);
    }
    float3 r = n * (2.0f * ndi) - i;
    float threshold = fminf(0.9f * iz, 0.01f);
    if (dot(ng, r) >= threshold) return n;
    float3 xv = n - ng * dot(n, ng);
    if (dot(xv, xv) < 1e-12f) return ng;
    float3 x = safe_normalize(xv);
    float ix = dot(i, x);
    float a = ix * ix + iz * iz;
    float b = 2.0f * (a + iz * threshold);
    float c = (threshold + iz) * (threshold + iz);
    float disc = sqrtf(fmaxf(b * b - 4.0f * a * c, 0.0f));
    float nz2 = ix < 0.0f ? 0.25f * (b + disc) / a : 0.25f * (b - disc) / a;
    float nx = sqrtf(fmaxf(1.0f - nz2, 0.0f));
    float nz = sqrtf(fmaxf(nz2, 0.0f));
    return safe_normalize(x * nx + ng * nz);
}
// Ray Tracing Gems ch. 6: robust origin offset along the (ray-side) geometric normal.
NB_INLINE float3 offset_ray(float3 p, float3 n) {
    const float origin = 1.0f / 32.0f;
    const float float_scale = 1.0f / 65536.0f;
    const float int_scale = 256.0f;
    int ox = (int)(int_scale * n.x), oy = (int)(int_scale * n.y), oz = (int)(int_scale * n.z);
    float pix = __int_as_float(__float_as_int(p.x) + ((p.x < 0.0f) ? -ox : ox));
    float piy = __int_as_float(__float_as_int(p.y) + ((p.y < 0.0f) ? -oy : oy));
    float piz = __int_as_float(__float_as_int(p.z) + ((p.z < 0.0f) ? -oz : oz));
    return f3(fabsf(p.x) < origin ? p.x + float_scale * n.x : pix,
              fabsf(p.y) < origin ? p.y + float_scale * n.y : piy,
              fabsf(p.z) < origin ? p.z + float_scale * n.z : piz);
}

// ------------------------------------------------------------------------------------------------
// Owen-scrambled Sobol (identical integer math to sampler.rs)
// ------------------------------------------------------------------------------------------------

NB_INLINE uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
NB_INLINE uint32_t hash_combine(uint32_t seed, uint32_t v) { return seed ^ (v + 0x9e3779b9u + (seed << 6) + (seed >> 2)); }
NB_INLINE uint32_t laine_karras(uint32_t x, uint32_t seed) {
    x += seed; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x;
}
NB_INLINE uint32_t nus(uint32_t x, uint32_t seed) { return __brev(laine_karras(__brev(x), seed)); }
NB_INLINE float to_unit(uint32_t x) { return fminf((float)(x >> 8) * (1.0f / 16777216.0f), 0.99999994f); }

struct Sampler { uint32_t pixel_seed; uint32_t sample_index; uint32_t group; };
NB_INLINE Sampler sampler_new(uint32_t px, uint32_t py, uint32_t frame_seed, uint32_t si) {
    Sampler s;
    s.pixel_seed = hash_u32(hash_combine(hash_u32((px * 0x8da6b343u) ^ (py * 0xd8163841u)), frame_seed));
    s.sample_index = si;
    s.group = 0;
    return s;
}
NB_INLINE uint32_t sobol(uint32_t index, uint32_t dim) {
    uint32_t t = dim * 1024u;
    return SOBOL(t + (index & 0xffu)) ^ SOBOL(t + 256u + ((index >> 8) & 0xffu)) ^
           SOBOL(t + 512u + ((index >> 16) & 0xffu)) ^ SOBOL(t + 768u + (index >> 24));
}
NB_INLINE float4 next4(Sampler &s) {
    uint32_t seed = hash_u32(hash_combine(s.pixel_seed, s.group));
    s.group += 1;
    uint32_t idx = nus(s.sample_index, seed);
    float o[4];
#pragma unroll
    for (uint32_t d = 0; d < 4; d++) {
        uint32_t sv = sobol(idx, d);
        uint32_t dseed = hash_u32(hash_combine(seed, d + 1));
        o[d] = to_unit(nus(sv, dseed));
    }
    return make_float4(o[0], o[1], o[2], o[3]);
}
NB_INLINE float next1(Sampler &s) {
    uint32_t seed = hash_u32(hash_combine(s.pixel_seed ^ 0xa511e9b3u, s.group));
    s.group += 1;
    uint32_t idx = nus(s.sample_index, seed);
    return to_unit(nus(__brev(idx), hash_u32(seed ^ 0x68e31da4u)));
}

// ------------------------------------------------------------------------------------------------
// Cycles procedural textures (cycles_tex.rs)
// ------------------------------------------------------------------------------------------------

NB_INLINE uint32_t rotl(uint32_t x, uint32_t k) { return (x << k) | (x >> (32u - k)); }
NB_INLINE uint32_t hash_uint3(uint32_t kx, uint32_t ky, uint32_t kz) {
    uint32_t init = 0xdeadbeefu + (3u << 2) + 13u;
    uint32_t a = init + kx, b = init + ky, c = init + kz;
    c ^= b; c -= rotl(b, 14);
    a ^= c; a -= rotl(c, 11);
    b ^= a; b -= rotl(a, 25);
    c ^= b; c -= rotl(b, 16);
    a ^= c; a -= rotl(c, 4);
    b ^= a; b -= rotl(a, 14);
    c ^= b; c -= rotl(b, 24);
    return c;
}
NB_INLINE float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
// Gradient of the 16-entry Perlin table (metal_pt.metal GRAD3_LUT) computed from the hash, without a lookup.
NB_INLINE float3 grad_lut(uint32_t h) {
    h &= 15u;
    // Same selection as grad3(): h < 8 picks u = x else y; h < 4 picks v = y, h in {12, 14} v = x, else z.
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    float su = (h & 1u) ? -1.0f : 1.0f;
    float sv = (h & 2u) ? -1.0f : 1.0f;
    if (h < 8u) sx += su; else sy += su;
    if (h < 4u) sy += sv; else if (h == 12u || h == 14u) sx += sv; else sz += sv;
    return f3(sx, sy, sz);
}
NB_INLINE float dfade(float t) { float tm = t - 1.0f; return 30.0f * t * t * tm * tm; }
NB_INLINE float grad3(uint32_t hash, float x, float y, float z) {
    uint32_t h = hash & 15u;
    float u = h < 8u ? x : y;
    float v = h < 4u ? y : ((h == 12u || h == 14u) ? x : z);
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}
NB_INLINE float4 perlin_3d_grad(float x, float y, float z) {
    float flx = floorf(x), fly = floorf(y), flz = floorf(z);
    float fx = x - flx, fy = y - fly, fz = z - flz;
    uint32_t x0 = (uint32_t)(int)flx, y0 = (uint32_t)(int)fly, z0 = (uint32_t)(int)flz;
    uint32_t x1 = x0 + 1u, y1 = y0 + 1u, z1 = z0 + 1u;
    float u = fade(fx), v = fade(fy), w = fade(fz);
    float du = dfade(fx), dv = dfade(fy), dw = dfade(fz);
    float3 g000 = grad_lut(hash_uint3(x0, y0, z0));
    float3 g100 = grad_lut(hash_uint3(x1, y0, z0));
    float3 g010 = grad_lut(hash_uint3(x0, y1, z0));
    float3 g110 = grad_lut(hash_uint3(x1, y1, z0));
    float3 g001 = grad_lut(hash_uint3(x0, y0, z1));
    float3 g101 = grad_lut(hash_uint3(x1, y0, z1));
    float3 g011 = grad_lut(hash_uint3(x0, y1, z1));
    float3 g111 = grad_lut(hash_uint3(x1, y1, z1));
    float d000 = dot(g000, f3(fx,        fy,        fz));
    float d100 = dot(g100, f3(fx - 1.0f, fy,        fz));
    float d010 = dot(g010, f3(fx,        fy - 1.0f, fz));
    float d110 = dot(g110, f3(fx - 1.0f, fy - 1.0f, fz));
    float d001 = dot(g001, f3(fx,        fy,        fz - 1.0f));
    float d101 = dot(g101, f3(fx - 1.0f, fy,        fz - 1.0f));
    float d011 = dot(g011, f3(fx,        fy - 1.0f, fz - 1.0f));
    float d111 = dot(g111, f3(fx - 1.0f, fy - 1.0f, fz - 1.0f));
    float k0 = d000;
    float k1 = d100 - d000;
    float k2 = d010 - d000;
    float k3 = d001 - d000;
    float k4 = d000 - d100 - d010 + d110;
    float k5 = d000 - d010 - d001 + d011;
    float k6 = d000 - d100 - d001 + d101;
    float k7 = -d000 + d100 + d010 - d110 + d001 - d101 - d011 + d111;
    float val = k0 + k1 * u + k2 * v + k3 * w + k4 * u * v + k5 * v * w + k6 * w * u + k7 * u * v * w;
    float3 gi = mix3(mix3(mix3(g000, g100, u), mix3(g010, g110, u), v),
                     mix3(mix3(g001, g101, u), mix3(g011, g111, u), v), w);
    float3 gr = gi + f3(du * (k1 + k4 * v + k6 * w + k7 * v * w),
                        dv * (k2 + k5 * w + k4 * u + k7 * w * u),
                        dw * (k3 + k6 * u + k5 * v + k7 * u * v));
    return make_float4(val, gr.x, gr.y, gr.z);
}
NB_INLINE float4 snoise_3d_grad(float3 p) {
    float4 r = perlin_3d_grad(p.x, p.y, p.z);
    return isfinite(r.x) ? (r * 0.9820f) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}
NB_INLINE float4 noise_fbm_grad(float3 p, float detail, float roughness, float lacunarity) {
    float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
    float3 gsum = f3(0.0f);
    int n = (int)detail;
    for (int i = 0; i <= n; i++) {
        float4 t = snoise_3d_grad(p * fscale);
        sum += t.x * amp;
        gsum += f3(t.y, t.z, t.w) * (amp * fscale);
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    float rmd = detail - floorf(detail);
    if (rmd != 0.0f) {
        float4 t = snoise_3d_grad(p * fscale);
        float sum2 = sum + t.x * amp;
        float3 gsum2 = gsum + f3(t.y, t.z, t.w) * (amp * fscale);
        float inv1 = 0.5f / maxamp;
        float inv2 = 0.5f / (maxamp + amp);
        float v = mixf(sum * inv1 + 0.5f, sum2 * inv2 + 0.5f, rmd);
        float3 g = mix3(gsum * inv1, gsum2 * inv2, rmd);
        return make_float4(v, g.x, g.y, g.z);
    }
    float inv = 0.5f / maxamp;
    return make_float4(sum * inv + 0.5f, gsum.x * inv, gsum.y * inv, gsum.z * inv);
}
NB_INLINE float4 tex_noise_fac_grad(float3 co, float scale, float detail, float roughness, float lacunarity) {
    float4 r = noise_fbm_grad(co * scale, clampf(detail, 0.0f, 15.0f), fmaxf(roughness, 0.0f), lacunarity);
    return make_float4(r.x, r.y * scale, r.z * scale, r.w * scale);
}
NB_INLINE float4 wave_sin_grad(uint32_t kind, float3 p_in, float distortion, float detail, float dscale, float droughness) {
    float3 p = (p_in + f3(0.000001f)) * 0.999999f;
    float n;
    float3 gn;
    if (kind == 0u) {
        float r = sqrtf(p.x * p.x + p.y * p.y);
        n = r * 20.0f;
        gn = r > 1e-7f ? f3(p.x / r * 20.0f, p.y / r * 20.0f, 0.0f) : f3(0.0f);
    } else {
        n = (p.x + p.y + p.z) * 10.0f;
        gn = f3(10.0f, 10.0f, 10.0f);
    }
    if (distortion != 0.0f) {
        float4 fg = noise_fbm_grad(p * dscale, clampf(detail, 0.0f, 15.0f), clampf(droughness, 0.0f, 1.0f), 2.0f);
        n += distortion * (fg.x * 2.0f - 1.0f);
        gn += f3(fg.y, fg.z, fg.w) * (distortion * 2.0f * dscale);
    }
    float a = n - PI_F * 0.5f;
    float val = 0.5f + 0.5f * sinf(a);
    float3 gv = gn * (0.5f * cosf(a) * 0.999999f);
    return make_float4(val, gv.x, gv.y, gv.z);
}
NB_INLINE float bi_mix(float v0, float v1, float v2, float v3, float x, float y) {
    float x1 = 1.0f - x;
    return (1.0f - y) * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x);
}
NB_INLINE float perlin_3d(float x, float y, float z) {
    float flx = floorf(x), fly = floorf(y), flz = floorf(z);
    float fx = x - flx, fy = y - fly, fz = z - flz;
    uint32_t x0 = (uint32_t)(int)flx, y0 = (uint32_t)(int)fly, z0 = (uint32_t)(int)flz;
    uint32_t x1 = x0 + 1u, y1 = y0 + 1u, z1 = z0 + 1u;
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
NB_INLINE float snoise_3d(float3 p) {
    float r = perlin_3d(p.x, p.y, p.z);
    return 0.9820f * (isfinite(r) ? r : 0.0f);
}
NB_INLINE float noise_fbm(float3 p, float detail, float roughness, float lacunarity) {
    float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
    int n = (int)detail;
    for (int i = 0; i <= n; i++) {
        float t = snoise_3d(p * fscale);
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    float rmd = detail - floorf(detail);
    if (rmd != 0.0f) {
        float t = snoise_3d(p * fscale);
        float sum2 = sum + t * amp;
        float a = 0.5f * sum / maxamp + 0.5f;
        float b = 0.5f * sum2 / (maxamp + amp) + 0.5f;
        return (1.0f - rmd) * a + rmd * b;
    }
    return 0.5f * sum / maxamp + 0.5f;
}
NB_INLINE float tex_noise_fac(float3 co, float scale, float detail, float roughness, float lacunarity) {
    return noise_fbm(co * scale, clampf(detail, 0.0f, 15.0f), fmaxf(roughness, 0.0f), lacunarity);
}
// kind: 0 rings Z, 1 bands diagonal
NB_INLINE float wave_sin(uint32_t kind, float3 p_in, float distortion, float detail, float dscale, float droughness) {
    float3 p = (p_in + f3(0.000001f)) * 0.999999f;
    float n = kind == 0u ? sqrtf(p.x * p.x + p.y * p.y) * 20.0f : (p.x + p.y + p.z) * 10.0f;
    if (distortion != 0.0f) {
        n += distortion * (noise_fbm(p * dscale, clampf(detail, 0.0f, 15.0f), clampf(droughness, 0.0f, 1.0f), 2.0f) * 2.0f - 1.0f);
    }
    return 0.5f + 0.5f * sinf(n - PI_F * 0.5f);
}
NB_INLINE float svm_checker(float3 p) {
    float x = (p.x + 0.000001f) * 0.999999f, y = (p.y + 0.000001f) * 0.999999f, z = (p.z + 0.000001f) * 0.999999f;
    uint32_t xi = (uint32_t)abs((int)floorf(x)), yi = (uint32_t)abs((int)floorf(y)), zi = (uint32_t)abs((int)floorf(z));
    return ((uint32_t)((xi % 2u) == (yi % 2u)) == (zi % 2u)) ? 1.0f : 0.0f;
}
NB_INLINE float eval_height(const NbMatG &m, float3 co) {
    switch (m.proc) {
        case 1: return tex_noise_fac(co, m.pscale, m.pa, 0.55f, 2.0f);
        case 2: return svm_checker(co * m.pscale);
        case 3: {
            float s = fmaxf(m.pscale, 0.1f);
            return wave_sin(0u, f3(co.x * s, co.y * s, co.z * 0.22f * s), fmaxf(m.pa * 0.45f, 1.0f), 4.5f, 2.0f, 0.55f);
        }
        case 4: {
            float s = fmaxf(m.pscale, 0.1f);
            return wave_sin(1u, co * s, 8.5f, 6.0f, 2.0f, 0.6f);
        }
        case 5: {
            float3 q = f3(co.x * m.pscale, co.y * fmaxf(m.pscale * 0.08f, 1.0f), co.z * m.pscale);
            return tex_noise_fac(q, 1.0f, 8.0f, 0.65f, 2.0f);
        }
        default: return 0.0f;
    }
}
NB_INLINE float4 eval_height_grad(const NbMatG &m, float3 co) {
    switch (m.proc) {
        case 1: return tex_noise_fac_grad(co, m.pscale, m.pa, 0.55f, 2.0f);
        case 2: return make_float4(svm_checker(co * m.pscale), 0.0f, 0.0f, 0.0f);
        case 3: {
            float s = fmaxf(m.pscale, 0.1f);
            float3 sc = f3(s, s, 0.22f * s);
            float4 r = wave_sin_grad(0u, co * sc, fmaxf(m.pa * 0.45f, 1.0f), 4.5f, 2.0f, 0.55f);
            return make_float4(r.x, r.y * sc.x, r.z * sc.y, r.w * sc.z);
        }
        case 4: {
            float s = fmaxf(m.pscale, 0.1f);
            float4 r = wave_sin_grad(1u, co * s, 8.5f, 6.0f, 2.0f, 0.6f);
            return make_float4(r.x, r.y * s, r.z * s, r.w * s);
        }
        case 5: {
            float3 sc = f3(m.pscale, fmaxf(m.pscale * 0.08f, 1.0f), m.pscale);
            float4 r = tex_noise_fac_grad(co * sc, 1.0f, 8.0f, 0.65f, 2.0f);
            return make_float4(r.x, r.y * sc.x, r.z * sc.y, r.w * sc.z);
        }
        default: return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
NB_INLINE float3 color_ramp2(float fac, float p0, float3 c0, float p1, float3 c1) {
    if (fac <= p0) return c0;
    if (fac >= p1) return c1;
    return c0 + (c1 - c0) * ((fac - p0) / (p1 - p0));
}
NB_INLINE float map_range01(float v, float to_min, float to_max) {
    float r = to_min + v * (to_max - to_min);
    return clampf(r, fminf(to_min, to_max), fmaxf(to_min, to_max));
}
NB_INLINE void graph_from_fac(const NbMatG &m, float f, float3 &albedo, float &rough) {
    float3 base = v3(m.base);
    float r = m.base[3];
    float3 c2 = v3(m.color2);
    albedo = base;
    rough = r;
    switch (m.proc) {
        case 1: albedo = base + (c2 - base) * clampf(f, 0.0f, 1.0f); break;
        case 2: albedo = f == 1.0f ? base : c2; break;
        case 3:
            albedo = color_ramp2(f, 0.2f, c2, 0.8f, base);
            rough = map_range01(f, fmaxf(r - 0.10f, 0.05f), fminf(r + 0.10f, 0.98f));
            break;
        case 4: albedo = color_ramp2(f, 0.25f, base, 0.85f, c2); break;
        case 5: {
            float delta = clampf(m.pa * 0.6f, 0.02f, 0.35f);
            rough = map_range01(f, fmaxf(r - delta, 0.02f), fminf(r + delta, 0.95f));
            break;
        }
        default: break;
    }
}

// ------------------------------------------------------------------------------------------------
// microfacet (microfacet.rs)
// ------------------------------------------------------------------------------------------------

#define MIN_GGX_ALPHA 1e-4f
NB_INLINE float ggx_alpha(float alpha) { return fmaxf(alpha, MIN_GGX_ALPHA); }
NB_INLINE float ggx_d_at(float3 n, float3 h, float a2) {
    float c = dot(n, h);
    float c2 = fminf(c * c, 1.0f);
    // Near the delta limit cos(theta) rounds to 1. Cross-product sin^2 retains the angle and avoids
    // c^2*(a^2-1)+1 cancellation (microfacet.rs ggx_d_at).
    float s2;
    if (a2 < 1e-4f) {
        float3 sx = cross(n, h);
        s2 = dot(sx, sx);
    } else {
        s2 = 1.0f - c2;
    }
    float d = s2 + c2 * a2;
    return a2 / fmaxf(PI_F * d * d, 1e-30f);
}
NB_INLINE float ggx_lambda(float c, float a2) {
    float c2 = fmaxf(c * c, 1e-12f);
    float tan2 = fmaxf((1.0f - c2) / c2, 0.0f);
    return 0.5f * (sqrtf(1.0f + a2 * tan2) - 1.0f);
}
NB_INLINE float2 fresnel_dielectric(float cos_i, float eta) {
    float ci = clampf(cos_i, 0.0f, 1.0f);
    float sin_t2 = (1.0f - ci * ci) / (eta * eta);
    if (sin_t2 >= 1.0f) return make_float2(1.0f, 0.0f);
    float ct = sqrtf(1.0f - sin_t2);
    float rs = (ci - eta * ct) / (ci + eta * ct);
    float rp = (eta * ci - ct) / (eta * ci + ct);
    return make_float2(0.5f * (rs * rs + rp * rp), ct);
}
NB_INLINE float f0_from_ior(float ior) { float r = (ior - 1.0f) / (ior + 1.0f); return r * r; }
NB_INLINE float fresnel_dielectric_fss(float eta) {
    if (eta < 1.0f) return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
    return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}
NB_INLINE float3 sample_vndf(float3 wi, float alpha, float u1, float u2) {
    float3 v = f3(alpha * wi.x, alpha * wi.y, wi.z);
    v = v / fmaxf(length(v), 1e-12f);
    float phi = TAU_F * u1;
    float z = (1.0f - u2) * (1.0f + v.z) - v.z;
    float st = sqrtf(fmaxf(1.0f - z * z, 0.0f));
    float3 h = f3(st * cosf(phi) + v.x, st * sinf(phi) + v.y, z + v.z);
    float3 m = f3(alpha * h.x, alpha * h.y, fmaxf(h.z, 1e-7f));
    return m / length(m);
}
NB_INLINE void lerp_idx(float x, uint32_t &i0, uint32_t &i1, float &t) {
    float xx = clampf(x, 0.0f, 1.0f) * (float)(TAB_RES - 1);
    i0 = min((uint32_t)xx, TAB_RES - 1);
    i1 = min(i0 + 1, TAB_RES - 1);
    t = xx - (float)i0;
}
NB_INLINE float2 tab_e(float alpha, float mu) {
    uint32_t r0, r1, y0, y1; float tr, ty;
    lerp_idx(sqrtf(fmaxf(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrtf(fmaxf(mu, 0.0f)), y0, y1, ty);
    float a = TAB(r0 * TAB_RES + y0) * (1.0f - ty) + TAB(r0 * TAB_RES + y1) * ty;
    float b = TAB(r1 * TAB_RES + y0) * (1.0f - ty) + TAB(r1 * TAB_RES + y1) * ty;
    float e = a * (1.0f - tr) + b * tr;
    const uint32_t ea = TAB_RES * TAB_RES;
    float eav = TAB(ea + r0) * (1.0f - tr) + TAB(ea + r1) * tr;
    return make_float2(e, eav);
}
NB_INLINE float table_lerp3(uint32_t s, uint32_t r0, uint32_t r1, uint32_t y0, uint32_t y1, uint32_t z0, uint32_t z1,
                            float tr, float ty, float tz) {
    uint32_t a = (r0 * TAB_RES + y0) * TAB_RES, b = (r0 * TAB_RES + y1) * TAB_RES;
    uint32_t c = (r1 * TAB_RES + y0) * TAB_RES, d = (r1 * TAB_RES + y1) * TAB_RES;
    float q0 = mixf(TAB(s + a + z0), TAB(s + a + z1), tz);
    float q1 = mixf(TAB(s + b + z0), TAB(s + b + z1), tz);
    float q2 = mixf(TAB(s + c + z0), TAB(s + c + z1), tz);
    float q3 = mixf(TAB(s + d + z0), TAB(s + d + z1), tz);
    return mixf(mixf(q0, q1, ty), mixf(q2, q3, ty), tr);
}
NB_INLINE float tab_s_ior(float alpha, float mu, float ior) {
    const uint32_t s = TAB_RES * TAB_RES + TAB_RES;
    uint32_t r0, r1, y0, y1, z0, z1; float tr, ty, tz;
    lerp_idx(sqrtf(fmaxf(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrtf(fmaxf(mu, 0.0f)), y0, y1, ty);
    lerp_idx(sqrtf(fabsf((ior - 1.0f) / (ior + 1.0f))), z0, z1, tz);
    return table_lerp3(s, r0, r1, y0, y1, z0, z1, tr, ty, tz);
}
NB_INLINE float3 energy_multiplier(float alpha, float mu, float3 fss) {
    float2 ee = tab_e(alpha, mu);
    float missing = (1.0f - ee.x) / ee.x;
    float f[3] = {fss.x, fss.y, fss.z};
    float out[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float fms = f[k] * ee.y / fmaxf(1.0f - f[k] * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return f3(out[0], out[1], out[2]);
}
NB_INLINE float2 tab_glass_e(float alpha, float mu, float eta) {
    const uint32_t OFF_GE = TAB_RES * TAB_RES + TAB_RES + TAB_RES * TAB_RES * TAB_RES;
    const uint32_t OFF_GE_INV = OFF_GE + TAB_RES * TAB_RES * TAB_RES;
    const uint32_t OFF_GE_AVG = OFF_GE_INV + TAB_RES * TAB_RES * TAB_RES;
    const uint32_t OFF_GE_INV_AVG = OFF_GE_AVG + TAB_RES * TAB_RES;
    uint32_t tbl = eta >= 1.0f ? OFF_GE : OFF_GE_INV;
    uint32_t tavg = eta >= 1.0f ? OFF_GE_AVG : OFF_GE_INV_AVG;
    uint32_t r0, r1, y0, y1, z0, z1; float tr, ty, tz;
    lerp_idx(sqrtf(fmaxf(alpha, 0.0f)), r0, r1, tr);
    lerp_idx(sqrtf(fmaxf(mu, 0.0f)), y0, y1, ty);
    lerp_idx(sqrtf(fabsf((eta - 1.0f) / (eta + 1.0f))), z0, z1, tz);
    float acc = table_lerp3(tbl, r0, r1, y0, y1, z0, z1, tr, ty, tz);
    float eav = mixf(mixf(TAB(tavg + r0 * TAB_RES + z0), TAB(tavg + r0 * TAB_RES + z1), tz),
                     mixf(TAB(tavg + r1 * TAB_RES + z0), TAB(tavg + r1 * TAB_RES + z1), tz), tr);
    return make_float2(clampf(acc, 1e-3f, 1.0f), clampf(eav, 1e-3f, 1.0f));
}
NB_INLINE float3 glass_energy_multiplier(float alpha, float mu, float eta, float3 tint_t) {
    if (alpha <= 1e-4f) return f3(1.0f);
    float2 ee = tab_glass_e(alpha, mu, eta);
    float missing = (1.0f - ee.x) / ee.x;
    float fss = fresnel_dielectric_fss(eta);
    float t[3] = {tint_t.x, tint_t.y, tint_t.z};
    float out[3];
#pragma unroll
    for (int k = 0; k < 3; k++) {
        float c = t[k] + (1.0f - t[k]) * fss;
        float fms = c * ee.y / fmaxf(1.0f - c * (1.0f - ee.y), 1e-6f);
        out[k] = 1.0f + fms * missing;
    }
    return f3(out[0], out[1], out[2]);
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
#define GUIDE_ROUGHNESS 0.075f

// The Principled closure as five fixed lobe slots in build order (coat, metal, glass, dielectric specular,
// diffuse) instead of a dynamically indexed lobe array: absent lobes have sw = 0 and every loop over the slots is
// unrolled, so the closure lives in registers (no local-memory stack frame). Same lobes, same order and the same
// arithmetic as metal_pt.metal / pathtracer.rs, so evaluation and sampling pick identical results.
#define S_COAT 0
#define S_METAL 1
#define S_GLASS 2
#define S_SPEC 3
#define S_DIFF 4
#define N_SLOTS 5
struct Closure {
    float sw[N_SLOTS];
    float alpha[4];     // GGX alpha (with filter-glossy blur) of the coat, metal, glass, specular slots
    float3 wt[N_SLOTS]; // lobe weights
    float3 n_coat, n_spec, n_diff;
    float3 metal_f0, glass_tint;
    float glass_eta, spec_eta;
    uint32_t n;         // number of present lobes
    float sw_sum;
    float3 emission, ng;
};
// Denoiser-guide accumulation (Cycles: diffuse-ish lobes' albedo, specular chains pass through).
struct Aov { float3 diff_alb; float3 spec_alb; float3 nsum; float sum_w; float nonspec_w; };

NB_INLINE void aov_clear(Aov &a) {
    a.diff_alb = f3(0.0f); a.spec_alb = f3(0.0f); a.nsum = f3(0.0f); a.sum_w = 0.0f; a.nonspec_w = 0.0f;
}

NB_INLINE void push_slot(Closure &c, int slot, float sw, float3 weight, float3 n, float3 albedo, float guide_alpha,
                         bool want_aov, Aov &aov) {
    if (sw > 0.0f) {
        c.sw[slot] = sw;
        c.wt[slot] = weight;
        c.n += 1;
        c.sw_sum += sw;
        if (want_aov) {
            // guide_alpha is GGX alpha, i.e. perceptual roughness squared.
            if (slot == S_DIFF || guide_alpha > GUIDE_ROUGHNESS * GUIDE_ROUGHNESS) {
                aov.diff_alb += albedo;
                aov.nonspec_w += sw;
            } else {
                aov.spec_alb += albedo;
            }
            aov.nsum += n * sw;
            aov.sum_w += sw;
        }
    }
}

// `metal_in` / `emission` are the material's values after image maps; an unlit surface is emission only.
// `glass_entry`: captured thickness attenuation applied to the glass tint on entry (front faces), else 1.
NB_INLINE Closure build_closure(const NbMatG &m, float3 base, float rough_in, float3 n, float3 ng,
                                float3 wi, bool backfacing, float blur, bool want_aov, Aov &aov, float metal_in,
                                float3 emission, bool unlit, float3 glass_entry) {
    Closure c;
#pragma unroll
    for (int k = 0; k < N_SLOTS; k++) { c.sw[k] = 0.0f; c.wt[k] = f3(0.0f); }
#pragma unroll
    for (int k = 0; k < 4; k++) c.alpha[k] = 1.0f;
    c.n = 0; c.sw_sum = 0.0f; c.emission = f3(0.0f); c.ng = ng;
    c.n_coat = n; c.n_spec = n; c.n_diff = n;
    c.metal_f0 = f3(1.0f); c.glass_tint = f3(1.0f); c.glass_eta = 1.0f; c.spec_eta = 1.0f;
    if (FC_HAS_TEXTURE && unlit) {
        c.emission = emission;
        return c;
    }
    float3 w = f3(1.0f);
    float rough = clampf(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float metallic_in = metal_in, ior_in = m.p1[1], trans_in = m.p1[2], coat_in = m.p1[3];

    float coat_w = fmaxf(coat_in, 0.0f);
    if (coat_w > WEIGHT_CUTOFF) {
        float3 cn = ensure_valid_specular_reflection(ng, wi, n);
        float cr = clampf(m.p2[0], 0.0f, 1.0f);
        float ca = cr * cr;
        float mu = fmaxf(dot(wi, cn), 0.0f);
        float f0 = f0_from_ior(COAT_IOR);
        float albedo = mixf(f0, 1.0f, tab_s_ior(ca, mu, COAT_IOR));
        float3 em = energy_multiplier(ca, mu, f3(fresnel_dielectric_fss(COAT_IOR)));
        float3 cw = w * coat_w;
        c.n_coat = cn;
        c.alpha[S_COAT] = fmaxf(ca, blur);
        push_slot(c, S_COAT, avg3(cw) * albedo, cw * em, cn, cw * albedo, ca, want_aov, aov);
        float a = coat_w * albedo;
        w = max3(w - w * a, f3(0.0f));
    }
    float3 emis = emission;
    if (!is_zero(emis)) c.emission = emis * w;

    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    c.n_spec = sn;
    float mu = fmaxf(dot(wi, sn), 0.0f);
    float3 cb = clamp3(base, 0.0f, 1.0f);

    float metallic = clampf(metallic_in, 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 fss = mix3(cb, f3(1.0f), 1.0f / 21.0f);
        float3 em = energy_multiplier(alpha0, mu, fss);
        float3 mw = w * metallic;
        float s = pow5(1.0f - mu);
        float3 alb = mix3(cb, f3(1.0f), s);
        c.metal_f0 = cb;
        c.alpha[S_METAL] = fmaxf(alpha0, blur);
        push_slot(c, S_METAL, avg3(mw) * avg3(alb), mw * em, sn, mw * alb, alpha0, want_aov, aov);
        w *= (1.0f - metallic);
    }

    float ior = fmaxf(ior_in, 1e-5f);
    float trans = clampf(trans_in, 0.0f, 1.0f);
    if (FC_HAS_TRANSMISSION && trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float3 tint_t = sqrt3(cb) * glass_entry;
        float eta = backfacing ? 1.0f / ior : ior;
        float3 em = glass_energy_multiplier(alpha0, mu, eta, tint_t);
        float refl = mixf(f0_from_ior(ior), 1.0f, tab_s_ior(alpha0, mu, fmaxf(ior, 1.0f / ior)));
        float alb = refl + (1.0f - refl) * avg3(tint_t);
        c.glass_tint = tint_t;
        c.glass_eta = eta;
        c.alpha[S_GLASS] = fmaxf(alpha0, blur);
        push_slot(c, S_GLASS, avg3(tw) * alb, tw * em, sn, tw * alb, alpha0, want_aov, aov);
        w *= (1.0f - trans);
    }

    if (fabsf(ior - 1.0f) > 1e-6f && maxc(w) > 0.0f) {
        float f0 = f0_from_ior(ior);
        float s = tab_s_ior(alpha0, mu, fmaxf(ior, 1.0f / ior));
        float albedo = mixf(f0, 1.0f, s);
        float3 em = energy_multiplier(alpha0, mu, f3(fresnel_dielectric_fss(ior)));
        // Multiscatter darkening em * E rides on the layer, as Cycles' closure_layer_albedo (pathtracer.rs).
        const float layer = albedo * em.x * tab_e(alpha0, mu).x;
        c.spec_eta = ior;
        c.alpha[S_SPEC] = fmaxf(alpha0, blur);
        push_slot(c, S_SPEC, avg3(w) * layer, w * em, sn, w * layer, alpha0, want_aov, aov);
        w = max3(w * (1.0f - layer), f3(0.0f));
    }

    float3 dw = max3(base, f3(0.0f)) * w;
    if (maxc(dw) > 0.0f) push_slot(c, S_DIFF, avg3(dw), dw, n, dw, 1.0f, want_aov, aov);
    return c;
}

// The guide pass only needs lobe sampling weights, normals and guide albedos (metal_pt.metal
// build_guide_closure): same lobe order and arithmetic as build_closure, four scalar ideal-lobe weights in lobe
// order instead of the dynamically indexed lobe array.
struct GuideClosure {
    float4 ideal_sw;
    float3 spec_n, diff_alb, spec_alb, nsum, emission;
    float sum_w, nonspec_w, eta, tint_mean;
};
NB_INLINE void push_guide(GuideClosure &g, uint32_t kind, float3 n, float alpha, float eta, float tint_mean, float sw,
                          float3 albedo) {
    if (sw <= 0.0f) return;
    if (kind == K_DIFFUSE || alpha > GUIDE_ROUGHNESS * GUIDE_ROUGHNESS) {
        g.diff_alb += albedo;
        g.nonspec_w += sw;
    } else {
        g.spec_alb += albedo;
        if (kind == K_COAT) g.ideal_sw.x = sw;
        else if (kind == K_METAL) g.ideal_sw.y = sw;
        else if (kind == K_GLASS) { g.ideal_sw.z = sw; g.eta = eta; g.tint_mean = tint_mean; }
        else g.ideal_sw.w = sw;
    }
    g.nsum += n * sw;
    g.sum_w += sw;
}
NB_INLINE GuideClosure build_guide_closure(const NbMatG &m, float3 base, float rough_in, float3 n, float3 ng, float3 wi,
                                           bool backfacing) {
    GuideClosure g;
    g.ideal_sw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    g.diff_alb = f3(0.0f); g.spec_alb = f3(0.0f); g.nsum = f3(0.0f); g.emission = f3(0.0f);
    g.sum_w = 0.0f; g.nonspec_w = 0.0f; g.eta = 1.0f; g.tint_mean = 1.0f;
    float3 w = f3(1.0f);
    float rough = clampf(rough_in, 0.0f, 1.0f);
    float alpha0 = rough * rough;
    float3 sn = ensure_valid_specular_reflection(ng, wi, n);
    g.spec_n = sn;
    float mu = fmaxf(dot(wi, sn), 0.0f);
    float coat_w = fmaxf(m.p1[3], 0.0f);
    if (coat_w > WEIGHT_CUTOFF) {
        float cr = clampf(m.p2[0], 0.0f, 1.0f);
        float ca = cr * cr;
        float f0 = f0_from_ior(COAT_IOR);
        float albedo = mixf(f0, 1.0f, tab_s_ior(ca, mu, COAT_IOR));
        float3 cw = w * coat_w;
        push_guide(g, K_COAT, sn, ca, COAT_IOR, 1.0f, avg3(cw) * albedo, cw * albedo);
        float a = coat_w * albedo;
        w = max3(w - w * a, f3(0.0f));
    }
    // Emission under the coat, as build_closure (round 14 guides stop at emitters).
    g.emission = v3(m.emis) * w;
    float3 cb = clamp3(base, 0.0f, 1.0f);
    float metallic = clampf(m.p1[0], 0.0f, 1.0f);
    if (metallic > WEIGHT_CUTOFF) {
        float3 mw = w * metallic;
        float s = pow5(1.0f - mu);
        float3 alb = mix3(cb, f3(1.0f), s);
        push_guide(g, K_METAL, sn, alpha0, 1.0f, avg3(cb), avg3(mw) * avg3(alb), mw * alb);
        w *= (1.0f - metallic);
    }
    float ior = fmaxf(m.p1[1], 1e-5f);
    float trans = clampf(m.p1[2], 0.0f, 1.0f);
    float refl = -1.0f;
    if (trans > WEIGHT_CUTOFF) {
        float3 tw = w * trans;
        float tint_mean = avg3(sqrt3(cb));
        float eta = backfacing ? 1.0f / ior : ior;
        refl = mixf(f0_from_ior(ior), 1.0f, tab_s_ior(alpha0, mu, fmaxf(ior, 1.0f / ior)));
        float alb = refl + (1.0f - refl) * tint_mean;
        push_guide(g, K_GLASS, sn, alpha0, eta, tint_mean, avg3(tw) * alb, tw * alb);
        w *= (1.0f - trans);
    }
    if (fabsf(ior - 1.0f) > 1e-6f && maxc(w) > 0.0f) {
        float albedo = refl >= 0.0f ? refl : mixf(f0_from_ior(ior), 1.0f, tab_s_ior(alpha0, mu, fmaxf(ior, 1.0f / ior)));
        albedo *= energy_multiplier(alpha0, mu, f3(fresnel_dielectric_fss(ior))).x * tab_e(alpha0, mu).x;
        push_guide(g, K_SPEC, sn, alpha0, ior, 1.0f, avg3(w) * albedo, w * albedo);
        w = max3(w * (1.0f - albedo), f3(0.0f));
    }
    float3 dw = max3(base, f3(0.0f)) * w;
    if (maxc(dw) > 0.0f) push_guide(g, K_DIFFUSE, n, 1.0f, 1.0f, 1.0f, avg3(dw), dw);
    return g;
}

// f*cos in xyz, pdf in w of one slot (`slot` is a compile-time constant at every call site).
NB_INLINE float4 eval_slot(const Closure &c, int slot, float3 wi, float3 wo, bool geo_trans) {
    if (slot == S_DIFF) {
        float3 n = c.n_diff;
        if (geo_trans) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float cc = dot(n, wo);
        if (cc <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return f4(c.wt[slot] * (cc * INV_PI_F), cc * INV_PI_F);
    }
    if (slot != S_GLASS) {
        float3 n = slot == S_COAT ? c.n_coat : c.n_spec;
        if (geo_trans) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float cni = dot(n, wi), cno = dot(n, wo);
        if (cni <= 0.0f || cno <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float3 h = safe_normalize(wi + wo);
        float chi = fmaxf(dot(h, wi), 0.0f);
        float3 f;
        if (slot == S_METAL) {
            float s = pow5(1.0f - chi);
            f = mix3(c.metal_f0, f3(1.0f), s);
        } else {
            f = f3(fresnel_dielectric(chi, slot == S_COAT ? COAT_IOR : c.spec_eta).x);
        }
        float alpha = ggx_alpha(c.alpha[slot]);
        float a2 = alpha * alpha;
        float d = ggx_d_at(n, h, a2);
        float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
        float common = d / cni * 0.25f;
        float pdf = common / (1.0f + li);
        float g = common / (1.0f + li + lo);
        return f4(c.wt[slot] * f * g, pdf);
    }
    float3 n = c.n_spec;
    float cni = dot(n, wi);
    if (cni <= 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float cno = dot(n, wo);
    bool is_trans = cno < 0.0f;
    if (is_trans != geo_trans) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float eta = c.glass_eta;
    float3 hu = is_trans ? -(wo * eta + wi) : (wi + wo);
    float hl = length(hu);
    if (hl <= 1e-12f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // As Cycles' bsdf_microfacet_eval (pathtracer.rs eval_lobe): no flip of H, no refraction-validity test, |cos|
    // in the Fresnel term.
    float3 h = hu / hl;
    float chi = dot(h, wi), cho = dot(h, wo);
    float fr = fresnel_dielectric(fabsf(chi), eta).x;
    float3 refl = f3(fr);
    float3 tr = c.glass_tint * (1.0f - fr);
    float pr = avg3(refl) / fmaxf(avg3(refl) + avg3(tr), 1e-12f);
    float alpha = ggx_alpha(c.alpha[S_GLASS]);
    float a2 = alpha * alpha;
    float d = ggx_d_at(n, h, a2);
    float li = ggx_lambda(cni, a2), lo = ggx_lambda(cno, a2);
    float common = d / cni * (is_trans ? (eta / hl) * (eta / hl) * fabsf(chi * cho) : 0.25f);
    float lobe_pdf = is_trans ? 1.0f - pr : pr;
    float pdf = common * lobe_pdf / (1.0f + li);
    float g = common / (1.0f + li + lo);
    return f4(c.wt[S_GLASS] * (is_trans ? tr : refl) * g, pdf);
}

NB_INLINE float4 eval_closure(const Closure &c, float3 wi, float3 wo) {
    bool geo_trans = dot(c.ng, wo) < 0.0f;
    float3 f = f3(0.0f);
    float pdf = 0.0f;
#pragma unroll
    for (int k = 0; k < N_SLOTS; k++) {
        if (k == S_GLASS && !FC_HAS_TRANSMISSION) continue;
        if (c.sw[k] > 0.0f) {
            float4 r = eval_slot(c, k, wi, wo, geo_trans);
            f += xyz(r);
            pdf += c.sw[k] * r.w;
        }
    }
    return f4(f, c.sw_sum > 0.0f ? pdf / c.sw_sum : 0.0f);
}

NB_INLINE bool sample_closure(const Closure &c, float3 wi, float4 u, float3 &wo, float3 &f, float &pdf, uint32_t &label) {
    if (c.n == 0 || c.sw_sum <= 0.0f) return false;
    // Same pick as the CPU loop: the first present lobe whose cumulative weight exceeds the target, else the last.
    float target = u.x * c.sw_sum;
    float acc = 0.0f;
    int li = -1, last = 0;
#pragma unroll
    for (int k = 0; k < N_SLOTS; k++) {
        if (c.sw[k] > 0.0f) {
            last = k;
            acc += c.sw[k];
            if (li < 0 && target < acc) li = k;
        }
    }
    if (li < 0) li = last;
    float3 n = li == S_COAT ? c.n_coat : (li == S_DIFF ? c.n_diff : c.n_spec);
    float3 t, b;
    make_frame(n, t, b);
    if (li == S_DIFF) {
        wo = to_world(sample_cos_hemisphere(u.y, u.z), t, b, n);
        label = L_DIFFUSE;
    } else {
        float3 wil = to_local(wi, t, b, n);
        if (wil.z <= 0.0f) return false;
        float3 hl = sample_vndf(wil, ggx_alpha(c.alpha[li]), u.y, u.z);
        float3 h = to_world(hl, t, b, n);
        float chi = dot(wi, h);
        if (chi <= 0.0f) return false;
        if (FC_HAS_TRANSMISSION && li == S_GLASS) {
            float2 fc = fresnel_dielectric(chi, c.glass_eta);
            float refl = fc.x;
            float tr = avg3(c.glass_tint * (1.0f - fc.x));
            float pr = refl / fmaxf(refl + tr, 1e-12f);
            if (u.w < pr) {
                wo = h * (2.0f * chi) - wi;
                label = L_GLOSSY;
            } else {
                float inv = 1.0f / c.glass_eta;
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
    if (!(e.w > 0.0f) || is_zero(xyz(e))) return false;
    f = xyz(e);
    pdf = e.w;
    return true;
}

// ------------------------------------------------------------------------------------------------
// World map (envmap.rs)
// ------------------------------------------------------------------------------------------------

NB_INLINE float2 dir_to_uv(float3 d) {
    float u = 0.5f - atan2f(d.y, d.x) / TAU_F;
    float v = 1.0f - atan2f(sqrtf(d.x * d.x + d.y * d.y), d.z) / PI_F;
    return make_float2(u - floorf(u), v);
}
NB_INLINE bool env_black() { return PP().env_strength <= 0.0f || PP().env_total <= 0.0f; }
NB_INLINE float3 env_texel(int i, int j) {
    int w = (int)PP().env_w, h = (int)PP().env_h;
    int ii = ((i % w) + w) % w;
    int jj = PP().env_solid == 2u ? ((j % h) + h) % h : min(max(j, 0), h - 1);
    return ENV_PX((uint32_t)(jj * w + ii));
}
NB_INLINE float3 env_eval(float3 d) {
    if (PP().env_solid == 1u) return v3(PP().env_solid_color) * PP().env_strength;
    float2 uv = dir_to_uv(d);
    uv.x -= PP().env_solid_color[3];
    uv.x -= floorf(uv.x);
    float x = uv.x * (float)PP().env_w - 0.5f;
    float y = (1.0f - uv.y) * (float)PP().env_h - 0.5f;
    float x0 = floorf(x), y0 = floorf(y);
    float fx = x - x0, fy = y - y0;
    int i0 = (int)x0, j0 = (int)y0;
    float3 a = env_texel(i0, j0), b = env_texel(i0 + 1, j0), cc = env_texel(i0, j0 + 1), e = env_texel(i0 + 1, j0 + 1);
    float3 top = a + (b - a) * fx;
    float3 bot = cc + (e - cc) * fx;
    return (top + (bot - top) * fy) * PP().env_strength;
}
NB_INLINE uint32_t find_cdf(uint32_t n, float u) {
    // largest i with cdf[i] <= u within [0, n-1]; cdf has n+1 entries
    uint32_t lo = 0, hi = n;
    while (lo + 1 < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (SEL_CDF(mid) <= u) lo = mid; else hi = mid;
    }
    return min(lo, n > 0 ? n - 1 : 0u);
}
NB_INLINE float env_pdf_texel(uint32_t i, uint32_t j) {
    uint32_t w = PP().env_w;
    float3 px = ENV_PX(j * w + i);
    float lum = fmaxf(0.2126f * px.x + 0.7152f * px.y + 0.0722f * px.z, 0.0f) + 1e-6f;
    return lum / PP().env_total; // exact solid-angle integral from EnvMap::sampling_integral
}
NB_INLINE float env_pdf(float3 d) {
    if (env_black()) return 0.0f;
    if (PP().env_solid == 1u) return 1.0f / (4.0f * PI_F);
    float2 uv = dir_to_uv(d);
    uv.x -= PP().env_solid_color[3];
    uv.x -= floorf(uv.x);
    uint32_t i = min((uint32_t)(uv.x * (float)PP().env_w), PP().env_w - 1);
    uint32_t j = min((uint32_t)((1.0f - uv.y) * (float)PP().env_h), PP().env_h - 1);
    return env_pdf_texel(i, j);
}
NB_INLINE bool env_sample(float u1, float u2, float coin, float3 &d, float3 &le, float &pdf) {
    if (env_black()) return false;
    if (PP().env_solid == 1u) {
        float z = 1.0f - 2.0f * u1;
        float r = sqrtf(fmaxf(1.0f - z * z, 0.0f));
        float phi = TAU_F * u2;
        d = f3(r * cosf(phi), r * sinf(phi), z);
        le = env_eval(d);
        pdf = 1.0f / (4.0f * PI_F);
        return true;
    }
    uint32_t w = PP().env_w, h = PP().env_h;
    // A single 24-bit draw cannot address every 8K texel, let alone
    // supply an alias decision too. Pick the axes independently, keeping
    // the sub-texel fractions for jitter and a separate draw for the coin.
    float sx = u1 * float(w), sy = u2 * float(h);
    uint32_t col = min(uint32_t(sx), w - 1u), row_index = min(uint32_t(sy), h - 1u);
    uint32_t idx = row_index * w + col;
    NbAlias e = ENV_ALIAS(idx);
    uint32_t k = coin < e.prob ? idx : e.alias;
    float fx = sx - float(col);
    u2 = sy - float(row_index);
    // Invert the Mapping rotation for source-to-world sampling.
    fx += PP().env_solid_color[3] * (float)w;
    uint32_t j = k / w;
    uint32_t i = k - j * w;
    // Linearly sample z using sin²(theta/2) from the nearer pole, as in EnvMap::sample.
    bool south = j >= h - j;
    uint32_t row = south ? h - 1u - j : j;
    float fy = south ? 1.0f - u2 : u2;
    float delta = 0.5f * PI_F / (float)h;
    float a = sinf((float)row * delta), b = sinf((float)(row + 1u) * delta);
    float q = clampf(a * a + fy * (b * b - a * a), 0.0f, 1.0f);
    float r = 2.0f * sqrtf(q * (1.0f - q));
    float z = (1.0f - 2.0f * q) * (south ? -1.0f : 1.0f);
    float phi = (0.5f - ((float)i + fx) / (float)w) * TAU_F;
    d = f3(r * cosf(phi), r * sinf(phi), z);
    pdf = env_pdf(d);
    le = env_eval(d);
    return true;
}

// ------------------------------------------------------------------------------------------------
// Lights
// ------------------------------------------------------------------------------------------------

NB_INLINE float rect_sample(float3 p, float3 cc, float3 axu, float lu, float3 axv, float lv, bool has_rand, float r1, float r2, float3 &out) {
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
#pragma unroll
    for (int k = 0; k < 4; k++) {
        float v = base[k] * diff[k];
        nz[k] = v / fmaxf(sqrtf(z0 * z0 * diff[k] * diff[k] + v * v), 1e-30f);
    }
    float g0 = acosf(clampf(-nz[0] * nz[1], -1.0f, 1.0f));
    float g1 = acosf(clampf(-nz[1] * nz[2], -1.0f, 1.0f));
    float g2 = acosf(clampf(-nz[2] * nz[3], -1.0f, 1.0f));
    float g3 = acosf(clampf(-nz[3] * nz[0], -1.0f, 1.0f));
    float b0 = nz[0], b1 = nz[2];
    float b0sq = b0 * b0;
    float k = TAU_F - g2 - g3;
    float s = g0 + g1 - k;
    out = cc;
    if (!(s > 1e-9f)) return 0.0f;
    if (has_rand) {
        float au = r1 * s + k;
        float fu = (cosf(au) * b0 - b1) / sinf(au);
        float cu = 1.0f / sqrtf(fu * fu + b0sq) * (fu > 0.0f ? 1.0f : -1.0f);
        cu = clampf(cu, -1.0f, 1.0f);
        float xu = -(cu * z0) / fmaxf(sqrtf(1.0f - cu * cu), 1e-7f);
        xu = clampf(xu, x0, x1);
        float z0sq = z0 * z0;
        float dd = sqrtf(xu * xu + z0sq);
        float h0 = y0 / sqrtf(dd * dd + y0 * y0);
        float h1 = y1 / sqrtf(dd * dd + y1 * y1);
        float hv = h0 + r2 * (h1 - h0);
        float hv2 = hv * hv;
        float yv = hv2 < 1.0f - 1e-6f ? (hv * dd) / sqrtf(1.0f - hv2) : y1;
        out = p + x * xu + y * yv + z * z0;
    }
    return 1.0f / s;
}
NB_INLINE bool rect_intersect(float3 o, float3 d, float3 cc, float3 u, float3 v, float lu, float lv, float3 n, float &t) {
    float dn = dot(d, n);
    if (dn >= 0.0f) return false;
    t = dot(cc - o, n) / dn;
    if (!(t > 0.0f)) return false;
    float3 q = o + d * t - cc;
    return fabsf(dot(q, u)) <= lu * 0.5f && fabsf(dot(q, v)) <= lv * 0.5f;
}

struct LightSample { float3 dir; float dist; float3 le; float pdf; bool mis; };

// Position-aware local irradiance light selection (PBR_PARITY round 14, pathtracer.rs light_local_weight /
// light_sel_pdf / select_light): per-point weights for up to MAX_LOCAL_LIGHTS selection entries (analytic lights,
// environment, emissive mesh group), mixed with a uniform floor; the global power CDF beyond that.
#define MAX_LOCAL_LIGHTS 16u
#define LIGHT_MIX_FLOOR 0.02f

// Local irradiance estimate [W/m^2] of selection entry `idx` at `p`; 0 only where its contribution is certainly 0
// (behind a one-sided rect light, strictly outside a spot cone).
NB_INLINE float light_local_weight(float3 p, uint32_t idx) {
    const NbParams &P = PP();
    if ((int)idx == P.env_entry) return P.env_irrad;
    if ((int)idx == P.mesh_entry) {
        float r = P.mesh_sphere[3];
        float d = fmaxf(length(v3(P.mesh_sphere) - p) - r, fmaxf(r, 0.25f));
        return P.mesh_power / (4.0f * PI_F * d * d);
    }
    // Compact record in constant memory (warp-uniform index: constant-cache broadcast).
    const NbLightW &l = P.lightw[idx];
    const float le = l.a[3];
    const uint32_t kind = (uint32_t)l.c[0];
    if (kind == 0u) {
        float3 c = v3(l.a), ln = v3(l.b);
        float dot_front = dot(p - c, ln);
        if (dot_front <= 0.0f) return 0.0f;
        float area = l.b[3];
        float3 to = c - p;
        float dist2 = dot(to, to);
        float d2 = fmaxf(dist2, 0.25f * area);
        float cos_e = fmaxf(dot_front / sqrtf(dist2 + 1e-12f), 0.05f);
        return le * area * cos_e / d2;
    }
    if (kind == 1u) {
        float3 lp = v3(l.a);
        float r = l.b[3];
        float3 to = lp - p;
        float dist2 = dot(to, to);
        float d2 = fmaxf(dist2, fmaxf(r * r, 1e-4f));
        float att = 1.0f;
        if (l.c[1] != 0.0f) {
            float dist = sqrtf(fmaxf(dist2, 1e-12f));
            float cs = dot(p - lp, v3(l.b)) / dist;
            if (r > 0.0f) {
                float sin_e = fminf(r / dist, 1.0f);
                float cos_e = sqrtf(fmaxf(1.0f - sin_e * sin_e, 0.0f));
                float sin_i = sqrtf(fmaxf(1.0f - cs * cs, 0.0f));
                cs = fminf(cs * cos_e + sin_i * sin_e, 1.0f);
            }
            float cos_half = l.c[2], smooth = l.c[3];
            if (smooth > 0.0f) {
                float t = clampf((cs - cos_half) / smooth, 0.0f, 1.0f);
                att = t * t * (3.0f - 2.0f * t);
            } else {
                att = cs > cos_half ? 1.0f : 0.0f;
            }
            if (att <= 0.0f) return 0.0f;
        }
        float intensity = r > 0.0f ? le * PI_F * r * r : le;
        return intensity * att / d2;
    }
    return le;  // sun
}

// Exact selection probability of entry `target` at `p` (must match select_light for unbiased MIS).
NB_COLD float light_sel_pdf(float3 p, uint32_t target) {
    const uint32_t n = PP().n_sel;
    if (n == 0u) return 0.0f;
    if (n > MAX_LOCAL_LIGHTS || PP().light_mode == 1u) return SEL_PDF(target);
    if (n == 1u) return light_local_weight(p, 0u) > 0.0f ? 1.0f : 0.0f;
    float sum_w = 0.0f, tw = 0.0f;
    uint32_t n_pos = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        float w = light_local_weight(p, i);
        if (w > 0.0f) {
            sum_w += w;
            n_pos += 1u;
            if (i == target) tw = w;
        }
    }
    if (sum_w <= 0.0f || n_pos == 0u || tw <= 0.0f) return 0.0f;
    return (1.0f - LIGHT_MIX_FLOOR) * (tw / sum_w) + LIGHT_MIX_FLOOR / (float)n_pos;
}

// Pick a selection entry at `p` with `u`; false when nothing can light `p`.
NB_COLD bool select_light(float3 p, float u, uint32_t &idx, float &psel) {
    const uint32_t n = PP().n_sel;
    if (n == 0u) return false;
    if (n > MAX_LOCAL_LIGHTS || PP().light_mode == 1u) {
        idx = find_cdf(n, u);
        psel = SEL_PDF(idx);
        return psel > 0.0f;
    }
    if (n == 1u) {
        idx = 0u;
        psel = 1.0f;
        return light_local_weight(p, 0u) > 0.0f;
    }
    // Two passes over the (cheap) weights instead of a local array.
    float sum_w = 0.0f;
    uint32_t n_pos = 0u, last_pos = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        float w = light_local_weight(p, i);
        if (w > 0.0f) {
            sum_w += w;
            n_pos += 1u;
            last_pos = i;
        }
    }
    if (sum_w <= 0.0f || n_pos == 0u) return false;
    const float inv_sum = (1.0f - LIGHT_MIX_FLOOR) / sum_w, floor_p = LIGHT_MIX_FLOOR / (float)n_pos;
    float acc = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float w = light_local_weight(p, i);
        if (w > 0.0f) {
            float prob = w * inv_sum + floor_p;
            acc += prob;
            if (u < acc || i == last_pos) {
                idx = i;
                psel = prob;
                return true;
            }
        }
    }
    return false;
}

NB_INLINE bool sample_light(float3 p, float4 u, LightSample &out) {
    uint32_t idx;
    float psel;
    if (!select_light(p, u.x, idx, psel)) return false;
    if ((int)idx == PP().env_entry) {
        float3 d, le; float pdf;
        if (!env_sample(u.y, u.z, u.w, d, le, pdf)) return false;
        out.dir = d; out.dist = NB_INF; out.le = le; out.pdf = pdf * psel; out.mis = true;
        return true;
    }
    if ((int)idx == PP().mesh_entry) {
        uint32_t nm = PP().n_mesh;
        if (nm == 0u) return false;
        float scaled = u.w * (float)nm;
        uint32_t bucket = min((uint32_t)scaled, nm - 1u);
        float rem = clampf(scaled - (float)bucket, 0.0f, 1.0f);
        NbAlias ae = MESH_ALIAS(bucket);
        uint32_t mi = rem < ae.prob ? bucket : ae.alias;
        const NbMeshL &ml = MESHL(mi);
        float pm = ml.pm;
        const NbTriV &tv = TRIV(ml.tri);
        float a = u.y, b = u.z;
        if (a + b > 1.0f) { a = 1.0f - a; b = 1.0f - b; }
        float3 q = v3(tv.v0) + v3(tv.e1) * a + v3(tv.e2) * b;
        float3 to = q - p;
        float d2 = dot(to, to);
        if (d2 <= 1e-12f) return false;
        float dist = sqrtf(d2);
        float3 dir = to / dist;
        float cos_l = fabsf(dot(v3(TRI(ml.tri).gn), dir));
        if (cos_l <= 1e-6f) return false;
        out.dir = dir; out.dist = dist; out.le = v3(ml.le); out.pdf = psel * pm / ml.area * d2 / cos_l; out.mis = true;
        // ml.le already accounts for constant alpha. Integrate textured
        // coverage at the sampled barycentrics without changing selection.
        if (FC_HAS_TEXTURE && has_mapped_alpha(TEXMAT(TRI(ml.tri).mat))) {
            out.le = out.le * (1.0f - texture_alpha(ml.tri, a, b));
        }
        return true;
    }
    const NbLightG &l = LIGHT(idx);
    if (l.kind == 0u) {
        float3 cc = v3(l.a), au = v3(l.b), av = v3(l.c), ln = v3(l.d);
        float lu = l.a[3], lv = l.b[3];
        if (dot(p - cc, ln) <= 0.0f) return false;
        float3 q;
        float pdf = rect_sample(p, cc, au, lu, av, lv, true, u.y, u.z, q);
        if (pdf <= 0.0f) return false;
        float3 to = q - p;
        float dist = length(to);
        if (dist <= 1e-7f) return false;
        out.dir = to / dist; out.dist = dist; out.le = v3(l.le); out.pdf = pdf * psel; out.mis = true;
        return true;
    }
    if (l.kind == 1u) {
        float3 lp = v3(l.a);
        float r = l.a[3];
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
        float dist = sqrtf(d2);
        float3 dir = to / dist;
        float3 le = v3(l.le);
        if (l.has_spot != 0u) {
            float cs = dot(-dir, v3(l.b));
            float cos_half = l.b[3], smooth = l.c[0];
            float att;
            if (smooth > 0.0f) {
                float t = clampf((cs - cos_half) / smooth, 0.0f, 1.0f);
                att = t * t * (3.0f - 2.0f * t);
            } else {
                att = cs > cos_half ? 1.0f : 0.0f;
            }
            if (att <= 0.0f) return false;
            le *= att;
        }
        float pdf = r > 0.0f ? pdf_area_fac * d2 / fmaxf(fabsf(dot(lightn, -dir)), 1e-6f) : d2;
        out.dir = dir; out.dist = dist; out.le = le; out.pdf = pdf * psel; out.mis = false;
        return true;
    }
    // sun
    float3 sd = v3(l.a);
    float cos_half = l.a[3];
    float3 dir = sd;
    if (cos_half < 0.999999f) {
        float z = mixf(1.0f, cos_half, u.y);
        float r = sqrtf(fmaxf(1.0f - z * z, 0.0f));
        float phi = TAU_F * u.z;
        dir = safe_normalize(to_world(f3(r * cosf(phi), r * sinf(phi), z), v3(l.b), v3(l.c), sd));
    }
    out.dir = dir; out.dist = NB_INF; out.le = v3(l.le); out.pdf = psel; out.mis = false;
    return true;
}

NB_INLINE void add_clamped(float3 &L, float3 cc, int bounce_for_clamp) {
    if (!finite3(cc)) return;
    if (bounce_for_clamp > 0) {
        float s = fabsf(cc.x) + fabsf(cc.y) + fabsf(cc.z);
        if (s > CLAMP_INDIRECT) cc *= CLAMP_INDIRECT / s;
    }
    L += cc;
}

NB_INLINE float3 xform_point(uint32_t obj, float3 p) {
    float4 r0 = OBJINV(obj * 3), r1 = OBJINV(obj * 3 + 1), r2 = OBJINV(obj * 3 + 2);
    return f3(r0.x * p.x + r0.y * p.y + r0.z * p.z + r0.w,
              r1.x * p.x + r1.y * p.y + r1.z * p.z + r1.w,
              r2.x * p.x + r2.y * p.y + r2.z * p.z + r2.w);
}
// Transform an object-space gradient covector to world space via transpose(objinv_3x3).
NB_INLINE float3 xform_grad(uint32_t obj, float3 g) {
    float4 r0 = OBJINV(obj * 3), r1 = OBJINV(obj * 3 + 1), r2 = OBJINV(obj * 3 + 2);
    return f3(r0.x * g.x + r1.x * g.y + r2.x * g.z,
              r0.y * g.x + r1.y * g.y + r2.y * g.z,
              r0.z * g.x + r1.z * g.y + r2.z * g.z);
}

NB_INLINE float3 shading_normal(const NbTriG &tri, float u, float v) {
    float3 gn = v3(tri.gn);
    float3 nraw = half3_to_float3(tri.n0) * (1.0f - u - v) + half3_to_float3(tri.n1) * u + half3_to_float3(tri.n2) * v;
    float nl = length(nraw);
    return nl > 1e-7f ? nraw / nl : gn;
}

NB_INLINE bool wants_ideal_guide(const NbMatG &m) {
    return m.base[3] <= GUIDE_ROUGHNESS && (m.p1[0] > 0.5f || m.p1[2] > 0.5f);
}

// Per-thread path state; path_step advances one segment (exactly the CPU tracer's loop body).
struct PathState {
    float3 o, d, tp, L, albedo, normal, aov_tp;
    float mis_pdf, min_ray_pdf, path_len, prim_depth;
    // Distance back along the ray to the last real scatter: alpha/null hits keep the MIS origin (PBR_PARITY Round 10).
    float mis_distance;
    float raster_depth;  // source depth fog: camera depth of the first accepted primary hit (< 0 until then)
    uint32_t bounce, n_diff, n_gloss, n_trans, n_transp, guard, skip_tri;
    bool camera_ray, terminate_next, aov_open;
};

NB_INLINE void path_init(PathState &st, float3 o, float3 d) {
    st.o = o; st.d = d;
    st.tp = f3(1.0f); st.L = f3(0.0f); st.albedo = f3(0.0f); st.normal = f3(0.0f); st.aov_tp = f3(1.0f);
    st.mis_pdf = 0.0f; st.min_ray_pdf = NB_FLT_MAX; st.path_len = 0.0f; st.prim_depth = 65000.0f;
    st.mis_distance = 0.0f;
    st.raster_depth = -1.0f;
    st.bounce = 0; st.n_diff = 0; st.n_gloss = 0; st.n_trans = 0; st.n_transp = 0; st.guard = 0;
    st.skip_tri = NO_TRI;
    st.camera_ray = true; st.terminate_next = false; st.aov_open = true;
}

// Source depth fog on a camera sample (three.js Fog / FogExp2: smoothstep between near and far, or
// 1 - exp(-(density z)^2)), z = camera-forward depth of the first accepted primary hit.
NB_INLINE float3 source_fog(const NbParams &P, float3 c, float z) {
    float a;
    if (P.fog[2] > 0.0f) {
        float dz = P.fog[2] * z;
        a = 1.0f - expf(-dz * dz);
    } else {
        float t = clampf((z - P.fog[0]) / fmaxf(P.fog[1] - P.fog[0], 1e-6f), 0.0f, 1.0f);
        a = t * t * (3.0f - 2.0f * t);
    }
    return c + (v3(P.fog_color) - c) * a;
}

NB_INLINE float vol_eq_pdf(float3 o, float3 d, float t_geo, float3 lp, float t) {
    float3 to_l = lp - o;
    float delta = dot(to_l, d);
    float d_sq = fmaxf(dot(to_l, to_l) - delta * delta, 1e-8f);
    float big_d = sqrtf(d_sq);
    float ta = atan2f(-delta, big_d);
    float tb = isfinite(t_geo) ? atan2f(t_geo - delta, big_d) : (0.5f * PI_F);
    float dt = tb - ta;
    if (dt <= 1e-6f) return 0.0f;
    float dist_sq = d_sq + (t - delta) * (t - delta);
    return big_d / (dt * dist_sq);
}

NB_INLINE bool sample_vol_distance(float3 o, float3 d, float t_geo, float u0, float u1, float &out_t, float3 &out_w) {
    const NbParams &P = PP();
    float3 sigma_t = v3(P.fog_color_density) * P.fog_color_density[3];
    float d_guide = avg3(sigma_t);
    if (d_guide <= 0.f) return false;
    float tr_guide = isfinite(t_geo) ? expf(-d_guide * t_geo) : 0.0f;
    float c_exp = 1.0f - tr_guide;
    if (c_exp <= 1e-7f) return false;

    uint32_t n_fin = 0u;
    for (uint32_t li = 0u; li < P.n_lights; li++) {
        uint32_t k = LIGHT(li).kind;
        if (k == 0u || k == 1u) n_fin += 1u;
    }
    float t_cap = isfinite(t_geo) ? (t_geo * (1.0f - 1e-5f)) : 1e9f;
    float t;
    if (n_fin == 0u || u0 < 0.5f) {
        t = clampf(-logf(fmaxf(1.0f - u1 * c_exp, 1e-7f)) / d_guide, fminf(1e-6f, t_cap), t_cap);
    } else {
        uint32_t pick = min((uint32_t)(((u0 - 0.5f) * 2.0f) * (float)n_fin), n_fin - 1u);
        uint32_t idx = 0u;
        float3 lp = f3(0.0f);
        for (uint32_t li = 0u; li < P.n_lights; li++) {
            const NbLightG &l = LIGHT(li);
            if (l.kind == 0u || l.kind == 1u) {
                if (idx == pick) { lp = v3(l.a); break; }
                idx += 1u;
            }
        }
        float3 to_l = lp - o;
        float delta = dot(to_l, d);
        float d_sq = fmaxf(dot(to_l, to_l) - delta * delta, 1e-8f);
        float big_d = sqrtf(d_sq);
        float ta = atan2f(-delta, big_d);
        float tb = isfinite(t_geo) ? atan2f(t_geo - delta, big_d) : (0.5f * PI_F);
        t = clampf(delta + big_d * tanf(ta + u1 * (tb - ta)), fminf(1e-6f, t_cap), t_cap);
    }
    float p_exp = d_guide * expf(-d_guide * t) / c_exp;
    float pdf_t;
    if (n_fin == 0u) {
        pdf_t = p_exp;
    } else {
        float eq_sum = 0.0f;
        for (uint32_t li = 0u; li < P.n_lights; li++) {
            const NbLightG &l = LIGHT(li);
            if (l.kind == 0u || l.kind == 1u) eq_sum += vol_eq_pdf(o, d, t_geo, v3(l.a), t);
        }
        pdf_t = 0.5f * p_exp + 0.5f * (eq_sum / (float)n_fin);
    }
    if (!(pdf_t > 1e-12f)) return false;
    out_t = t;
    out_w = (sigma_t * exp3(-sigma_t * t)) / pdf_t;
    return true;
}

NB_INLINE float filter_offset(float u) {
    float x = u * 1023.0f;
    uint32_t i = min((uint32_t)x, 1022u);
    float f = x - (float)i;
    return FTAB(i) * (1.0f - f) + FTAB(i + 1) * f;
}

// Use the same shutter time for the camera basis, field of view and thin lens.
// Interpolate the extents before scaling the pixel so a static lens stays bit-identical.
NB_INLINE float4 shutter_optics(const NbParams &p, float t) {
    const float end_w = p.right1[3], end_h = p.up1[3], end_radius = p.eye1[3];
    // Focal length is proportional to the inverse frustum slope.
    float w = p.half_w, h = p.half_h, r = p.aperture;
    if (w != end_w || h != end_h) {
        w = 1.0f / ((1.0f - t) / w + t / end_w);
        h = 1.0f / ((1.0f - t) / h + t / end_h);
    }
    if (r != end_radius) {
        if (r > 0.0f && end_radius > 0.0f) {
            float stop = (1.0f - t) / (p.half_w * r) + t / (end_w * end_radius);
            r = 1.0f / (w * stop);
        } else {
            r += t * (end_radius - r);
        }
    }
    return make_float4(w, h, r, p.focus + t * (p.fwd1[3] - p.focus));
}

// Primary ray for (frame pixel, sample), identical to the Metal `render` kernel.
NB_INLINE void gen_camera_ray(uint32_t px, uint32_t py, uint32_t si, Sampler &s, float3 &o, float3 &d) {
    const NbParams &P = PP();
    float W = film_w(P), H = film_h(P);
    float4 uc = next4(s);
    float fx = (float)px + 0.5f + filter_offset(uc.x);
    float fy = (float)py + 0.5f + filter_offset(uc.y);
    float sx = (2.0f * fx / W - 1.0f) * P.half_w;
    float sy = (1.0f - 2.0f * fy / H) * P.half_h;
    float3 eye = v3(P.eye), fwd = v3(P.fwd), right = v3(P.right), up = v3(P.up);
    float aperture = P.aperture, focus = P.focus;
    if (P.has_cam_motion != 0u) {
        float rt = to_unit(hash_u32(hash_combine(s.pixel_seed ^ 0x517cc1b7u, si)));
        float4 optics = shutter_optics(P, rt);
        sx = (2.0f * fx / W - 1.0f) * optics.x;
        sy = (1.0f - 2.0f * fy / H) * optics.y;
        aperture = optics.z;
        focus = optics.w;
        eye = mix3(eye, v3(P.eye1), rt);
        fwd = safe_normalize(mix3(fwd, v3(P.fwd1), rt));
        right = safe_normalize(mix3(right, v3(P.right1), rt));
        up = safe_normalize(cross(right, fwd));
    }
    float3 dir = safe_normalize(fwd + right * sx + up * sy);
    o = eye;
    d = dir;
    if (aperture > 0.0f) {
        float2 dd = sample_disk(uc.z, uc.w);
        float3 lens = right * (dd.x * aperture) + up * (dd.y * aperture);
        float ft = focus / fmaxf(dot(dir, fwd), 1e-6f);
        float3 pf = eye + dir * ft;
        o = eye + lens;
        d = safe_normalize(pf - o);
    }
}

struct HitG { bool hit; float t; float u; float v; uint32_t tri; };

// A next-event-estimation shadow ray: opaque blockers are tested from `o` (offset from the surface), alpha-
// transparent ones from `p` skipping `skip`; the caller adds `c * visibility`, clamped with `bclamp`. `transp` is
// the parent path's alpha-crossing count: the shadow ray may cross MAX_TRANSPARENT - transp more alpha layers.
struct ShadowReq { float3 o; float tmax; float3 d; float3 c; float3 p; uint32_t skip; int bclamp; uint32_t transp; };

// One path segment after its closest hit `h` (the CPU tracer's loop body, minus the shadow rays, which come back
// as requests: volume in-scattering `sv` and surface NEE `ss`). Returns false once the path has terminated (its
// result is in st.L / st.albedo / st.normal); otherwise st.o / st.d (/ st.skip_tri) hold the next ray.
NB_INLINE bool shade_step(PathState &st, Sampler &s, const HitG &h, ShadowReq &sv, bool &has_sv, ShadowReq &ss,
                          bool &has_ss) {
    const NbParams &P = PP();
    float3 o = st.o, d = st.d;
    float t_geo = h.hit ? h.t : NB_INF;

    float3 sigma_t = FC_HAS_VOLUME ? (v3(P.fog_color_density) * P.fog_color_density[3]) : f3(0.0f);
    bool has_vol = FC_HAS_VOLUME && (maxc(sigma_t) > 0.0f);

    if (!st.camera_ray) {
        for (uint32_t li = 0; li < P.n_lights; li++) {
            const NbLightG &l = LIGHT(li);
            if (l.kind != 0u) continue;
            float t;
            if (rect_intersect(o, d, v3(l.a), v3(l.b), v3(l.c), l.a[3], l.b[3], v3(l.d), t) && t < t_geo) {
                float3 dummy;
                float pdf_sa = rect_sample(o - d * st.mis_distance, v3(l.a), v3(l.b), l.a[3], v3(l.c), l.b[3], false,
                                           0.0f, 0.0f, dummy);
                float lp = pdf_sa * light_sel_pdf(o - d * st.mis_distance, li);
                float w = st.mis_pdf > 0.0f ? power_heuristic(st.mis_pdf, lp) : 1.0f;
                float3 clt = st.tp * v3(l.le) * w;
                if (has_vol) clt *= exp3(-sigma_t * t);
                add_clamped(st.L, clt, (int)st.bounce - 1);
            }
        }
    }

    if (has_vol) {
        if (!st.terminate_next) {
            float u0 = next1(s);
            float u1 = next1(s);
            float4 u_light = next4(s);
            float t_vol; float3 vol_w;
            if (sample_vol_distance(o, d, t_geo, u0, u1, t_vol, vol_w)) {
                float3 pv = o + d * t_vol;
                LightSample ls;
                if (sample_light(pv, u_light, ls)) {
                    if (ls.pdf > 0.0f && isfinite(ls.dist) && !is_zero(ls.le)) {
                        float3 tr_med = exp3(-sigma_t * ls.dist);
                        if (maxc(tr_med) > 1e-6f) {
                            float ph = hg_phase(dot(d, ls.dir), P.fog_anisotropy);
                            sv.o = pv;
                            sv.p = pv;
                            sv.d = ls.dir;
                            sv.tmax = ls.dist * (1.0f - 1e-4f);
                            sv.skip = NO_TRI;
                            sv.c = st.tp * vol_w * tr_med * ls.le * (ph / ls.pdf);
                            sv.bclamp = (int)st.bounce;
                            sv.transp = st.n_transp;
                            has_sv = true;
                        }
                    }
                }
            }
        }
        if (!isfinite(t_geo)) return false;
        float3 tr_geo = exp3(-sigma_t * t_geo);
        if (maxc(tr_geo) <= 1e-8f) return false;
        st.tp *= tr_geo;
    }

    if (!h.hit) {
        float3 le = (FC_HAS_EXT && st.camera_ray && P.camera_bg[3] > 0.0f) ? v3(P.camera_bg) : env_eval(d);
        if (FC_HAS_TEXTURE && st.camera_ray && P.tex_bg != NO_TRI) {
            // Camera-projected source background image (not a light probe).
            float k = fmaxf(dot(d, v3(P.fwd)), 1e-6f);
            le = xyz(sample_image(P.tex_bg, make_float2(0.5f + 0.5f * dot(d, v3(P.right)) / (k * P.half_w),
                                                        0.5f - 0.5f * dot(d, v3(P.up)) / (k * P.half_h))));
        }
        float w = 1.0f;
        if (!st.camera_ray && st.mis_pdf > 0.0f && P.env_entry >= 0) {
            w = power_heuristic(st.mis_pdf,
                                env_pdf(d) * light_sel_pdf(o - d * st.mis_distance, (uint32_t)P.env_entry));
        }
        add_clamped(st.L, st.tp * le * w, (int)st.bounce - 1);
        if (st.aov_open) st.albedo = st.aov_tp * min3(le, f3(1.0f));
        return false;
    }

    const NbTriG &tri = TRI(h.tri);
    const NbMatG &m = MAT(tri.mat);
    // A face of a coincident pair takes its exact surface point, so both faces see the same event.
    const uint32_t cflag = CONTACT_FLAG(h.tri);
    float3 p = cflag == 2u ? tri_point(h.tri, h.u, h.v) : o + d * h.t;
    st.path_len += h.t;
    float3 wi = -d;
    float3 gn = v3(tri.gn);
    bool backfacing = dot(gn, wi) < 0.0f;
    float3 ng = backfacing ? -gn : gn;
    float3 n = shading_normal(tri, h.u, h.v);

    if (FC_HAS_TRANSPARENT) {
        float transparency = FC_HAS_TEXTURE ? texture_alpha(h.tri, h.u, h.v) : m.p2[1];
        if (transparency > 0.0f) {
            float ua = next1(s);
            if (ua < transparency) {
                st.n_transp += 1;
                if (st.n_transp > MAX_TRANSPARENT) return false;  // Cycles transparent_max_bounces (round 14)
                st.mis_distance += h.t;
                if (cflag == 2u) {
                    // Null event on a coincident face: leaving it visits the partner next; entering offsets.
                    if (dot(gn, d) > 0.0f) {
                        st.o = p;
                        st.skip_tri = h.tri | CONTACT_SOURCE_BIT | EXACT_SURFACE_BIT |
                                      (source_in_alpha_as(h.tri) ? SOURCE_ALPHA_BIT : 0u);
                    } else {
                        st.o = offset_ray(p, dot(ng, d) >= 0.0f ? ng : -ng);
                        if (st.camera_ray) {
                            float advance = dot(st.o - p, d);
                            st.path_len += advance;
                            st.mis_distance += advance;
                        }
                        st.skip_tri = h.tri;
                    }
                } else {
                    st.o = p;
                    st.skip_tri = h.tri;
                }
                return true;
            }
        }
    }
    // The wavefront kernel restores path_len from mis_distance on camera rays.
    // Commit depth only after rejecting null hits; misses retain the sentinel.
    if (st.camera_ray) st.prim_depth = fminf(st.path_len, 65000.0f);
    if (FC_HAS_EXT && st.camera_ray && st.raster_depth < 0.0f && P.fog[3] > 0.0f)
        st.raster_depth = st.path_len * dot(d, v3(P.fwd));

    float3 base = v3(m.base);
    float rough = m.base[3];
    if (m.proc != 0u) {
        float3 co = xform_point(tri.obj, p);
        if ((m.flags & 1u) != 0u && st.min_ray_pdf >= 1.0f) {
            float4 hg = eval_height_grad(m, co);
            graph_from_fac(m, hg.x, base, rough);
            float strength = m.p2[2], distance = m.p2[3];
            float3 gw = xform_grad(tri.obj, f3(hg.y, hg.z, hg.w));
            float3 grad = gw - n * dot(gw, n);
            float3 nb = safe_normalize(n - grad * distance);
            n = safe_normalize(nb * strength + n * (1.0f - strength));
        } else {
            float hc = eval_height(m, co);
            graph_from_fac(m, hc, base, rough);
        }
    }
    float metal = m.p1[0];
    float3 emission = v3(m.emis);
    bool unlit = false;
    if (FC_HAS_TEXTURE) sample_surface(h.tri, h.u, h.v, base, rough, metal, emission, n, unlit);
    if (backfacing) n = -n;

    // Captured physical thickness (PBR_PARITY round 8, CPU pathtracer.rs): a smooth, fully transmissive
    // zero-thickness sheet reflects with Fresnel probability or passes straight through (no second refraction, no
    // medium); positive thickness tints the glass lobe once on entry.
    float3 glass_entry = f3(1.0f);
    if (FC_HAS_EXT && params.mat_thin != 0ull) {
        float4 th = MAT_THIN(tri.mat);
        if (th.w == 0.0f && m.p1[2] >= 0.999f && metal <= 0.001f && rough <= 0.001f && m.p1[3] <= 0.001f) {
            float3 sn = ensure_valid_specular_reflection(ng, wi, n);
            float f = fresnel_dielectric(fmaxf(dot(wi, sn), 0.0f), fmaxf(m.p1[1], 1.001f)).x;
            if (next1(s) < f) {
                float3 wo = safe_normalize(sn * (2.0f * dot(wi, sn)) - wi);
                if (dot(wo, ng) <= 0.0f) return false;
                st.d = wo;
                st.camera_ray = false;
                st.mis_pdf = 0.0f;
                st.mis_distance = 0.0f;
                st.bounce += 1;
                st.o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
            } else {
                st.tp *= base;
                st.o = offset_ray(p, dot(ng, d) >= 0.0f ? ng : -ng);
                st.mis_distance += h.t;
                if (st.camera_ray) {
                    float advance = dot(st.o - p, d);
                    st.path_len += advance;
                    st.mis_distance += advance;
                }
                st.n_transp += 1;
            }
            st.skip_tri = h.tri;
            return st.bounce < P.max_bounce && st.n_transp <= MAX_TRANSPARENT;
        }
        if (th.w >= 0.0f && !backfacing) glass_entry = xyz(th);
    }

    float blur_pdf = FILTER_GLOSSY * st.min_ray_pdf;
    float blur = blur_pdf < 1.0f ? sqrtf(1.0f - blur_pdf) * 0.5f : 0.0f;

    Aov aov;
    aov_clear(aov);
    Closure cl = build_closure(m, base, rough, n, ng, wi, backfacing, blur, st.aov_open, aov, metal, emission, unlit,
                               glass_entry);

    // Source-light replay (three.js AmbientLight without an environment): diffuse ambient on the camera-visible hit.
    const bool raster = FC_HAS_RASTER;
    if (raster && st.camera_ray && !unlit &&
        (P.raster_lighting[0] != 0.0f || P.raster_lighting[1] != 0.0f || P.raster_lighting[2] != 0.0f))
        add_clamped(st.L, st.tp * v3(P.raster_lighting) * base * (1.0f - metal) * (1.0f - m.p1[2]), (int)st.bounce - 1);
    const uint32_t rflags = raster ? (uint32_t)P.raster_lighting[3] : 0u;
    if (!is_zero(cl.emission) && ((rflags & 1u) == 0u || st.camera_ray)) {
        float w = 1.0f;
        if (!st.camera_ray && st.mis_pdf > 0.0f && P.mesh_entry >= 0) {
            uint32_t mli = TRI_TO_MESH(h.tri);
            if (mli != NO_TRI) {
                const NbMeshL &ml = MESHL(mli);
                float pm = ml.pm;
                float cos_l = fmaxf(fabsf(dot(gn, d)), 1e-6f);
                float dist = h.t + st.mis_distance;  // from the last real scatter
                float lp = light_sel_pdf(o - d * st.mis_distance, (uint32_t)P.mesh_entry) * pm / ml.area * dist * dist /
                           cos_l;
                w = power_heuristic(st.mis_pdf, lp);
            }
        }
        add_clamped(st.L, st.tp * cl.emission * w, (int)st.bounce - 1);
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
        float prob = fminf(sqrtf(maxc(st.tp)), 1.0f);
        if (prob <= 0.0f) return false;
        if (prob < 1.0f) {
            if (next1(s) >= prob) return false;
            st.tp *= 1.0f / prob;
        }
    }

    if (cl.n == 0) return false;

    // Source-light replay: rough opaque surfaces stop after traced direct light (full NEE weight, no continuation).
    const bool direct_only = (rflags & 2u) != 0u && rough > 0.075f && m.p1[2] <= WEIGHT_CUTOFF;
    float4 u_light = next4(s);
    float4 u_bsdf = next4(s);

    {
        LightSample ls;
        if (sample_light(p, u_light, ls)) {
            if (ls.pdf > 0.0f && !is_zero(ls.le)) {
                float4 fe = eval_closure(cl, wi, ls.dir);
                if (!is_zero(xyz(fe))) {
                    float3 tr_med = has_vol ? (isfinite(ls.dist) ? exp3(-sigma_t * ls.dist) : f3(0.0f)) : f3(1.0f);
                    if (maxc(tr_med) > 1e-6f) {
                        float w = ls.mis && !direct_only ? power_heuristic(ls.pdf, fe.w) : 1.0f;
                        ss.o = offset_ray(p, dot(ng, ls.dir) >= 0.0f ? ng : -ng);
                        ss.p = p;
                        ss.d = ls.dir;
                        ss.tmax = isfinite(ls.dist) ? ls.dist * (1.0f - 1e-4f) : NB_INF;
                        ss.skip = h.tri;
                        ss.c = st.tp * tr_med * xyz(fe) * ls.le * (w / ls.pdf);
                        ss.bclamp = (int)st.bounce;
                        ss.transp = st.n_transp;
                        has_ss = true;
                    }
                }
            }
        }
    }

    if (direct_only) return false;
    float3 wo, f; float pdf; uint32_t label;
    if (!sample_closure(cl, wi, u_bsdf, wo, f, pdf, label)) return false;
    st.tp *= f * (1.0f / pdf);
    if (maxc(st.tp) <= 0.0f || !isfinite(st.tp.x)) return false;
    st.bounce += 1;
    if (st.bounce > P.max_bounce) st.terminate_next = true;
    if (label == L_DIFFUSE) { st.n_diff += 1; if (st.n_diff > MAX_DIFFUSE) st.terminate_next = true; }
    else if (label == L_GLOSSY) { st.n_gloss += 1; if (st.n_gloss > MAX_GLOSSY) st.terminate_next = true; }
    else { st.n_trans += 1; if (st.n_trans > MAX_TRANSMISSION) st.terminate_next = true; }
    st.mis_pdf = pdf;
    st.min_ray_pdf = fminf(st.min_ray_pdf, pdf);
    st.camera_ray = false;
    // Continuation origin (pathtracer.rs trace_path, PBR_PARITY rounds 10-13):
    //  - leaving a coincident face toward its validated partner: exact point, the partner is the next event;
    //  - a dielectric near another surface, interior point: exact point, only the source triangle excluded;
    //  - anything else: the usual offset.
    uint32_t ptri;
    float pu, pv;
    if (cflag == 2u && dot(gn, wo) > 0.0f && partner_at(h.tri, p, ptri, pu, pv)) {
        st.o = p;
        st.skip_tri = h.tri | CONTACT_SOURCE_BIT | EXACT_SURFACE_BIT | (source_in_alpha_as(h.tri) ? SOURCE_ALPHA_BIT : 0u);
    } else if (cflag == 1u && m.p1[2] > WEIGHT_CUTOFF && h.tri <= SURFACE_TRI_MASK &&
               fminf(1.0f - h.u - h.v, fminf(h.u, h.v)) > 2e-7f) {
        st.o = tri_point(h.tri, h.u, h.v);
        st.skip_tri = h.tri | EXACT_SURFACE_BIT | (source_in_alpha_as(h.tri) ? SOURCE_ALPHA_BIT : 0u);
    } else {
        st.o = offset_ray(p, dot(ng, wo) >= 0.0f ? ng : -ng);
    }
    st.d = wo;
    st.mis_distance = 0.0f;
    return true;
}

// ------------------------------------------------------------------------------------------------
// Wavefront path records (one slot per path of a batch; see nb_wf.cu)
// ------------------------------------------------------------------------------------------------

struct WfRay { float4 o_skip; float4 d_len; };              // origin + skip tri (bits), direction + path length
struct WfState { float4 tp_mis; float4 aov_minpdf; uint4 meta; };
struct WfOut { float4 L; float4 alb_depth; float4 nrm; };   // L.w = 1 when the path was spawned
struct WfShadow { float4 o_tmax; float4 d_pid; float4 c_bclamp; float4 p_skip; };
#define WF_SHADOW_CTRL 64u

NB_INLINE void wf_pack_state(const PathState &st, const Sampler &s, uint32_t pixel_idx, WfRay &r, WfState &w) {
    r.o_skip = f4(st.o, __uint_as_float(st.skip_tri));
    // w: distance to the last real scatter. Equal to the path length while the camera ray only crossed alpha
    // layers, the one case that uses path_len (source fog depth).
    r.d_len = f4(st.d, st.mis_distance);
    w.tp_mis = f4(st.tp, st.mis_pdf);
    w.aov_minpdf = f4(st.aov_tp, st.min_ray_pdf);
    uint32_t z = (s.group & 0x3ffu) | ((st.guard & 0xffu) << 10) | ((st.bounce & 0xffu) << 18);
    uint32_t fl = (st.n_diff & 0x3fu) | ((st.n_gloss & 0x3fu) << 6) | ((st.n_trans & 0x3fu) << 12) |
                  ((st.n_transp & 0x3fu) << 18) | (st.camera_ray ? (1u << 24) : 0u) |
                  (st.terminate_next ? (1u << 25) : 0u) | (st.aov_open ? (1u << 26) : 0u);
    w.meta = make_uint4(pixel_idx, s.sample_index, z, fl);
}

NB_INLINE void wf_unpack_state(const WfRay &r, const WfState &w, PathState &st, Sampler &s, uint32_t &pixel_idx) {
    const NbParams &P = PP();
    pixel_idx = w.meta.x;
    uint32_t px = film_x(P, pixel_idx % P.width), py = film_y(P, pixel_idx / P.width);
    s = sampler_new(px, py, P.seed, w.meta.y);
    uint32_t z = w.meta.z, fl = w.meta.w;
    s.group = z & 0x3ffu;
    st.o = xyz(r.o_skip);
    st.skip_tri = __float_as_uint(r.o_skip.w);
    st.d = xyz(r.d_len);
    st.mis_distance = r.d_len.w;
    st.path_len = r.d_len.w;
    st.tp = xyz(w.tp_mis);
    st.mis_pdf = w.tp_mis.w;
    st.aov_tp = xyz(w.aov_minpdf);
    st.min_ray_pdf = w.aov_minpdf.w;
    st.guard = (z >> 10) & 0xffu;
    st.bounce = (z >> 18) & 0xffu;
    st.n_diff = fl & 0x3fu;
    st.n_gloss = (fl >> 6) & 0x3fu;
    st.n_trans = (fl >> 12) & 0x3fu;
    st.n_transp = (fl >> 18) & 0x3fu;
    st.camera_ray = ((fl >> 24) & 1u) != 0u;
    st.terminate_next = ((fl >> 25) & 1u) != 0u;
    st.aov_open = ((fl >> 26) & 1u) != 0u;
    st.L = f3(0.0f);
    st.albedo = f3(0.0f);
    st.normal = f3(0.0f);
    st.prim_depth = 65000.0f;
    st.raster_depth = -1.0f;
}

// Camera ray of wavefront path `pid` (sample index = batch sample start + pid / wf_nact, pixel = act_list[pid %
// wf_nact] or the slot itself). Bounce 0 builds the path here instead of in a generation pass that wrote 128 bytes
// of ray, state and output records per camera ray: the intersect kernel stores only the ray it traced (the shade
// kernel, compiled separately, takes that exact ray and rebuilds the sampler and state).
NB_INLINE void wf_camera_path(uint32_t pid, PathState &st, Sampler &s, uint32_t &pixel_idx) {
    const NbParams &P = PP();
    const uint32_t nact = params.wf_nact;
    const uint32_t slot = pid % nact;
    const uint32_t *act = (const uint32_t *)params.act_list;
    pixel_idx = act ? act[slot] : slot;
    const uint32_t px = film_x(P, pixel_idx % P.width), py = film_y(P, pixel_idx / P.width);
    const uint32_t si = P.sample_start + pid / nact;
    s = sampler_new(px, py, P.seed, si);
    float3 o, d;
    gen_camera_ray(px, py, si, s, o, d);
    path_init(st, o, d);
}
