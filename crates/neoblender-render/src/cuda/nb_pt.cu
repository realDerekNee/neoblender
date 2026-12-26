// NeoBlender OptiX programs (RT-core intersection). Shading lives in nb_device.h, shared with the wavefront CUDA
// kernels in nb_wf.cu.
//
// Raygen programs:
//   __raygen__render         megakernel: one thread per pixel, `sample_count` samples each (HB_CUDA_WAVEFRONT=0)
//   __raygen__wf_intersect   wavefront: closest hits of the queued paths of one bounce step
//   __raygen__wf_shadow      wavefront: visibility of the NEE shadow rays of one step, added to the path outputs
//   __raygen__guides         auxiliary ideal-specular denoiser guides (metal_pt.metal `ideal_guides`)
// Hit / miss programs: __closesthit__radiance, __anyhit__radiance, __miss__radiance (closest hits),
//                      __anyhit__shadow, __miss__shadow (transmittance).
//
// Two geometry acceleration structures, traced directly (no instance level): opaque triangles, and triangles whose
// material has alpha transparency (only those run any-hit programs).

#include <optix.h>
#include "nb_math.h"
#include "nb_shared.h"

extern "C" {
__constant__ NbLaunch params;
}

#include "nb_device.h"

// Radiance payload: p0 = primitive index (NO_TRI on a miss), p1 = t, p2 = u, p3 = v, p4 = skip tri (read by the
// transparent any-hit program).
NB_INLINE HitG trace_closest(OptixTraversableHandle gas, float3 o, float3 d, float tmin, float tmax,
                             uint32_t ray_flags, uint32_t skip_tri, uint32_t prim_base) {
    uint32_t p0 = NO_TRI, p1 = 0, p2 = 0, p3 = 0, p4 = skip_tri;
    optixTrace(gas, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255), ray_flags, 0, 1, 0, p0, p1, p2, p3, p4);
    HitG h;
    h.hit = p0 != NO_TRI;
    h.t = __uint_as_float(p1);
    h.u = __uint_as_float(p2);
    h.v = __uint_as_float(p3);
    h.tri = h.hit ? PRIM_TO_TRI(prim_base + p0) : NO_TRI;
    return h;
}

// Shader Execution Reordering: traverse, then regroup the threads of the launch by the material they hit (misses
// together) before shading, so warps shade one material at a time. Hit data comes straight from the hit object.
NB_INLINE HitG trace_closest_ser(OptixTraversableHandle gas, float3 o, float3 d) {
    optixTraverse(gas, o, d, 0.0f, NB_INF, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    HitG h;
    h.hit = optixHitObjectIsHit();
    uint32_t hint = 0;
    h.tri = NO_TRI;
    if (h.hit) {
        h.tri = PRIM_TO_TRI(optixHitObjectGetPrimitiveIndex());
        hint = 1u + (TRI(h.tri).mat & 0x7fu);
    }
    optixReorder(hint, 8);
    if (h.hit) {
        h.t = optixHitObjectGetRayTmax();
        h.u = __uint_as_float(optixHitObjectGetAttribute_0());
        h.v = __uint_as_float(optixHitObjectGetAttribute_1());
    } else {
        h.t = NB_INF;
        h.u = h.v = 0.0f;
    }
    return h;
}

// Closest hit over the opaque and the alpha-transparent acceleration structures, through one optixTrace call site:
// every site inlined into a raygen program is a continuation the OptiX compiler saves the live state around, and the
// guide pass, which inlines this twice next to its branch stack, compiled for seconds per variant with one site per
// case. Per structure the case picks the interval, whether any-hit filters candidates and what it rejects:
//  - exact-surface continuation of a transmissive scatter (EXACT_SURFACE_BIT): from tmin 0, the structure holding
//    the source triangle rejects exactly that triangle (any-hit forced on for the opaque one); neighbouring distinct
//    surfaces at zero distance stay eligible;
//  - after a transparent pass-through (`skip_tri` set): opaque from 1e-7, transparent with any-hit rejecting
//    `skip_tri` and hits closer than 1e-7, so thin gaps (e.g. 10 um) behind glass are never teleported across by an
//    origin offset;
//  - otherwise plain hardware closest hits.
NB_INLINE HitG closest_hit_raw(float3 o, float3 d, uint32_t skip_tri) {
    const bool exact = FC_HAS_TRANSMISSION && skip_tri != NO_TRI && (skip_tri & EXACT_SURFACE_BIT) != 0u;
#ifdef NB_MEGAKERNEL
    if (!exact && params.use_ser != 0u && !FC_HAS_TRANSPARENT && PP().n_opaque > 0u)
        return trace_closest_ser((OptixTraversableHandle)params.gas_opaque, o, d);
#endif
    const bool pass = !exact && FC_HAS_TRANSPARENT && skip_tri != NO_TRI;
    const bool src_alpha = exact && FC_HAS_TRANSPARENT && (skip_tri & SOURCE_ALPHA_BIT) != 0u;
    const uint32_t end = FC_HAS_TRANSPARENT && PP().has_transparent != 0u ? 2u : 1u;
    HitG out;
    out.hit = false;
    float tmax = NB_INF;
#pragma unroll 1
    for (uint32_t k = PP().n_opaque > 0u ? 0u : 1u; k < end; k++) {
        const bool transp = k == 1u;
        const bool filter = exact ? transp == src_alpha : pass && transp;
        const uint32_t flags = !filter ? OPTIX_RAY_FLAG_DISABLE_ANYHIT
                               : transp ? OPTIX_RAY_FLAG_NONE
                                        : OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
        const HitG h = trace_closest((OptixTraversableHandle)(transp ? params.gas_transp : params.gas_opaque), o, d,
                                     pass && !transp ? 1e-7f : 0.0f, tmax, flags, filter ? skip_tri : NO_TRI,
                                     transp ? PP().n_opaque : 0u);
        if (h.hit && h.t < tmax) {
            out = h;
            tmax = h.t;
        }
    }
    return out;
}

// Ordered contact events (PBR_PARITY round 13, pathtracer.rs beauty_hit): a ray leaving one face of a coincident
// dielectric / opaque pair first visits the partner at zero distance; and when the nearest hit is the opaque face of
// a pair while the ray crosses out of the dielectric, the dielectric face is the event (the positive-gap limit),
// independent of which of the two coincident triangles traversal reported.
NB_INLINE HitG closest_hit(float3 o, float3 d, uint32_t skip_tri) {
    if (skip_tri != NO_TRI && (skip_tri & CONTACT_SOURCE_BIT) != 0u) {
        const uint32_t src = skip_tri & SURFACE_TRI_MASK;
        uint32_t pt;
        float pu, pv;
        if (partner_at(src, o, pt, pu, pv) && dot(v3(TRI(src).gn), d) > 0.0f) {
            HitG h;
            h.hit = true;
            h.t = 0.0f;
            h.u = pu;
            h.v = pv;
            h.tri = pt;
            return h;
        }
    }
    HitG h = closest_hit_raw(o, d, skip_tri);
    if (h.hit && CONTACT_FLAG(h.tri) == 2u && MAT(TRI(h.tri).mat).p1[2] <= WEIGHT_CUTOFF) {
        uint32_t pt;
        float pu, pv;
        if (partner_at(h.tri, tri_point(h.tri, h.u, h.v), pt, pu, pv) && dot(d, v3(TRI(pt).gn)) > 0.0f) {
            h.tri = pt;
            h.u = pu;
            h.v = pv;
        }
    }
    return h;
}

// Only alpha transparency lets light through (glass blocks shadow rays, like Cycles).
// Opaque blockers use `so` (offset from surface); transparent surfaces trace from `p - d*1e-6` skipping
// `skip_tri` so coplanar glass resting on opaque geometry still attenuates shadows cleanly.
// `transp`: alpha layers the parent path already crossed; the shadow ray may cross MAX_TRANSPARENT - transp more
// (a zero budget still lets an unobstructed ray through).
NB_INLINE float shadow_tr(float3 p, float3 so, float3 d, float tmax, uint32_t skip_tri, uint32_t transp) {
    if (PP().n_opaque > 0u) {
        uint32_t vis = 0;
        optixTrace((OptixTraversableHandle)params.gas_opaque, so, d, 0.0f, tmax, 0.0f, OptixVisibilityMask(255),
                   OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
                   1, 1, 1, vis);
        if (vis == 0u) return 0.0f;
    }
    if (!FC_HAS_TRANSPARENT || PP().has_transparent == 0u) return 1.0f;
    float eps = 1e-6f;
    // Shadow payload: p0 = reached (miss sets 1), p1 = transmittance, p2 = crossings, p3 = skip tri.
    // Crossings start at the parent's count, so the any-hit limit (> MAX_TRANSPARENT) leaves the remaining budget.
    uint32_t reached = 0, trans = __float_as_uint(1.0f), crossings = transp < MAX_TRANSPARENT ? transp : MAX_TRANSPARENT,
             skip = skip_tri;
    optixTrace((OptixTraversableHandle)params.gas_transp, p - d * eps, d, 0.0f, isfinite(tmax) ? tmax + eps : NB_INF, 0.0f,
               OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 1, 1, 1, reached, trans, crossings, skip);
    if (reached == 0u) return 0.0f;
    return __uint_as_float(trans);
}

extern "C" __global__ void __closesthit__radiance() {
    float2 bc = optixGetTriangleBarycentrics();
    optixSetPayload_0(optixGetPrimitiveIndex());
    optixSetPayload_1(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_2(__float_as_uint(bc.x));
    optixSetPayload_3(__float_as_uint(bc.y));
}

extern "C" __global__ void __anyhit__radiance() {
    // Runs for transparent triangles of rays that skip the triangle they start on, and for every triangle of a
    // contact-continuation ray (closest_hit_raw forces it on the opaque structure).
    uint32_t skip = optixGetPayload_4();
    const uint32_t base =
        optixGetGASTraversableHandle() == (OptixTraversableHandle)params.gas_opaque ? 0u : PP().n_opaque;
    uint32_t tri = PRIM_TO_TRI(base + optixGetPrimitiveIndex());
    if (skip != NO_TRI && (skip & EXACT_SURFACE_BIT) != 0u) {
        // Exactly the source triangle; zero-distance hits on other triangles are real contacts.
        if (tri == (skip & SURFACE_TRI_MASK)) optixIgnoreIntersection();
        return;
    }
    if (tri == skip || optixGetRayTmax() <= 1e-7f) optixIgnoreIntersection();
}

extern "C" __global__ void __miss__radiance() { optixSetPayload_0(NO_TRI); }

extern "C" __global__ void __anyhit__shadow() {
    uint32_t tri = PRIM_TO_TRI(PP().n_opaque + optixGetPrimitiveIndex());
    if (tri == optixGetPayload_3()) optixIgnoreIntersection();
    float pass;
    if (FC_HAS_TEXTURE) {
        float2 bc = optixGetTriangleBarycentrics();
        pass = texture_alpha(tri, bc.x, bc.y);
    } else {
        pass = MAT(TRI(tri).mat).p2[1];
    }
    float trans = __uint_as_float(optixGetPayload_1()) * pass;
    uint32_t crossings = optixGetPayload_2() + 1u;
    optixSetPayload_1(__float_as_uint(trans));
    optixSetPayload_2(crossings);
    if (pass <= 0.0f || crossings > MAX_TRANSPARENT || trans < 1e-4f) {
        optixSetPayload_1(__float_as_uint(0.0f));
        optixTerminateRay();
    }
    optixIgnoreIntersection();
}

extern "C" __global__ void __miss__shadow() { optixSetPayload_0(1u); }

// The ideal-specular guide programs live in their own OptiX module (NB_GUIDES, compiled only for scenes with
// near-delta glass or mirrors), so the wavefront module holds just the trace programs and compiles fast.
#ifdef NB_GUIDES
// Auxiliary specular-only denoiser guide (PBR_PARITY round 14, pathtracer.rs specular_guide): deterministic
// expected-value splitting. At every alpha-blended or ideal dielectric interface the pass-through / Fresnel
// reflection branch goes on a small stack and the refracted / surface branch is followed, accumulating the exact
// probability-weighted albedo and normal of the first predominantly non-delta surfaces (no branching noise). Contact
// aware through closest_hit. Budget 32 rays, depth 12, throughput cutoffs 0.02 / 0.01 / 0.015, emitters and the
// environment clamped to 4.
struct GuideBranch {
    float3 o, d, tp;
    uint32_t skip, step;
};

// Traces its own camera hit, so the pass has a single closest_hit call site inside its sample loop.
NB_INLINE void specular_guide(float3 o, float3 d, float3 &alb, float3 &normal) {
    GuideBranch stack[6];
    uint32_t sp = 0u;
    float3 tp = f3(1.0f), nsum = f3(0.0f);
    uint32_t skip = NO_TRI, step = 0u;
    bool have_hit = false;
    HitG h;
    alb = f3(0.0f);
    for (uint32_t budget = 0u; budget < 32u; budget++) {
        if (!have_hit) {
            h = closest_hit(o, d, skip);
            have_hit = true;
        }
        bool pop = false;
        const float t_geo = h.hit ? h.t : NB_INF;
        if (step > 0u) {
            float t_lt = t_geo;
            bool lit = false;
            float3 le = f3(0.0f);
            for (uint32_t li = 0u; li < PP().n_lights; li++) {
                const NbLightG &l = LIGHT(li);
                if (l.kind != 0u) continue;
                float tl;
                if (rect_intersect(o, d, v3(l.a), v3(l.b), v3(l.c), l.a[3], l.b[3], v3(l.d), tl) && tl < t_lt) {
                    t_lt = tl;
                    le = v3(l.le);
                    lit = true;
                }
            }
            if (lit) {
                alb += tp * min3(le, f3(4.0f));
                pop = true;
            }
        }
        if (!pop && (!h.hit || step >= 12u)) {
            alb += tp * min3(env_eval(d), f3(4.0f));
            pop = true;
        }
        if (!pop) {
            const NbTriG &tri = TRI(h.tri);
            const NbMatG &m = MAT(tri.mat);
            const uint32_t cflag = CONTACT_FLAG(h.tri);
            const float3 p = cflag == 2u ? tri_point(h.tri, h.u, h.v) : o + d * h.t;
            const uint32_t src_bit = source_in_alpha_as(h.tri) ? SOURCE_ALPHA_BIT : 0u;
            float a_pass = 0.0f;
            if (FC_HAS_TRANSPARENT) a_pass = clampf(FC_HAS_TEXTURE ? texture_alpha(h.tri, h.u, h.v) : m.p2[1], 0.0f, 1.0f);
            const float a_surf = 1.0f - a_pass;
            if (a_pass > 1e-4f) {
                const uint32_t pass_skip =
                    h.tri | (cflag == 2u ? (CONTACT_SOURCE_BIT | EXACT_SURFACE_BIT | src_bit) : 0u);
                if (a_surf <= 1e-4f) {
                    o = p;
                    skip = pass_skip;
                    step += 1u;
                    have_hit = false;
                    continue;
                }
                const float3 pass_tp = tp * a_pass;
                if (maxc(pass_tp) >= 0.02f && sp < 6u) stack[sp++] = {p, d, pass_tp, pass_skip, step + 1u};
                tp *= a_surf;
            }
            if (maxc(tp) < 0.015f) {
                pop = true;
            } else {
                const float3 wi = -d, gn = v3(tri.gn);
                const bool backfacing = dot(gn, wi) < 0.0f;
                const float3 ng = backfacing ? -gn : gn;
                float3 n = shading_normal(tri, h.u, h.v);
                float3 base = v3(m.base);
                float rough = m.base[3];
                if (m.proc != 0u) {
                    float3 co = xform_point(tri.obj, p);
                    if ((m.flags & 1u) != 0u) {
                        float4 hg = eval_height_grad(m, co);
                        graph_from_fac(m, hg.x, base, rough);
                        float3 gw = xform_grad(tri.obj, f3(hg.y, hg.z, hg.w));
                        float3 grad = gw - n * dot(gw, n);
                        float3 nb = safe_normalize(n - grad * m.p2[3]);
                        n = safe_normalize(nb * m.p2[2] + n * (1.0f - m.p2[2]));
                    } else {
                        graph_from_fac(m, eval_height(m, co), base, rough);
                    }
                }
                if (backfacing) n = -n;
                const GuideClosure cl = build_guide_closure(m, base, rough, n, ng, wi, backfacing);
                const float spec_w = cl.sum_w - cl.nonspec_w;
                if (spec_w <= 0.0f || spec_w < 0.75f * cl.sum_w || maxc(cl.emission) > 0.0f) {
                    alb += tp * min3(cl.diff_alb + cl.emission, f3(4.0f));
                    nsum += safe_normalize(dot(cl.nsum, cl.nsum) > 0.0f ? cl.nsum : n) * avg3(tp);
                    pop = true;
                } else {
                    const float ci = fmaxf(dot(wi, cl.spec_n), 0.0f);
                    const float3 refl = cl.spec_n * (2.0f * ci) - wi;
                    const bool use_exact = (m.p1[2] > WEIGHT_CUTOFF && cflag >= 1u) || cflag == 2u;
                    const uint32_t nskip =
                        use_exact ? (h.tri | EXACT_SURFACE_BIT | CONTACT_SOURCE_BIT | src_bit) : NO_TRI;
                    const float3 next_tp = tp * cl.spec_alb;
                    float3 next_d = refl;
                    float3 cont_tp = next_tp;
                    bool follow = maxc(next_tp) >= 0.015f;
                    if (cl.ideal_sw.z > 0.0f) {  // the ideal glass lobe: split reflection / refraction
                        const float2 fc = fresnel_dielectric(ci, cl.eta);
                        const float pr = fc.x / fmaxf(fc.x + (1.0f - fc.x) * cl.tint_mean, 1e-12f);
                        if (fc.y > 0.0f) {
                            const float inv = 1.0f / cl.eta;
                            const float3 rr = safe_normalize(cl.spec_n * (ci * inv - fc.y) - wi * inv);
                            if (dot(ng, rr) < 0.0f) {
                                const float3 r_tp = next_tp * pr;
                                if (maxc(r_tp) >= 0.01f && sp < 6u) {
                                    const float3 ro = use_exact ? p : offset_ray(p, dot(ng, refl) >= 0.0f ? ng : -ng);
                                    stack[sp++] = {ro, refl, r_tp, nskip, step + 1u};
                                }
                                next_d = rr;
                                cont_tp = next_tp * (1.0f - pr);
                                follow = maxc(cont_tp) >= 0.015f;
                            }
                        }
                    }
                    if (follow) {
                        o = use_exact ? p : offset_ray(p, dot(ng, next_d) >= 0.0f ? ng : -ng);
                        d = next_d;
                        tp = cont_tp;
                        skip = nskip;
                        step += 1u;
                        have_hit = false;
                        continue;
                    }
                    pop = true;
                }
            }
        }
        if (pop) {
            if (sp == 0u) break;
            const GuideBranch &b = stack[--sp];
            o = b.o;
            d = b.d;
            tp = b.tp;
            skip = b.skip;
            step = b.step;
            have_hit = false;
        }
    }
    normal = dot(nsum, nsum) > 1e-12f ? safe_normalize(nsum) : f3(0.0f);
}

#endif  // NB_GUIDES

// The megakernel (HB_CUDA_WAVEFRONT=0, diagnostic) inlines the whole shading code, which makes the OptiX module
// several times slower to compile: it is built into a separate PTX (NB_MEGAKERNEL) that is only compiled on use.
#ifdef NB_MEGAKERNEL
// Megakernel path segment: closest hit, shading, then the NEE shadow rays (traced after BSDF sampling, so the
// closure is not live across any trace call).
NB_INLINE bool path_step(PathState &st, Sampler &s) {
    if (st.guard >= 64) return false;
    st.guard += 1;
    HitG h = closest_hit(st.o, st.d, st.skip_tri);
    st.skip_tri = NO_TRI;
    ShadowReq sv, ss;
    bool has_sv = false, has_ss = false;
    bool cont = shade_step(st, s, h, sv, has_sv, ss, has_ss);
    if (has_sv) {
        float vis = shadow_tr(sv.p, sv.o, sv.d, sv.tmax, sv.skip, sv.transp);
        if (vis > 0.0f) add_clamped(st.L, sv.c * vis, sv.bclamp);
    }
    if (has_ss) {
        float vis = shadow_tr(ss.p, ss.o, ss.d, ss.tmax, ss.skip, ss.transp);
        if (vis > 0.0f) add_clamped(st.L, ss.c * vis, ss.bclamp);
    }
    return cont;
}

extern "C" __global__ void __raygen__render() {
    const NbParams &P = PP();
    uint3 li = optixGetLaunchIndex();
    uint32_t px = li.x, py = li.y;
    if (px >= P.width || py >= P.height) return;
    float4 *acc_c = (float4 *)params.acc_c;
    float4 *acc_a = (float4 *)params.acc_a;
    float4 *acc_n = (float4 *)params.acc_n;
    uint32_t idx = py * P.width + px;
    px = film_x(P, px);
    py = film_y(P, py);
    float3 sc = f3(0.0f), sa = f3(0.0f), sn = f3(0.0f);
    float sum_lum2 = 0.0f, sum_depth = 0.0f, n_done = 0.0f;
    // The megakernel (HB_CUDA_WAVEFRONT=0) always takes every sample; adaptive sampling runs in the wavefront.
    {
        for (uint32_t k = 0; k < P.sample_count; k++) {
            uint32_t si = P.sample_start + k;
            Sampler s = sampler_new(px, py, P.seed, si);
            float3 o, d;
            gen_camera_ray(px, py, si, s, o, d);
            PathState st;
            path_init(st, o, d);
            while (path_step(st, s)) {}
            if (FC_HAS_EXT && P.fog[3] > 0.0f && st.raster_depth >= 0.0f) st.L = source_fog(P, st.L, st.raster_depth);
            sc += st.L; sa += st.albedo; sn += st.normal;
            float lum = lum3(st.L);
            sum_lum2 += lum * lum;
            sum_depth += st.prim_depth;
            n_done += 1.0f;
        }
    }
    // Scale only this launch's contribution, preserving the true path count.
    if (P.fwd[3] > 0.0f) {
        const float weight = P.fwd[3];
        sc *= weight; sa *= weight; sn *= weight;
        sum_lum2 *= weight; sum_depth *= weight;
    }
    if (P.sample_start == 0u) {
        acc_c[idx] = f4(sc, sum_lum2);
        acc_a[idx] = f4(sa, n_done);
        acc_n[idx] = f4(sn, sum_depth);
    } else if (n_done > 0.0f) {
        acc_c[idx] += f4(sc, sum_lum2);
        acc_a[idx] += f4(sa, n_done);
        acc_n[idx] += f4(sn, sum_depth);
    }
}

#endif  // NB_MEGAKERNEL

// ------------------------------------------------------------------------------------------------
// Wavefront: intersection and shadow steps (shading is the CUDA kernel wf_shade in nb_wf.cu)
// ------------------------------------------------------------------------------------------------

// Closest hits of the paths queued for step `params.wf_step`. A fixed-size launch walks the queue with a stride, so
// the launch size does not depend on the (device-side) queue length.
extern "C" __global__ void __raygen__wf_intersect() {
    const uint32_t step = params.wf_step;
    const uint32_t *ctrl = (const uint32_t *)params.wf_ctrl;
    // Step 0 traces every path of the batch from its camera ray (no queue, no stored ray).
    const uint32_t count = step == 0u ? params.wf_paths : ctrl[step];
    const uint32_t *q_in = (const uint32_t *)((step & 1u) ? params.wf_q1 : params.wf_q0);
    WfRay *rays = (WfRay *)params.wf_rays;
    float4 *hits = (float4 *)params.wf_hits;
    const uint32_t stride = optixGetLaunchDimensions().x;
    for (uint32_t i = optixGetLaunchIndex().x; i < count; i += stride) {
        uint32_t pid;
        float3 o, d;
        uint32_t skip;
        if (step == 0u) {
            pid = i;
            PathState st;
            Sampler s;
            uint32_t pixel_idx;
            wf_camera_path(pid, st, s, pixel_idx);
            o = st.o;
            d = st.d;
            skip = NO_TRI;
            // The shade kernel is compiled separately and could round the recomputed ray differently: it shades
            // with exactly the ray traced here.
            rays[pid].o_skip = f4(o, __uint_as_float(NO_TRI));
            rays[pid].d_len = f4(d, 0.0f);
        } else {
            pid = q_in[i];
            WfRay r = rays[pid];
            o = xyz(r.o_skip);
            d = xyz(r.d_len);
            skip = __float_as_uint(r.o_skip.w);
        }
        HitG h = closest_hit(o, d, skip);
        hits[pid] = h.hit ? make_float4(h.t, h.u, h.v, __uint_as_float(h.tri))
                          : make_float4(NB_INF, 0.0f, 0.0f, __uint_as_float(NO_TRI));
    }
}

// Visibility of the shadow rays emitted by wf_shade at step `params.wf_step`; visible contributions are added to
// their path's output.
extern "C" __global__ void __raygen__wf_shadow() {
    const uint32_t step = params.wf_step;
    const uint32_t *ctrl = (const uint32_t *)params.wf_ctrl;
    const uint32_t count = ctrl[WF_SHADOW_CTRL + step];
    const WfShadow *sh = (const WfShadow *)params.wf_shadows;
    WfOut *outs = (WfOut *)params.wf_outs;
    const uint32_t stride = optixGetLaunchDimensions().x;
    for (uint32_t i = optixGetLaunchIndex().x; i < count; i += stride) {
        WfShadow r = sh[i];
        // c_bclamp.w: bounce for the clamp in the low 8 bits, the parent's alpha-crossing count above.
        const uint32_t counts = __float_as_uint(r.c_bclamp.w);
        float vis = shadow_tr(xyz(r.p_skip), xyz(r.o_tmax), xyz(r.d_pid), r.o_tmax.w, __float_as_uint(r.p_skip.w),
                              counts >> 8);
        if (vis > 0.0f) {
            float3 c = xyz(r.c_bclamp) * vis;
            float3 l = f3(0.0f);
            add_clamped(l, c, (int)(counts & 0xffu));
            uint32_t pid = __float_as_uint(r.d_pid.w);
            float *L = (float *)&outs[pid].L;
            if (l.x != 0.0f) atomicAdd(L + 0, l.x);
            if (l.y != 0.0f) atomicAdd(L + 1, l.y);
            if (l.z != 0.0f) atomicAdd(L + 2, l.z);
        }
    }
}

#ifdef NB_GUIDES
// Auxiliary pass after color accumulation and before denoising, only for scenes with near-delta glass or
// mirrors (metal_pt.metal `ideal_guides`). Updates only guide RGB; sample count and depth stay unchanged.
extern "C" __global__ void __raygen__guides() {
    const NbParams &P = PP();
    uint3 li = optixGetLaunchIndex();
    if (li.x >= P.width || li.y >= P.height) return;
    float4 *acc_a = (float4 *)params.acc_a;
    float4 *acc_n = (float4 *)params.acc_n;
    float W = film_w(P), H = film_h(P);
    const uint32_t fx0 = film_x(P, li.x), fy0 = film_y(P, li.y);
    float sx = (2.0f * ((float)fx0 + 0.5f) / W - 1.0f) * P.half_w;
    float sy = (1.0f - 2.0f * ((float)fy0 + 0.5f) / H) * P.half_h;
    float3 o = v3(P.eye);
    float3 d = safe_normalize(v3(P.fwd) + v3(P.right) * sx + v3(P.up) * sy);
    HitG center = closest_hit(o, d, NO_TRI);
    if (!center.hit || !wants_ideal_guide(MAT(TRI(center.tri).mat))) return;
    float3 sa = f3(0.0f), sn = f3(0.0f);
    for (uint32_t si = 0u; si < P.sample_count; ++si) {
        // Coherent low-discrepancy camera filter / lens samples (shared table, see cuda_pt.rs guide_random).
        const float4 *random = (const float4 *)params.guide_random + si * 34u;
        float4 uc = __ldg(random);
        float fx = (float)fx0 + 0.5f + filter_offset(uc.x);
        float fy = (float)fy0 + 0.5f + filter_offset(uc.y);
        sx = (2.0f * fx / W - 1.0f) * P.half_w;
        sy = (1.0f - 2.0f * fy / H) * P.half_h;
        float3 eye = v3(P.eye), fwd = v3(P.fwd), right = v3(P.right), up = v3(P.up);
        float aperture = P.aperture, focus = P.focus;
        if (P.has_cam_motion != 0u) {
            float rt = __ldg(random + 1).x;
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
        d = safe_normalize(fwd + right * sx + up * sy);
        o = eye;
        if (aperture > 0.0f) {
            float2 dd = sample_disk(uc.z, uc.w);
            float3 lens = right * (dd.x * aperture) + up * (dd.y * aperture);
            float ft = focus / fmaxf(dot(d, fwd), 1e-6f);
            float3 pf = eye + d * ft;
            o = eye + lens;
            d = safe_normalize(pf - o);
        }
        float3 alb, nrm;
        specular_guide(o, d, alb, nrm);
        sa += alb; sn += nrm;
    }
    uint32_t idx = li.y * P.width + li.x;
    float scale = acc_a[idx].w / (float)P.sample_count;
    float4 a = acc_a[idx], n = acc_n[idx];
    acc_a[idx] = make_float4(sa.x * scale, sa.y * scale, sa.z * scale, a.w);
    acc_n[idx] = make_float4(sn.x * scale, sn.y * scale, sn.z * scale, n.w);
}
#endif  // NB_GUIDES
