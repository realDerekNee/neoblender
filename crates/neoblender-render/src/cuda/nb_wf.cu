// Wavefront CUDA kernels of the NVIDIA path tracer (the intersection and shadow steps are OptiX raygen programs in
// nb_pt.cu), plus the resolve kernels feeding the denoisers. Same structure as the Metal wavefront
// (metal_pt.metal wf_*): every bounce step is intersect -> shade -> shadow over a compacted queue of live paths, so
// the shading kernel never holds path state across a trace call and the RT cores see short, coherent launches.
//
// Launch parameters come from the `params` constant (NbLaunch) the host copies into this module before a batch.
#include "nb_math.h"
#include "nb_shared.h"

extern "C" {
__constant__ NbLaunch params;
}

#include "nb_device.h"

NB_INLINE uint32_t lane_id() { return threadIdx.x & 31u; }

// Warp-aggregated append: returns this lane's slot for `n` (0..2) items in the queue counted by *counter.
NB_INLINE uint32_t warp_append(uint32_t *counter, uint32_t n0, uint32_t n1) {
    const uint32_t lane = lane_id();
    const uint32_t lt = (1u << lane) - 1u;
    uint32_t b0 = __ballot_sync(0xffffffffu, n0 != 0u);
    uint32_t b1 = __ballot_sync(0xffffffffu, n1 != 0u);
    uint32_t total = __popc(b0) + __popc(b1);
    uint32_t base = 0;
    if (lane == 0 && total) base = atomicAdd(counter, total);
    base = __shfl_sync(0xffffffffu, base, 0);
    return base + __popc(b0 & lt) + __popc(b1 & lt);
}

// Shading of the paths queued for `step` (their closest hits are in wf_hits): radiance into the outputs, NEE
// shadow rays into the shadow queue of this step, live paths into the next step's queue.
// Step 0 shades every path of the batch: its camera ray is recomputed (wf_camera_path) and its output record
// initialised here, so there is no separate camera-ray pass.
extern "C" __global__ void wf_shade(uint32_t step) {
    uint32_t *ctrl = (uint32_t *)params.wf_ctrl;
    const uint32_t count = step == 0u ? params.wf_paths : ctrl[step];
    const uint32_t *q_in = (const uint32_t *)((step & 1u) ? params.wf_q1 : params.wf_q0);
    uint32_t *q_out = (uint32_t *)((step & 1u) ? params.wf_q0 : params.wf_q1);
    WfRay *rays = (WfRay *)params.wf_rays;
    WfState *states = (WfState *)params.wf_states;
    const float4 *hits = (const float4 *)params.wf_hits;
    WfOut *outs = (WfOut *)params.wf_outs;
    WfShadow *shadows = (WfShadow *)params.wf_shadows;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i0 = tid - lane_id(); i0 < count; i0 += stride) {
        uint32_t i = i0 + lane_id();
        bool alive = false, has_sv = false, has_ss = false;
        uint32_t pid = 0;
        ShadowReq sv, ss;
        if (i < count) {
            PathState st;
            Sampler s;
            uint32_t pixel_idx;
            if (step == 0u) {
                pid = i;
                wf_camera_path(pid, st, s, pixel_idx);
                const WfRay r = rays[pid];  // the exact ray __raygen__wf_intersect traced
                st.o = xyz(r.o_skip);
                st.d = xyz(r.d_len);
                outs[pid].L = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
                outs[pid].alb_depth = make_float4(0.0f, 0.0f, 0.0f, 65000.0f);
                outs[pid].nrm = make_float4(0.0f, 0.0f, 0.0f, -1.0f);  // w: source fog depth (< 0: none)
            } else {
                pid = q_in[i];
                wf_unpack_state(rays[pid], states[pid], st, s, pixel_idx);
            }
            if (st.guard < 64u) {
                st.guard += 1u;
                float4 hv = hits[pid];
                HitG h;
                h.tri = __float_as_uint(hv.w);
                h.hit = h.tri != NO_TRI;
                h.t = hv.x;
                h.u = hv.y;
                h.v = hv.z;
                bool was_open = st.aov_open, was_camera = st.camera_ray;
                st.skip_tri = NO_TRI;
                alive = shade_step(st, s, h, sv, has_sv, ss, has_ss);
                if (!is_zero(st.L)) {
                    float4 L = outs[pid].L;
                    outs[pid].L = make_float4(L.x + st.L.x, L.y + st.L.y, L.z + st.L.z, L.w);
                }
                if (was_open) {
                    float depth = outs[pid].alb_depth.w;
                    if (was_camera) depth = st.prim_depth;
                    outs[pid].alb_depth = f4(st.albedo, depth);
                    // Full 16-byte store (a partial one costs the early bounces ~50%); only the extended kernels keep
                    // w, the source-fog depth.
                    outs[pid].nrm = f4(st.normal, FC_HAS_EXT ? outs[pid].nrm.w : -1.0f);
                }
                if (FC_HAS_EXT && st.raster_depth >= 0.0f) outs[pid].nrm.w = st.raster_depth;
                if (alive) {
                    WfRay r;
                    WfState w;
                    wf_pack_state(st, s, pixel_idx, r, w);
                    rays[pid] = r;
                    states[pid] = w;
                }
            }
        }
        uint32_t sslot = warp_append(ctrl + WF_SHADOW_CTRL + step, has_sv ? 1u : 0u, has_ss ? 1u : 0u);
        if (has_sv) {
            WfShadow r;
            r.o_tmax = f4(sv.o, sv.tmax);
            r.d_pid = f4(sv.d, __uint_as_float(pid));
            r.c_bclamp = f4(sv.c, __uint_as_float(((uint32_t)sv.bclamp & 0xffu) | (sv.transp << 8)));
            r.p_skip = f4(sv.p, __uint_as_float(sv.skip));
            shadows[sslot++] = r;
        }
        if (has_ss) {
            WfShadow r;
            r.o_tmax = f4(ss.o, ss.tmax);
            r.d_pid = f4(ss.d, __uint_as_float(pid));
            r.c_bclamp = f4(ss.c, __uint_as_float(((uint32_t)ss.bclamp & 0xffu) | (ss.transp << 8)));
            r.p_skip = f4(ss.p, __uint_as_float(ss.skip));
            shadows[sslot] = r;
        }
        uint32_t aslot = warp_append(ctrl + step + 1u, alive ? 1u : 0u, 0u);
        if (alive) q_out[aslot] = pid;
    }
}

// Class A of the two interleaved halves of the sample sequence (crate::adaptive::is_class_a).
NB_INLINE bool is_class_a(uint32_t sample) { return (__popc(sample & 0xaaaaaaaau) & 1u) != 0u; }

// Sum the batch's path outputs into the accumulation buffers (Metal wf_resolve), one thread per batch pixel. With
// adaptive sampling also the class-A radiance into acc_h.
extern "C" __global__ void wf_resolve() {
    const NbParams &P = PP();
    const uint32_t nact = params.wf_nact;
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nact) return;
    const uint32_t *act = (const uint32_t *)params.act_list;
    const uint32_t idx = act ? act[j] : j;
    const WfOut *outs = (const WfOut *)params.wf_outs;
    float4 *acc_c = (float4 *)params.acc_c;
    float4 *acc_a = (float4 *)params.acc_a;
    float4 *acc_n = (float4 *)params.acc_n;
    float4 *acc_h = (float4 *)params.acc_h;
    float3 sc = f3(0.0f), sa = f3(0.0f), sn = f3(0.0f), sh = f3(0.0f);
    float sum_lum2 = 0.0f, sum_depth = 0.0f, n_done = 0.0f;
    for (uint32_t k = 0u; k < P.sample_count; k++) {
        const WfOut &o = outs[k * nact + j];
        float4 L = o.L;
        if (L.w > 0.5f) {
            float3 c = xyz(L);
            if (FC_HAS_EXT && P.fog[3] > 0.0f && o.nrm.w >= 0.0f) c = source_fog(P, c, o.nrm.w);
            sc += c;
            if (is_class_a(P.sample_start + k)) sh += c;
            sa += xyz(o.alb_depth);
            sn += xyz(o.nrm);
            sum_depth += o.alb_depth.w;
            float lum = lum3(c);
            sum_lum2 += lum * lum;
            n_done += 1.0f;
        }
    }
    // One launch may contain only part of the interval. Keep n_done exact.
    if (P.fwd[3] > 0.0f) {
        const float weight = P.fwd[3];
        sc *= weight; sa *= weight; sn *= weight; sh *= weight;
        sum_lum2 *= weight; sum_depth *= weight;
    }
    if (P.sample_start == 0u) {
        acc_c[idx] = f4(sc, sum_lum2);
        acc_a[idx] = f4(sa, n_done);
        acc_n[idx] = f4(sn, sum_depth);
        if (acc_h) acc_h[idx] = f4(sh, 0.0f);
    } else if (n_done > 0.0f) {
        float4 a = acc_c[idx], b = acc_a[idx], c = acc_n[idx];
        acc_c[idx] = make_float4(a.x + sc.x, a.y + sc.y, a.z + sc.z, a.w + sum_lum2);
        acc_a[idx] = make_float4(b.x + sa.x, b.y + sa.y, b.z + sa.z, b.w + n_done);
        acc_n[idx] = make_float4(c.x + sn.x, c.y + sn.y, c.z + sn.z, c.w + sum_depth);
        if (acc_h) {
            float4 h = acc_h[idx];
            acc_h[idx] = make_float4(h.x + sh.x, h.y + sh.y, h.z + sh.z, h.w);
        }
    }
}

// Adaptive sampling, step 1 (crate::adaptive::pixel_error): a pixel's own convergence. Pixels that already
// stopped (acc_h.w != 0) stay converged.
extern "C" __global__ void nb_adapt_check(const float4 *__restrict__ acc_c, const float4 *__restrict__ acc_a,
                                          const float4 *__restrict__ acc_h, uint8_t *__restrict__ own, uint32_t npx,
                                          float threshold) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npx) return;
    float4 h = acc_h[i];
    if (h.w != 0.0f) {
        own[i] = 1u;
        return;
    }
    float4 c = acc_c[i];
    float k = 1.0f / fmaxf(acc_a[i].w, 1.0f);
    float diff = fabsf(c.x - 2.0f * h.x) + fabsf(c.y - 2.0f * h.y) + fabsf(c.z - 2.0f * h.z);
    float intensity = fmaxf((c.x + c.y + c.z) * k, 0.0f);
    own[i] = diff * k / (1e-4f + sqrtf(intensity)) < threshold ? 1u : 0u;
}

// Adaptive sampling, step 2 (crate::adaptive::dilate): a pixel stops only when it and its 8 neighbours have
// converged; the pixels that keep sampling are appended to `act` (count in *count).
extern "C" __global__ void nb_adapt_dilate(const uint8_t *__restrict__ own, float4 *__restrict__ acc_h,
                                           uint32_t *__restrict__ act, uint32_t *__restrict__ count, uint32_t w,
                                           uint32_t h) {
    const uint32_t npx = w * h;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint32_t i0 = tid - lane_id(); i0 < npx; i0 += stride) {
        uint32_t i = i0 + lane_id();
        bool live = false;
        if (i < npx) {
            uint32_t x = i % w, y = i / w;
            bool c = true;
            for (int dy = -1; dy <= 1; dy++) {
                int yy = (int)y + dy;
                if (yy < 0 || yy >= (int)h) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = (int)x + dx;
                    if (xx < 0 || xx >= (int)w) continue;
                    c = c && own[(uint32_t)yy * w + (uint32_t)xx] != 0u;
                }
            }
            acc_h[i].w = c ? 1.0f : 0.0f;
            live = !c;
        }
        uint32_t slot = warp_append(count, live ? 1u : 0u, 0u);
        if (live) act[slot] = i;
    }
}

// One thread per pixel. `mode` bit 0: adaptive (divide by acc_a.w). Writes float4 color/albedo/normal for the
// OptiX denoiser (normal in camera space: x right, y up, z towards the camera) and packed float3 copies for
// OIDN / readback.
extern "C" __global__ void nb_resolve(const float4 *__restrict__ acc_c, const float4 *__restrict__ acc_a,
                                      const float4 *__restrict__ acc_n, uint32_t npx, float inv_spp, uint32_t adaptive,
                                      float3 cam_right, float3 cam_up, float3 cam_fwd,
                                      float4 *__restrict__ col4, float4 *__restrict__ alb4, float4 *__restrict__ nrm4,
                                      float *__restrict__ col3, float *__restrict__ alb3, float *__restrict__ nrm3,
                                      float *__restrict__ depth) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npx) return;
    float4 c = acc_c[i], a = acc_a[i], n = acc_n[i];
    float k = adaptive ? 1.0f / fmaxf(a.w, 1.0f) : inv_spp;
    float3 cc = f3(c.x * k, c.y * k, c.z * k);
    float3 aa = f3(a.x * k, a.y * k, a.z * k);
    float3 nn = f3(n.x * k, n.y * k, n.z * k);
    if (col4) {
        col4[i] = f4(cc, 1.0f);
        alb4[i] = f4(aa, 1.0f);
        float3 nc = f3(dot(nn, cam_right), dot(nn, cam_up), -dot(nn, cam_fwd));
        nrm4[i] = f4(nc, 0.0f);
    }
    if (col3) {
        col3[3 * i] = cc.x; col3[3 * i + 1] = cc.y; col3[3 * i + 2] = cc.z;
        alb3[3 * i] = aa.x; alb3[3 * i + 1] = aa.y; alb3[3 * i + 2] = aa.z;
        nrm3[3 * i] = nn.x; nrm3[3 * i + 1] = nn.y; nrm3[3 * i + 2] = nn.z;
    }
    if (depth) depth[i] = n.w * k;
}

// float4 (OptiX denoiser output) -> packed float3.
extern "C" __global__ void nb_pack3(const float4 *__restrict__ src, float *__restrict__ dst, uint32_t npx) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npx) return;
    float4 v = src[i];
    dst[3 * i] = v.x; dst[3 * i + 1] = v.y; dst[3 * i + 2] = v.z;
}

// ---------------------------------------------------------------------------------------------------------------
// Display transform on the GPU (tonemap.rs display_rgba8): final linear HDR (packed float3) -> RGBA8.
// mode 1 = Standard (sRGB OETF), 2 = AgX through Blender's AgX Base sRGB LUT (n^3 entries, (r * n + g) * n + b).
// ---------------------------------------------------------------------------------------------------------------

NB_INLINE float d_srgb_oetf(float v) {
    v = isfinite(v) ? clampf(v, 0.0f, 1.0f) : 0.0f;
    return v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}
NB_INLINE float d_rec1886_to_srgb(float v) {
    v = isnan(v) ? 0.0f : clampf(v, 0.0f, 1.0f);
    const float TOE = 0.09047385f;
    return v <= TOE ? 12.92f * powf(v, 2.4f) : 1.055f * v - 0.055f;
}
NB_INLINE float3 lut_at(const float *lut, uint32_t n, uint32_t r, uint32_t g, uint32_t b) {
    const float *p = lut + 3 * ((r * n + g) * n + b);
    return f3(__ldg(p), __ldg(p + 1), __ldg(p + 2));
}
NB_INLINE float3 lut_tetra(const float *lut, uint32_t n, float3 x) {
    float m = (float)(n - 1);
    float fx = clampf(x.x, 0.0f, 1.0f) * m, fy = clampf(x.y, 0.0f, 1.0f) * m, fz = clampf(x.z, 0.0f, 1.0f) * m;
    uint32_t ix = min((uint32_t)fx, n - 2), iy = min((uint32_t)fy, n - 2), iz = min((uint32_t)fz, n - 2);
    float r = fx - ix, g = fy - iy, b = fz - iz;
    float3 c000 = lut_at(lut, n, ix, iy, iz), c111 = lut_at(lut, n, ix + 1, iy + 1, iz + 1), c1, c2;
    float w0, w1, w2, w3;
    if (r >= g) {
        if (g >= b) { w0 = 1 - r; w1 = r - g; w2 = g - b; w3 = b; c1 = lut_at(lut, n, ix + 1, iy, iz); c2 = lut_at(lut, n, ix + 1, iy + 1, iz); }
        else if (r >= b) { w0 = 1 - r; w1 = r - b; w2 = b - g; w3 = g; c1 = lut_at(lut, n, ix + 1, iy, iz); c2 = lut_at(lut, n, ix + 1, iy, iz + 1); }
        else { w0 = 1 - b; w1 = b - r; w2 = r - g; w3 = g; c1 = lut_at(lut, n, ix, iy, iz + 1); c2 = lut_at(lut, n, ix + 1, iy, iz + 1); }
    } else if (b > g) { w0 = 1 - b; w1 = b - g; w2 = g - r; w3 = r; c1 = lut_at(lut, n, ix, iy, iz + 1); c2 = lut_at(lut, n, ix, iy + 1, iz + 1); }
    else if (b > r) { w0 = 1 - g; w1 = g - b; w2 = b - r; w3 = r; c1 = lut_at(lut, n, ix, iy + 1, iz); c2 = lut_at(lut, n, ix, iy + 1, iz + 1); }
    else { w0 = 1 - g; w1 = g - r; w2 = r - b; w3 = b; c1 = lut_at(lut, n, ix, iy + 1, iz); c2 = lut_at(lut, n, ix + 1, iy + 1, iz); }
    return c000 * w0 + c1 * w1 + c2 * w2 + c111 * w3;
}

// m: Rec.709 -> AgX E-gamut rows; log2 range (lo, hi).
extern "C" __global__ void nb_display(const float *__restrict__ src, uchar4 *__restrict__ dst, uint32_t npx, uint32_t mode,
                                      float k, const float *__restrict__ lut, uint32_t n, float3 m0, float3 m1, float3 m2,
                                      float lo, float hi) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npx) return;
    float3 c = f3(src[3 * i], src[3 * i + 1], src[3 * i + 2]);
    c = f3(isfinite(c.x) ? fmaxf(c.x * k, 0.0f) : 0.0f, isfinite(c.y) ? fmaxf(c.y * k, 0.0f) : 0.0f,
           isfinite(c.z) ? fmaxf(c.z * k, 0.0f) : 0.0f);
    float3 d;
    if (mode == 2u) {
        float3 e = f3(dot(m0, c), dot(m1, c), dot(m2, c));
        float floor_v = exp2f(lo);
        float inv = 1.0f / (hi - lo);
        float3 l = f3((log2f(fmaxf(e.x, floor_v)) - lo) * inv, (log2f(fmaxf(e.y, floor_v)) - lo) * inv,
                      (log2f(fmaxf(e.z, floor_v)) - lo) * inv);
        float3 o = lut_tetra(lut, n, l);
        d = f3(d_rec1886_to_srgb(o.x), d_rec1886_to_srgb(o.y), d_rec1886_to_srgb(o.z));
    } else {
        d = f3(d_srgb_oetf(c.x), d_srgb_oetf(c.y), d_srgb_oetf(c.z));
    }
    dst[i] = make_uchar4((unsigned char)clampf(d.x * 255.0f + 0.5f, 0.0f, 255.0f),
                         (unsigned char)clampf(d.y * 255.0f + 0.5f, 0.0f, 255.0f),
                         (unsigned char)clampf(d.z * 255.0f + 0.5f, 0.0f, 255.0f), 255);
}

// ---------------------------------------------------------------------------------------------------------------
// Temporal stability filter on the GPU (temporal.rs TemporalFilter::filter_frame): reproject the previous filtered
// frame through depth and both cameras, reject by position / normal / albedo, clamp to the 3x3 neighbourhood of the
// current frame and blend. History buffers stay on the GPU between frames.
// ---------------------------------------------------------------------------------------------------------------

struct NbCam {
    float eye[3], fwd[3], right[3], up[3];
    float half_w, half_h;
};

NB_INLINE float3 cam_ray_dir(const NbCam &c, float px, float py, float w, float h) {
    float sx = (2.0f * px / w - 1.0f) * c.half_w;
    float sy = (1.0f - 2.0f * py / h) * c.half_h;
    float3 d = v3(c.fwd) + v3(c.right) * sx + v3(c.up) * sy;
    float inv = 1.0f / fmaxf(sqrtf(dot(d, d)), 1e-20f);
    return d * inv;
}

NB_INLINE bool cam_project(const NbCam &c, float3 dir, float w, float h, float &u, float &v) {
    float z = dot(dir, v3(c.fwd));
    if (z <= 1e-5f) return false;
    float x = dot(dir, v3(c.right)) / z;
    float y = dot(dir, v3(c.up)) / z;
    u = (x / c.half_w * 0.5f + 0.5f) * w;
    v = (0.5f - y / c.half_h * 0.5f) * h;
    return true;
}

NB_INLINE float3 ld3(const float *p, uint32_t i) { return f3(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
NB_INLINE float3 unit_or_zero(float3 n) {
    float l = sqrtf(dot(n, n));
    return l > 1e-6f ? n / l : f3(0.0f);
}

// cur/alb/nrm: this frame (packed float3; nrm unnormalised), depth: primary-hit depth; prev_*: history (prev_nrm
// already normalised). out: filtered frame. first: no history yet (out = cur).
extern "C" __global__ void nb_temporal(const float *__restrict__ cur, const float *__restrict__ alb,
                                       const float *__restrict__ nrm, const float *__restrict__ depth,
                                       const float *__restrict__ prev_hdr, const float *__restrict__ prev_alb,
                                       const float *__restrict__ prev_nrm, const float *__restrict__ prev_depth,
                                       float *__restrict__ out, uint32_t w, uint32_t h, NbCam cam, NbCam prev_cam,
                                       uint32_t first, uint32_t same_camera, float alpha, float gamma) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    uint32_t idx = y * w + x;
    float3 c = ld3(cur, idx);
    if (first) {
        out[3 * idx] = c.x; out[3 * idx + 1] = c.y; out[3 * idx + 2] = c.z;
        return;
    }
    float wf = (float)w, hf = (float)h;
    float d = depth[idx];
    bool is_sky = !isfinite(d) || d > 60000.0f;
    bool valid = false;
    float3 hist = c;
    float3 n0 = unit_or_zero(ld3(nrm, idx));
    float3 a0 = ld3(alb, idx);
    if (same_camera) {
        if (x + 1 < w && y + 1 < h) {
            float pd = prev_depth[idx];
            bool prev_sky = !isfinite(pd) || pd > 60000.0f;
            if (is_sky && prev_sky) {
                valid = true;
            } else if (!is_sky && !prev_sky) {
                float pos_tol = 0.06f * d + 0.04f;
                float3 n1 = ld3(prev_nrm, idx);
                float3 a1 = ld3(prev_alb, idx);
                float adiff = fabsf(a0.x - a1.x) + fabsf(a0.y - a1.y) + fabsf(a0.z - a1.z);
                valid = fabsf(d - pd) <= pos_tol && dot(n0, n1) > 0.88f && adiff < 0.25f;
            }
            if (valid) hist = ld3(prev_hdr, idx);
        }
    } else {
        float3 dir = cam_ray_dir(cam, x + 0.5f, y + 0.5f, wf, hf);
        float pu, pv;
        bool ok;
        if (is_sky) {
            ok = cam_project(prev_cam, dir, wf, hf, pu, pv);
        } else {
            float3 pw = v3(cam.eye) + dir * d;
            ok = cam_project(prev_cam, pw - v3(prev_cam.eye), wf, hf, pu, pv);
        }
        if (ok) {
            float fx = pu - 0.5f, fy = pv - 0.5f;
            if (fx >= 0.0f && fy >= 0.0f && fx <= wf - 1.001f && fy <= hf - 1.001f) {
                uint32_t ix = min((uint32_t)pu, w - 1), iy = min((uint32_t)pv, h - 1);
                uint32_t pidx = iy * w + ix;
                float pd = prev_depth[pidx];
                bool prev_sky = !isfinite(pd) || pd > 60000.0f;
                if (is_sky && prev_sky) {
                    valid = true;
                } else if (!is_sky && !prev_sky) {
                    float3 pw = v3(cam.eye) + dir * d;
                    float3 pdir = cam_ray_dir(prev_cam, ix + 0.5f, iy + 0.5f, wf, hf);
                    float3 ppw = v3(prev_cam.eye) + pdir * pd;
                    float3 dp = pw - ppw;
                    float pos_tol = 0.06f * d + 0.04f;
                    float3 n1 = ld3(prev_nrm, pidx);
                    float3 a1 = ld3(prev_alb, pidx);
                    float adiff = fabsf(a0.x - a1.x) + fabsf(a0.y - a1.y) + fabsf(a0.z - a1.z);
                    valid = dot(dp, dp) <= pos_tol * pos_tol && dot(n0, n1) > 0.88f && adiff < 0.25f;
                }
                if (valid) {
                    uint32_t x0 = min((uint32_t)floorf(fx), w - 1), y0 = min((uint32_t)floorf(fy), h - 1);
                    uint32_t x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
                    float tx = clampf(fx - x0, 0.0f, 1.0f), ty = clampf(fy - y0, 0.0f, 1.0f);
                    float3 c00 = ld3(prev_hdr, y0 * w + x0), c10 = ld3(prev_hdr, y0 * w + x1);
                    float3 c01 = ld3(prev_hdr, y1 * w + x0), c11 = ld3(prev_hdr, y1 * w + x1);
                    float3 top = c00 * (1.0f - tx) + c10 * tx, bot = c01 * (1.0f - tx) + c11 * tx;
                    hist = top * (1.0f - ty) + bot * ty;
                }
            }
        }
    }
    float3 r = c;
    if (valid) {
        float3 m1 = f3(0.0f), m2 = f3(0.0f);
        float cnt = 0.0f;
        uint32_t ylo = y > 0 ? y - 1 : 0, yhi = min(y + 1, h - 1), xlo = x > 0 ? x - 1 : 0, xhi = min(x + 1, w - 1);
        for (uint32_t ny = ylo; ny <= yhi; ny++)
            for (uint32_t nx = xlo; nx <= xhi; nx++) {
                float3 q = ld3(cur, ny * w + nx);
                m1 += q;
                m2 += q * q;
                cnt += 1.0f;
            }
        float ic = 1.0f / cnt;
        float hv[3] = {hist.x, hist.y, hist.z}, cv[3] = {c.x, c.y, c.z}, a1[3] = {m1.x, m1.y, m1.z}, a2[3] = {m2.x, m2.y, m2.z};
        float o[3];
#pragma unroll
        for (int k = 0; k < 3; k++) {
            float mean = a1[k] * ic;
            float var = fmaxf(a2[k] * ic - mean * mean, 0.0f);
            float margin = gamma * sqrtf(var) + 0.06f * fabsf(mean) + 0.008f;
            float lo = fmaxf(mean - margin, 0.0f), hi = mean + margin;
            float cl = fminf(fmaxf(hv[k], lo), hi);
            o[k] = cl * (1.0f - alpha) + cv[k] * alpha;
        }
        r = f3(o[0], o[1], o[2]);
    }
    out[3 * idx] = r.x; out[3 * idx + 1] = r.y; out[3 * idx + 2] = r.z;
}

// History update: albedo, normalised normal and depth of this frame become the next frame's history.
extern "C" __global__ void nb_temporal_keep(const float *__restrict__ alb, const float *__restrict__ nrm,
                                            const float *__restrict__ depth, float *__restrict__ prev_alb,
                                            float *__restrict__ prev_nrm, float *__restrict__ prev_depth, uint32_t npx) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npx) return;
    float3 n = unit_or_zero(ld3(nrm, i));
    prev_alb[3 * i] = alb[3 * i]; prev_alb[3 * i + 1] = alb[3 * i + 1]; prev_alb[3 * i + 2] = alb[3 * i + 2];
    prev_nrm[3 * i] = n.x; prev_nrm[3 * i + 1] = n.y; prev_nrm[3 * i + 2] = n.z;
    prev_depth[i] = depth[i];
}
