// Data layout shared by the OptiX device programs (nb_pt.cu), the wavefront CUDA kernels (nb_wf.cu),
// the host shim (nb_host.cpp) and the Rust side (cuda_pt.rs). The scene records are byte-identical to the
// Metal backend's (metal_pt.rs / metal_pt.metal), so both GPU backends trace the same packed scene.
#pragma once

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// What the local light-selection weights read of an analytic light (round 14), in the launch parameters so every
// lane of a warp reads the same light through the constant cache. a = (centre / position xyz, luminance of Le);
// b = (rect normal or spot axis xyz, rect area or point radius); c = (kind 0 rect / 1 point / 2 sun, has_spot,
// spot cos_half, spot smoothness).
typedef struct NbLightW { float a[4], b[4], c[4]; } NbLightW;
#define NB_MAX_LIGHTW 16

// The first 272 bytes keep the field order of the original Metal `Params` (metal_pt.rs); the capture fields at the
// end (352 bytes in all) are CUDA-specific.
typedef struct NbParams {
    uint32_t width, height, sample_start, sample_count;
    uint32_t seed, max_bounce, n_lights, n_mesh;
    int32_t env_entry, mesh_entry;
    uint32_t env_w, env_h;
    float env_strength, env_total;
    uint32_t env_solid, n_sel;
    float env_solid_color[4];
    float eye[4], fwd[4], right[4], up[4];
    float half_w, half_h, aperture, focus;
    float pixel_spread, fog_anisotropy;
    uint32_t has_transparent, n_opaque;
    float fog_color_density[4];
    float adaptive_threshold;
    uint32_t adaptive_min_spp, has_cam_motion, pad_a1;
    // End-of-shutter xyz bases, w = aperture, focus, half_w and half_h respectively.
    float eye1[4], fwd1[4], right1[4], up1[4];
    // Captured three.js scenes (docs/PBR_PARITY.md rounds 8-9; read only by the extended kernels, fc_ext):
    float camera_bg[4];        // camera-ray miss colour, w = 1 when set (independent of the lighting environment)
    float raster_lighting[4];  // source-light replay: ambient irradiance / pi (xyz); w flags: 1 emission visible
                               // only to the camera, 2 direct-only rough opaque surfaces
    float fog[4];              // source depth fog: near, far, density (exp2 when > 0, else smoothstep), w = 1 when on
    float fog_color[4];
    uint32_t tex_bg;           // camera background image (index into the image table, NO_TRI = none)
    // Region renders (cuda_pt.rs): the width x height buffers hold the frame pixels from (x, y) of a w x h frame;
    // cameras and samplers use frame coordinates. win_xy = x | y << 16, film_wh = w | h << 16; film_wh 0 = the
    // buffers are the whole frame.
    uint32_t win_xy, film_wh, pad_t2;
    // Position-aware light selection (PBR_PARITY round 14): environment hemisphere irradiance [W/m^2], emissive
    // mesh flux [W] and its bounding sphere (xyz centre, w radius).
    float env_irrad, mesh_power;
    uint32_t light_mode;  // 0 position-aware local selection, 1 global power CDF (NB_LIGHT_SELECTION=global, diagnostic)
    uint32_t n_lightw;    // analytic lights in lightw (all of them whenever local selection applies)
    float mesh_sphere[4];
    NbLightW lightw[NB_MAX_LIGHTW];
} NbParams;

// Image maps (same records as metal_pt.rs ImageDescG / TexMatG / TexTriG). info = (atlas offset, width, height,
// flags: 1 sRGB, 2 flipY, 4 nearest, 8 UV1, wrap S << 4, wrap T << 6 with 0 repeat, 1 clamp, 2 mirror);
// row0 / row1 = the source 3x3 UV transform's first two rows.
typedef struct NbImageDesc { uint32_t info[4]; float row0[4], row1[4]; } NbImageDesc;
// ids0 = (base, roughness, metalness, emission), ids1 = (alpha, normal, ao, flags: 1 has maps, 2 transparent,
// 4 unlit); factors = (normal scale x, y, ao strength, alpha test).
typedef struct NbTexMat { uint32_t ids0[4], ids1[4]; float factors[4]; } NbTexMat;
// Per triangle: vertex UV0 (xy) and UV1 (zw).
typedef struct NbTexTri { float a[4], b[4], c[4]; } NbTexTri;

typedef struct NbAlias { float prob; uint32_t alias; } NbAlias;
// gn = geometric normal; n0..n2 = shading normals as IEEE half (x, y, z, 0).
typedef struct NbTriG { float gn[4]; uint16_t n0[4], n1[4], n2[4]; uint32_t mat, obj; } NbTriG;
typedef struct NbTriV { float v0[4], e1[4], e2[4]; } NbTriV;
// base = (rgb, roughness); p1 = (metallic, ior, transmission, coat); p2 = (coat_rough, transparency, bump_strength,
// bump_distance)
typedef struct NbMatG { float base[4], p1[4], p2[4], emis[4], color2[4]; uint32_t proc; float pscale; float pa; uint32_t flags; } NbMatG;
// kind 0 rect: a=(c, lu) b=(u, lv) c=(v,0) d=(n,0); kind 1 point/spot: a=(p, r) b=(axis, cos_half) c=(smooth,..);
// kind 2 sun: a=(d, cos_half) b=(t,0) c=(bt,0)
typedef struct NbLightG { uint32_t kind, has_spot, pad0, pad1; float a[4], b[4], c[4], d[4], le[4]; } NbLightG;
// Contact word per triangle: flag << 30 | partner list (NB_NO_LIST = none). Flag 0 separated, 1 dielectric near
// another surface, 2 face of a validated coincident pair. A list carries its partners' bounding box, already grown by
// the largest per-partner tolerance of partner_at, so a point outside it has no partner without touching one.
#define NB_NO_LIST 0x3fffffffu
typedef struct NbContactList { float lo[3]; uint32_t first; float hi[3]; uint32_t count; } NbContactList;
typedef struct NbMeshL { uint32_t tri; float area; float pm; uint32_t pad1; float le[4]; } NbMeshL;

// Launch parameters of the OptiX pipeline (device pointers are CUdeviceptr values).
typedef struct NbLaunch {
    NbParams P;
    uint64_t gas_opaque;   // OptixTraversableHandle
    uint64_t gas_transp;   // OptixTraversableHandle (== gas_opaque when the scene has no alpha transparency)
    uint64_t tris, triv, mats, objinv, lights, sel_cdf, sel_pdf, meshl, mesh_alias, tri_to_mesh;
    uint64_t env_px, env_alias, tab, sobol, ftab, prim_to_tri;
    uint64_t guide_random;  // float4[32 * 34]: coherent guide samples (2 camera + 32 path steps per sample)
    uint64_t acc_c, acc_a, acc_n;  // float4 accumulation buffers (same contents as the Metal ones)
    // Feature switches. Each pipeline variant binds these at module compile time (OptiX bound values), which
    // dead-strips the code paths a scene does not use, like the Metal function constants FC_HAS_*.
    uint32_t fc_transparent, fc_volume, fc_transmission;
    uint32_t use_ser;  // megakernel: reorder threads by hit material before shading (Shader Execution Reordering)
    // Wavefront path records (nb_wf.cu, __raygen__wf_*): one slot per path of the batch, two ping-pong queues of
    // live path ids and the per-step counters (ctrl[step] = queued paths, ctrl[64 + step] = shadow rays).
    uint64_t wf_rays, wf_states, wf_hits, wf_outs, wf_shadows, wf_q0, wf_q1, wf_ctrl;
    uint32_t wf_step;   // bounce step of this launch
    uint32_t wf_paths;  // path slots in the batch (wf_nact * sample_count)
    // Adaptive sampling (crate::adaptive, nb_adapt_* kernels): the batch traces the `wf_nact` pixels listed in
    // act_list (path id = sample * wf_nact + slot); act_list 0 means all pixels in order. acc_h holds per pixel
    // the class-A radiance sum (xyz) and the converged flag (w); 0 without adaptive sampling.
    uint32_t wf_nact, pad_l0;
    uint64_t act_list, acc_h;
    // Image maps (fc_ext): RGBA8 atlas (uint32 per texel), NbImageDesc, NbTexMat per material, NbTexTri per
    // triangle.
    uint64_t tex_px, tex_desc, tex_mats, tex_uv;
    uint32_t fc_ext;  // extended features: image maps, camera background, source-light replay, depth fog, thickness
    uint32_t has_texture;
    // Captured physical thickness per material (0 when no material has one): float4 = glass tint on entry
    // (attenuation_color^(thickness / attenuation_distance)), w = thickness (< 0: none, 0: thin sheet).
    uint64_t mat_thin;
    // Coincident dielectric / opaque contacts (PBR_PARITY round 13, host contact_pair.rs; 0 without any): one word
    // per triangle (NB_CONTACT_WORD), partner lists (NbContactList) and their triangle ids.
    uint64_t contact_tri, contact_lists, contact_idx;
} NbLaunch;

#ifdef __cplusplus
}
#endif
