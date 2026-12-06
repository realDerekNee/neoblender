// C API of the CUDA / OptiX host shim (nb_host.cpp), called from cuda_pt.rs.
// Every function returns 0 on success; on failure it writes a message into `err` (`errlen` bytes).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "nb_shared.h"

#ifdef __cplusplus
extern "C" {
#endif

// Load the CUDA driver and OptiX, create the context and the static lookup tables. `ptx_pt` holds the OptiX
// programs (nb_pt.cu), `ptx_kernels` the wavefront / resolve CUDA kernels (nb_wf.cu).
// `ptx_kernels` / `ptx_kernels_len`: 9 modules (fatbin or PTX) of the wavefront kernels, 0..7 indexed by feature bits (1 alpha
// transparency, 2 volume, 4 transmission), 8 the extended kernels for captured three.js scenes (all switches read
// at run time). `guide_random`: 32 * 34 float4 coherent guide samples (metal_pt.rs layout).
int nbc_init(const char *ptx_pt, size_t ptx_pt_len, const char *const *ptx_kernels, const size_t *ptx_kernels_len,
             const float *tab, size_t n_tab, const uint32_t *sobol, size_t n_sobol, const float *ftab, size_t n_ftab,
             const float *guide_random, size_t n_guide_random, char *err, int errlen);
// Name of the GPU (after a successful nbc_init).
int nbc_device_name(char *out, int len);
// PTX of the optional OptiX modules: `kind` 1 = ideal-specular guides, 2 = diagnostic megakernel
// (HB_CUDA_WAVEFRONT=0, with the guides). Without them the guide pass / megakernel are unavailable.
int nbc_set_extra_ptx(uint32_t kind, const char *ptx, size_t len);
// Compile (or load from the driver / OptiX disk caches) the OptiX pipeline and wavefront kernels of one feature
// variant (bits: 1 alpha transparency, 2 volume, 4 transmission, 8 extended capture features), so a later render
// does not pay for it.
int nbc_prewarm(uint32_t variant, char *err, int errlen);

typedef struct NbcSceneDesc {
    const NbTriG *tris;
    const NbTriV *triv;
    uint32_t n_tris;
    const NbMatG *mats;
    uint32_t n_mats;
    const float *objinv;  // float4 rows, 3 per object
    uint32_t n_objinv_rows;
    const NbLightG *lights;
    uint32_t n_lights;
    const float *sel_cdf;
    uint32_t n_sel_cdf;
    const float *sel_pdf;
    uint32_t n_sel_pdf;
    const NbMeshL *meshl;
    uint32_t n_meshl;
    const NbAlias *mesh_alias;
    uint32_t n_mesh_alias;
    const uint32_t *tri_to_mesh;
    uint32_t n_tri_to_mesh;
    const uint32_t *prim_to_tri;  // [opaque ids..., transparent ids...]
    uint32_t n_prim_to_tri;
    const float *verts[2];  // per group (0 opaque, 1 transparent): 9 floats per triangle
    uint32_t n_group_tris[2];
    const float *env_px;  // float4 texels
    uint32_t n_env_px;
    const NbAlias *env_alias;
    uint32_t n_env_alias;
    uint32_t allow_update;  // animation sessions: refittable acceleration structures
    // Image maps (optional; n_tex_px == 0 without): RGBA8 atlas, image table, per material, per triangle.
    const uint32_t *tex_px;
    uint32_t n_tex_px;
    const NbImageDesc *tex_desc;
    uint32_t n_tex_desc;
    const NbTexMat *tex_mats;
    uint32_t n_tex_mats;
    const NbTexTri *tex_uv;
    uint32_t n_tex_uv;
    const float *mat_thin;  // optional float4 per material (NbLaunch::mat_thin); n_mat_thin == 0 without
    uint32_t n_mat_thin;
    // Optional contact table (NbLaunch::contact_*); n_contact_tri == 0 without.
    const uint32_t *contact_tri;
    uint32_t n_contact_tri;
    const NbContactList *contact_lists;
    uint32_t n_contact_lists;
    const uint32_t *contact_idx;
    uint32_t n_contact_idx;
} NbcSceneDesc;

// Blender's AgX Base sRGB LUT for the GPU display transform: n^3 RGB entries indexed (r * n + g) * n + b, the
// Rec.709 -> E-gamut matrix (row major) and the log2 encoding range.
int nbc_set_agx_lut(uint32_t n, const float *data, const float *rec709_to_egamut, float log2_min, float log2_max,
                    char *err, int errlen);

// Load Intel OIDN (`libOpenImageDenoise.so.2` / `OpenImageDenoise.dll`, e.g. the copy Blender ships, which includes
// the CUDA device module) for denoiser 2. Returns 0 when OIDN and its CUDA device are usable.
int nbc_oidn_load(const char *lib_path, char *err, int errlen);

typedef struct NbcScene NbcScene;
NbcScene *nbc_scene_create(const NbcSceneDesc *desc, double *build_ms, char *err, int errlen);
void nbc_scene_destroy(NbcScene *s);

// Host -> device writes into one of the scene buffers before a refit.
typedef enum NbcBuf { NBC_TRIS = 0, NBC_TRIV = 1, NBC_VERTS0 = 2, NBC_VERTS1 = 3, NBC_OBJINV = 4 } NbcBuf;
typedef struct NbcWrite {
    uint32_t buf;  // NbcBuf
    uint32_t pad;
    uint64_t offset;  // bytes
    uint64_t size;    // bytes
    const void *src;
} NbcWrite;
// Apply the writes, then refit (or rebuild with `rebuild`) the acceleration structures of the groups in
// `group_mask` (bit 0 opaque, bit 1 transparent). Asynchronous: ordered before the next render.
int nbc_scene_update(NbcScene *s, const NbcWrite *writes, uint32_t n_writes, uint32_t group_mask, int rebuild,
                     char *err, int errlen);

typedef struct NbcRenderDesc {
    NbParams P;          // sample_start / sample_count are set per launch from the fields below
    uint32_t sample_start;
    uint32_t sample_count;  // samples traced by this call (from sample_start)
    uint32_t batch;         // samples per launch
    uint32_t total_spp;     // normalisation for the averages
    uint32_t fc_transparent, fc_volume, fc_transmission;
    uint32_t guides;     // run the ideal-specular guide pass (with `guide_spp` samples) before resolving
    uint32_t guide_spp;
    uint32_t finalize;   // resolve / denoise / read back after the trace
    uint32_t denoiser;   // 0 none, 1 OptiX AOV denoiser, 2 Intel OIDN on the CUDA device (shared buffers)
    uint32_t adaptive;   // per-pixel normalisation by the sample count in acc_a.w
    uint32_t want_raw;   // read back averaged color / albedo / normal (and depth)
    uint32_t want_depth;
    int32_t oidn_quality;  // OIDN filter quality: 0 default (high), 4 fast, 5 balanced, 6 high
    uint32_t display;      // display transform on the GPU into `rgba`: 0 none, 1 Standard, 2 AgX (nbc_set_agx_lut)
    float exposure_k;      // 2^exposure
    // Animation: temporal stability filter on the GPU before the display transform (history kept per scene).
    uint32_t temporal;
    float tcam[14];  // this frame's camera: eye, fwd, right, up, half_w, half_h
    // Adaptive sampling (crate::adaptive) when adapt_threshold > 0 (wavefront only): convergence checks after
    // adapt_first samples and then every adapt_step samples; needs `adaptive` for the per-pixel normalisation.
    float adapt_threshold;
    uint32_t adapt_first, adapt_step;
    uint32_t fc_ext;  // extended kernels: image maps, camera background, source-light replay, depth fog
} NbcRenderDesc;

typedef struct NbcRenderOut {
    float *color, *albedo, *normal;  // host float3 arrays (width * height), filled with want_raw
    float *depth;                    // host floats, filled with want_depth
    float *denoised;                 // host float3 array, filled when a denoiser ran
    uint8_t *rgba;                   // host RGBA8 (width * height * 4), filled with rd->display
    double trace_ms, guide_ms, denoise_ms, readback_ms, refit_ms;
    int denoised_ok;
    int rgba_ok;
    uint32_t adapt_checks;      // adaptive sampling: convergence checks run
    uint32_t adapt_active_end;  // pixels still sampling at the end
    uint64_t adapt_samples;     // camera samples traced in total
} NbcRenderOut;

int nbc_render(NbcScene *s, const NbcRenderDesc *rd, NbcRenderOut *out, char *err, int errlen);

#ifdef __cplusplus
}
#endif
