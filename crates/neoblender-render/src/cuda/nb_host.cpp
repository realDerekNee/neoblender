// CUDA / OptiX host shim for the NeoBlender path tracer (see nb_host.h).
//
// The CUDA driver is loaded at run time (libcuda.so.1 / nvcuda.dll) and OptiX through its own loader stubs, so a
// binary built with `--features cuda` still starts (and falls back to the CPU) on machines without an NVIDIA
// driver. All work goes to one stream on the device's primary context.

#ifdef _WIN32
// optix_stubs.h pulls in <windows.h>: keep its min/max macros away from std::min / std::max.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include <cuda.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include "nb_host.h"

// Same sizes as the Rust records in cuda_pt.rs (checked there too).
static_assert(sizeof(NbParams) == 1152, "NbParams layout");
static_assert(sizeof(NbImageDesc) == 48 && sizeof(NbTexMat) == 48 && sizeof(NbTexTri) == 48, "texture records");
static_assert(sizeof(NbcRenderDesc) == 1296, "NbcRenderDesc layout");
static_assert(sizeof(NbcRenderOut) == 112, "NbcRenderOut layout");

namespace {

// ---------------------------------------------------------------------------------------------------------------
// CUDA driver API, loaded at run time
// ---------------------------------------------------------------------------------------------------------------

struct Cu {
#define NB_CU_FN(name) decltype(&::name) name = nullptr;
    NB_CU_FN(cuInit)
    NB_CU_FN(cuDeviceGet)
    NB_CU_FN(cuDeviceGetCount)
    NB_CU_FN(cuDeviceGetName)
    NB_CU_FN(cuDeviceGetAttribute)
    NB_CU_FN(cuDevicePrimaryCtxRetain)
    NB_CU_FN(cuCtxSetCurrent)
    NB_CU_FN(cuStreamCreate)
    NB_CU_FN(cuStreamSynchronize)
    NB_CU_FN(cuMemAlloc)
    NB_CU_FN(cuMemFree)
    NB_CU_FN(cuMemcpyHtoD)
    NB_CU_FN(cuMemcpyHtoDAsync)
    NB_CU_FN(cuMemcpyDtoH)
    NB_CU_FN(cuMemcpyDtoHAsync)
    NB_CU_FN(cuMemcpyDtoDAsync)
    NB_CU_FN(cuModuleGetGlobal)
    NB_CU_FN(cuMemsetD8Async)
    NB_CU_FN(cuModuleLoadData)
    NB_CU_FN(cuModuleLoadDataEx)
    NB_CU_FN(cuModuleGetFunction)
    NB_CU_FN(cuLaunchKernel)
    NB_CU_FN(cuEventCreate)
    NB_CU_FN(cuEventRecord)
    NB_CU_FN(cuEventSynchronize)
    NB_CU_FN(cuEventElapsedTime)
    NB_CU_FN(cuGetErrorString)
    NB_CU_FN(cuMemAllocHost)
    NB_CU_FN(cuMemFreeHost)
#undef NB_CU_FN
};

Cu cu;

void *load_lib(const char *const *names) {
    for (const char *const *n = names; *n; ++n) {
#ifdef _WIN32
        HMODULE h = LoadLibraryA(*n);
        if (h) return (void *)h;
#else
        void *h = dlopen(*n, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
#endif
    }
    return nullptr;
}

void *load_sym(void *lib, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

bool load_cuda(std::string &err) {
    static const char *names[] = {
#ifdef _WIN32
        "nvcuda.dll",
#else
        "libcuda.so.1", "libcuda.so",
#endif
        nullptr};
    void *lib = load_lib(names);
    if (!lib) {
        err = "NVIDIA driver (CUDA) not found";
        return false;
    }
#define NB_LOAD(field, sym)                                         \
    cu.field = (decltype(cu.field))load_sym(lib, sym);              \
    if (!cu.field) {                                                \
        err = std::string("CUDA driver lacks ") + sym;              \
        return false;                                               \
    }
    NB_LOAD(cuInit, "cuInit")
    NB_LOAD(cuDeviceGet, "cuDeviceGet")
    NB_LOAD(cuDeviceGetCount, "cuDeviceGetCount")
    NB_LOAD(cuDeviceGetName, "cuDeviceGetName")
    NB_LOAD(cuDeviceGetAttribute, "cuDeviceGetAttribute")
    NB_LOAD(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain")
    NB_LOAD(cuCtxSetCurrent, "cuCtxSetCurrent")
    NB_LOAD(cuStreamCreate, "cuStreamCreate")
    NB_LOAD(cuStreamSynchronize, "cuStreamSynchronize")
    NB_LOAD(cuMemAlloc, "cuMemAlloc_v2")
    NB_LOAD(cuMemFree, "cuMemFree_v2")
    NB_LOAD(cuMemcpyHtoD, "cuMemcpyHtoD_v2")
    NB_LOAD(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2")
    NB_LOAD(cuMemcpyDtoH, "cuMemcpyDtoH_v2")
    NB_LOAD(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2")
    NB_LOAD(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2")
    NB_LOAD(cuModuleGetGlobal, "cuModuleGetGlobal_v2")
    NB_LOAD(cuMemsetD8Async, "cuMemsetD8Async")
    NB_LOAD(cuModuleLoadData, "cuModuleLoadData")
    NB_LOAD(cuModuleLoadDataEx, "cuModuleLoadDataEx")
    NB_LOAD(cuModuleGetFunction, "cuModuleGetFunction")
    NB_LOAD(cuLaunchKernel, "cuLaunchKernel")
    NB_LOAD(cuEventCreate, "cuEventCreate")
    NB_LOAD(cuEventRecord, "cuEventRecord")
    NB_LOAD(cuEventSynchronize, "cuEventSynchronize")
    NB_LOAD(cuEventElapsedTime, "cuEventElapsedTime")
    NB_LOAD(cuGetErrorString, "cuGetErrorString")
    NB_LOAD(cuMemAllocHost, "cuMemAllocHost_v2")
    NB_LOAD(cuMemFreeHost, "cuMemFreeHost")
#undef NB_LOAD
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// error helpers
// ---------------------------------------------------------------------------------------------------------------

struct Fail {
    std::string msg;
};

[[noreturn]] void fail(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    throw Fail{buf};
}

void ck(CUresult r, const char *what) {
    if (r == CUDA_SUCCESS) return;
    const char *s = nullptr;
    if (cu.cuGetErrorString) cu.cuGetErrorString(r, &s);
    fail("%s failed: %s (%d)", what, s ? s : "?", (int)r);
}

void ox(OptixResult r, const char *what) {
    if (r == OPTIX_SUCCESS) return;
    fail("%s failed: %s (%s)", what, optixGetErrorName(r), optixGetErrorString(r));
}

#define CK(x) ck((x), #x)
#define OX(x) ox((x), #x)

void set_err(char *err, int errlen, const std::string &m) {
    if (err && errlen > 0) {
        snprintf(err, (size_t)errlen, "%s", m.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device buffers
// ---------------------------------------------------------------------------------------------------------------

struct DBuf {
    CUdeviceptr ptr = 0;
    size_t size = 0;
    void free() {
        if (ptr) cu.cuMemFree(ptr);
        ptr = 0;
        size = 0;
    }
    // Grow-only allocation (contents are not preserved).
    void reserve(size_t bytes) {
        if (bytes <= size && ptr) return;
        free();
        size_t b = bytes < 16 ? 16 : bytes;
        CK(cu.cuMemAlloc(&ptr, b));
        size = b;
    }
};

void upload(DBuf &b, const void *src, size_t bytes, CUstream stream) {
    b.reserve(bytes);
    if (bytes && src) CK(cu.cuMemcpyHtoDAsync(b.ptr, src, bytes, stream));
}

// ---------------------------------------------------------------------------------------------------------------
// global state
// ---------------------------------------------------------------------------------------------------------------

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

enum Raygen { RG_RENDER = 0, RG_GUIDES = 1, RG_WF_INTERSECT = 2, RG_WF_SHADOW = 3, RG_COUNT = 4 };

struct Pipeline {
    OptixModule module = nullptr;
    OptixProgramGroup rg[RG_COUNT] = {}, ms_rad = nullptr, ms_shadow = nullptr, hg_rad = nullptr, hg_shadow = nullptr;
    OptixPipeline pipe = nullptr;
    DBuf sbt_rg[RG_COUNT], sbt_miss, sbt_hit;
    bool ok = false;
};

struct Denoiser {
    OptixDenoiser den = nullptr;
    unsigned w = 0, h = 0;
    DBuf state, scratch, intensity;
    size_t state_size = 0, scratch_size = 0;
};

// Intel OIDN 2.x C API, loaded at run time; runs on our CUDA stream and reads/writes our device buffers directly.
struct Oidn {
    void *lib = nullptr;
    bool tried = false;
    std::string err;
    void *(*newCUDADevice)(const int *, const CUstream *, int) = nullptr;
    void (*commitDevice)(void *) = nullptr;
    int (*getDeviceError)(void *, const char **) = nullptr;
    void *(*newSharedBuffer)(void *, void *, size_t) = nullptr;
    void (*releaseBuffer)(void *) = nullptr;
    void *(*newFilter)(void *, const char *) = nullptr;
    void (*setFilterImage)(void *, const char *, void *, int, size_t, size_t, size_t, size_t, size_t) = nullptr;
    void (*setFilterBool)(void *, const char *, bool) = nullptr;
    void (*setFilterInt)(void *, const char *, int) = nullptr;
    void (*commitFilter)(void *) = nullptr;
    void (*executeFilterAsync)(void *) = nullptr;
    void (*releaseFilter)(void *) = nullptr;
    void *dev = nullptr;
    void *filt = nullptr;
    void *filt_aux[2] = {};  // prefilters of albedo / normal (Cycles "accurate" prefilter)
    void *bufs[4] = {};
    CUdeviceptr ptrs[4] = {};
    unsigned w = 0, h = 0;
    int quality = -1;
    int prefilter = -1;
};

struct Globals {
    std::mutex mu;
    bool inited = false;
    std::string init_err;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    OptixDeviceContext optix = nullptr;
    std::string name;
    std::string ptx_pt, ptx_g, ptx_mk;  // OptiX modules: wavefront trace programs, guides, megakernel (diagnostic)
    struct KMod {
        CUmodule mod = nullptr;
        CUfunction resolve = nullptr, pack3 = nullptr, wf_shade = nullptr, wf_resolve = nullptr,
                   display = nullptr, temporal = nullptr, temporal_keep = nullptr, adapt_check = nullptr,
                   adapt_dilate = nullptr;
        CUdeviceptr params = 0;  // the module's `params` constant
    } kmods[9];
    std::string kptx[9];
    int sm_count = 0;
    DBuf tab, sobol, ftab, guide_random;
    Pipeline pipes[48];  // feature variant (16) x module kind (PipeKind)
    // Pooled per-image buffers.
    DBuf acc_c, acc_a, acc_n, col4, alb4, nrm4, out4, col3, alb3, nrm3, out3, depth, launch;
    DBuf wf_rays, wf_states, wf_hits, wf_outs, wf_shadows, wf_q0, wf_q1, wf_ctrl;
    DBuf acc_h, adapt_own, act_list, adapt_cnt;
    DBuf rgba, agx_lut;
    uint32_t agx_n = 0;
    float agx_m[9] = {};
    float agx_lo = 0.0f, agx_hi = 0.0f;
    Denoiser dn;
    Oidn oidn;
    CUevent ev[8] = {};
};

Globals g;

void make_current() { CK(cu.cuCtxSetCurrent(g.ctx)); }

// HB_DEBUG: wall time of the one-time setup steps (driver, OptiX, kernel modules, pipelines, denoiser).
struct Lap {
    const bool on = getenv("HB_DEBUG") != nullptr;
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void operator()(const char *what, unsigned arg = 0) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        fprintf(stderr, "hb: cuda %-14s %2u %8.2f ms\n", what, arg, std::chrono::duration<double, std::milli>(now - t).count());
        t = now;
    }
};

void optix_log(unsigned level, const char *tag, const char *msg, void *) {
    if (level <= 2 || getenv("HB_CUDA_DEBUG")) fprintf(stderr, "hb: optix [%u][%s] %s\n", level, tag, msg);
}

// Variant bits: 1 alpha transparency, 2 volume, 4 transmission, 8 extended (three.js capture) features.
// Module kinds: the wavefront trace programs (default; small, compiles fast), the ideal-specular guide pass (only for
// scenes with near-delta glass or mirrors) and the diagnostic megakernel (HB_CUDA_WAVEFRONT=0, with the guides).
enum PipeKind { PK_WAVEFRONT = 0, PK_GUIDES = 1, PK_MEGAKERNEL = 2 };
Pipeline &pipeline(unsigned variant, PipeKind kind = PK_WAVEFRONT) {
    Pipeline &p = g.pipes[(variant & 15) + 16u * (unsigned)kind];
    if (p.ok) return p;
    Lap lap;
    const std::string &src = kind == PK_MEGAKERNEL ? g.ptx_mk : kind == PK_GUIDES ? g.ptx_g : g.ptx_pt;
    if (src.size() < 2) fail("OptiX module %d unavailable", (int)kind);
    static uint32_t bound_vals[16][4];
    uint32_t *bv = bound_vals[variant & 15];
    bv[0] = variant & 1;
    bv[1] = (variant >> 1) & 1;
    bv[2] = (variant >> 2) & 1;
    bv[3] = (variant >> 3) & 1;
    OptixModuleCompileBoundValueEntry bound[4] = {};
    const size_t offs[4] = {offsetof(NbLaunch, fc_transparent), offsetof(NbLaunch, fc_volume),
                            offsetof(NbLaunch, fc_transmission), offsetof(NbLaunch, fc_ext)};
    const char *ann[4] = {"fc_transparent", "fc_volume", "fc_transmission", "fc_ext"};
    for (int i = 0; i < 4; i++) {
        bound[i].pipelineParamOffsetInBytes = offs[i];
        bound[i].sizeInBytes = sizeof(uint32_t);
        bound[i].boundValuePtr = &bv[i];
        bound[i].annotation = ann[i];
    }
    OptixModuleCompileOptions mco = {};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    if (const char *r = getenv("HB_OPTIX_MAXREG")) mco.maxRegisterCount = atoi(r);
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    mco.boundValues = bound;
    mco.numBoundValues = 4;

    OptixPipelineCompileOptions pco = {};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 5;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log[4096];
    size_t log_size = sizeof log;
    OptixResult r = optixModuleCreate(g.optix, &mco, &pco, src.data(), src.size(), log, &log_size, &p.module);
    if (r != OPTIX_SUCCESS) fail("optixModuleCreate: %s: %s", optixGetErrorName(r), log);
    if (getenv("HB_CUDA_DEBUG") && log_size > 1) fprintf(stderr, "hb: optix module log (variant %u):\n%s\n", variant, log);

    auto make_pg = [&](const OptixProgramGroupDesc &d) {
        OptixProgramGroupOptions o = {};
        OptixProgramGroup pg = nullptr;
        char lg[2048];
        size_t ls = sizeof lg;
        OptixResult rr = optixProgramGroupCreate(g.optix, &d, 1, &o, lg, &ls, &pg);
        if (rr != OPTIX_SUCCESS) fail("optixProgramGroupCreate: %s: %s", optixGetErrorName(rr), lg);
        return pg;
    };
    OptixProgramGroupDesc d = {};
    d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    d.raygen.module = p.module;
    const char *rg_names[RG_COUNT] = {"__raygen__render", "__raygen__guides", "__raygen__wf_intersect",
                                      "__raygen__wf_shadow"};
    for (int i = 0; i < RG_COUNT; i++) {
        bool want = kind == PK_WAVEFRONT ? (i == RG_WF_INTERSECT || i == RG_WF_SHADOW)
                    : kind == PK_GUIDES  ? i == RG_GUIDES
                                         : (i == RG_RENDER || i == RG_GUIDES);
        if (!want) continue;
        d.raygen.entryFunctionName = rg_names[i];
        p.rg[i] = make_pg(d);
    }
    d = {};
    d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    d.miss.module = p.module;
    d.miss.entryFunctionName = "__miss__radiance";
    p.ms_rad = make_pg(d);
    d.miss.entryFunctionName = "__miss__shadow";
    p.ms_shadow = make_pg(d);
    d = {};
    d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleCH = p.module;
    d.hitgroup.entryFunctionNameCH = "__closesthit__radiance";
    d.hitgroup.moduleAH = p.module;
    d.hitgroup.entryFunctionNameAH = "__anyhit__radiance";
    p.hg_rad = make_pg(d);
    d = {};
    d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    d.hitgroup.moduleAH = p.module;
    d.hitgroup.entryFunctionNameAH = "__anyhit__shadow";
    p.hg_shadow = make_pg(d);

    std::vector<OptixProgramGroup> groups;
    for (int i = 0; i < RG_COUNT; i++)
        if (p.rg[i]) groups.push_back(p.rg[i]);
    for (OptixProgramGroup pg : {p.ms_rad, p.ms_shadow, p.hg_rad, p.hg_shadow}) groups.push_back(pg);
    OptixPipelineLinkOptions plo = {};
    plo.maxTraceDepth = 1;
    log_size = sizeof log;
    r = optixPipelineCreate(g.optix, &pco, &plo, groups.data(), (unsigned)groups.size(), log, &log_size, &p.pipe);
    if (r != OPTIX_SUCCESS) fail("optixPipelineCreate: %s: %s", optixGetErrorName(r), log);
    if (getenv("HB_CUDA_DEBUG") && log_size > 1) fprintf(stderr, "hb: optix pipeline log:\n%s\n", log);
    if (getenv("HB_CUDA_DEBUG") && p.rg[RG_RENDER]) {
        OptixStackSizes ss = {};
        OX(optixProgramGroupGetStackSize(p.rg[RG_RENDER], &ss, p.pipe));
        fprintf(stderr, "hb: raygen stack: css %u dss %u\n", ss.cssRG, ss.dssDC);
    }

    for (int i = 0; i < RG_COUNT; i++) {
        SbtRecord rec;
        if (!p.rg[i]) continue;
        OX(optixSbtRecordPackHeader(p.rg[i], &rec));
        upload(p.sbt_rg[i], &rec, sizeof rec, g.stream);
    }
    SbtRecord ms[2], hg[2];
    OX(optixSbtRecordPackHeader(p.ms_rad, &ms[0]));
    OX(optixSbtRecordPackHeader(p.ms_shadow, &ms[1]));
    OX(optixSbtRecordPackHeader(p.hg_rad, &hg[0]));
    OX(optixSbtRecordPackHeader(p.hg_shadow, &hg[1]));
    upload(p.sbt_miss, ms, sizeof ms, g.stream);
    upload(p.sbt_hit, hg, sizeof hg, g.stream);
    CK(cu.cuStreamSynchronize(g.stream));
    p.ok = true;
    lap(kind == PK_MEGAKERNEL ? "pipeline mk" : kind == PK_GUIDES ? "pipeline guides" : "pipeline", variant & 15);
    return p;
}

OptixShaderBindingTable sbt_for(Pipeline &p, Raygen rg) {
    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord = p.sbt_rg[rg].ptr;
    sbt.missRecordBase = p.sbt_miss.ptr;
    sbt.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt.missRecordCount = 2;
    sbt.hitgroupRecordBase = p.sbt_hit.ptr;
    sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    sbt.hitgroupRecordCount = 2;
    return sbt;
}

// `max_grid` (in 256-thread blocks) marks the grid-stride wavefront kernels. Those run 64-thread blocks: at their
// 160-230 registers a 256-thread block leaves an SM at 8 resident warps, 64-thread blocks fill it to 10-12 (flange
// 86 -> 77 ms, pavilion 104 -> 96 ms at 128 spp on Pro 6000; glass and caustics unchanged).
void launch_kernel(CUfunction f, unsigned n, void **args, unsigned max_grid = 0) {
    const unsigned block = max_grid ? 64u : 256u;
    unsigned grid = (n + block - 1) / block;
    if (max_grid) max_grid *= 256u / block;
    if (max_grid && grid > max_grid) grid = max_grid;
    if (grid == 0) return;
    CK(cu.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, g.stream, args, nullptr));
}

// Wavefront / resolve kernels for feature bits `v`, JIT-loaded on first use.
Globals::KMod &kmod(unsigned v) {
    const unsigned ki = (v & 8u) ? 8u : (v & 7u);
    Globals::KMod &k = g.kmods[ki];
    if (k.mod) return k;
    const std::string &pk = g.kptx[ki];
    if (pk.empty()) fail("no wavefront kernels for variant %u", v);
    Lap lap;
    // HB_WF_MAXREG caps the registers of the wavefront kernels at JIT time (occupancy vs. spills experiments).
    if (const char *mr = getenv("HB_WF_MAXREG")) {
        CUjit_option opt[1] = {CU_JIT_MAX_REGISTERS};
        void *val[1] = {(void *)(uintptr_t)atoi(mr)};
        CK(cu.cuModuleLoadDataEx(&k.mod, pk.c_str(), 1, opt, val));
    } else {
        CK(cu.cuModuleLoadData(&k.mod, pk.c_str()));
    }
    CK(cu.cuModuleGetFunction(&k.resolve, k.mod, "nb_resolve"));
    CK(cu.cuModuleGetFunction(&k.pack3, k.mod, "nb_pack3"));
    CK(cu.cuModuleGetFunction(&k.wf_shade, k.mod, "wf_shade"));
    CK(cu.cuModuleGetFunction(&k.wf_resolve, k.mod, "wf_resolve"));
    CK(cu.cuModuleGetFunction(&k.display, k.mod, "nb_display"));
    CK(cu.cuModuleGetFunction(&k.temporal, k.mod, "nb_temporal"));
    CK(cu.cuModuleGetFunction(&k.temporal_keep, k.mod, "nb_temporal_keep"));
    CK(cu.cuModuleGetFunction(&k.adapt_check, k.mod, "nb_adapt_check"));
    CK(cu.cuModuleGetFunction(&k.adapt_dilate, k.mod, "nb_adapt_dilate"));
    size_t sz = 0;
    CK(cu.cuModuleGetGlobal(&k.params, &sz, k.mod, "params"));
    if (sz != sizeof(NbLaunch)) fail("wavefront module params size %zu != %zu", sz, sizeof(NbLaunch));
    lap("kernels", ki);
    return k;
}

void init_locked(const char *ptx_pt, size_t ptx_pt_len, const char *const *ptx_k, const size_t *ptx_k_len, const float *tab,
                 size_t n_tab, const uint32_t *sobol, size_t n_sobol, const float *ftab, size_t n_ftab,
                 const float *guide_random, size_t n_guide_random) {
    std::string e;
    Lap lap;
    if (!load_cuda(e)) fail("%s", e.c_str());
    CK(cu.cuInit(0));
    lap("driver");
    int count = 0;
    CK(cu.cuDeviceGetCount(&count));
    if (count <= 0) fail("no CUDA device");
    int ordinal = 0;
    if (const char *s = getenv("HB_CUDA_DEVICE")) ordinal = atoi(s);
    if (ordinal < 0 || ordinal >= count) ordinal = 0;
    CK(cu.cuDeviceGet(&g.dev, ordinal));
    int major = 0;
    CK(cu.cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g.dev));
    char name[256] = {};
    CK(cu.cuDeviceGetName(name, sizeof name - 1, g.dev));
    g.name = name;
    if (major < 5) fail("%s is too old for OptiX (compute capability %d)", name, major);
    CK(cu.cuDevicePrimaryCtxRetain(&g.ctx, g.dev));
    make_current();
    CK(cu.cuStreamCreate(&g.stream, CU_STREAM_NON_BLOCKING));
    for (auto &ev : g.ev) CK(cu.cuEventCreate(&ev, CU_EVENT_DEFAULT));
    lap("context");

    OptixResult r = optixInit();
    if (r != OPTIX_SUCCESS) fail("optixInit: %s (driver without OptiX %d support?)", optixGetErrorName(r), OPTIX_VERSION);
    OptixDeviceContextOptions o = {};
    o.logCallbackFunction = optix_log;
    o.logCallbackLevel = 4;
    OX(optixDeviceContextCreate(g.ctx, &o, &g.optix));
    lap("optix");

    g.ptx_pt.assign(ptx_pt, ptx_pt_len);
    for (int v = 0; v < 9; v++) g.kptx[v].assign(ptx_k[v], ptx_k_len[v]);
    kmod(0);
    CK(cu.cuDeviceGetAttribute(&g.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, g.dev));

    upload(g.tab, tab, n_tab * sizeof(float), g.stream);
    upload(g.sobol, sobol, n_sobol * sizeof(uint32_t), g.stream);
    upload(g.ftab, ftab, n_ftab * sizeof(float), g.stream);
    upload(g.guide_random, guide_random, n_guide_random * sizeof(float), g.stream);
    CK(cu.cuStreamSynchronize(g.stream));
    lap("tables");
}

}  // namespace

// -------------------------------------------------------------------------------------------------------------------
// scenes
// -------------------------------------------------------------------------------------------------------------------

struct NbcScene {
    DBuf tris, triv, mats, objinv, lights, sel_cdf, sel_pdf, meshl, mesh_alias, t2m, p2t, env_px, env_alias;
    DBuf tex_px, tex_desc, tex_mats, tex_uv, mat_thin, contact_tri, contact_lists, contact_idx;
    bool has_texture = false;
    DBuf verts[2], gas[2], temp[2];
    OptixTraversableHandle handle[2] = {0, 0};
    uint32_t n_group[2] = {0, 0};
    bool allow_update = false;
    size_t temp_update_size[2] = {0, 0};
    double last_refit_ms = 0.0;
    bool pending_refit_timing = false;
    // Temporal filter history (animation sessions).
    DBuf hist_hdr[2], hist_alb, hist_nrm, hist_depth;
    int hist_cur = 0;
    bool hist_valid = false;
    unsigned hist_w = 0, hist_h = 0;
    float prev_cam[14] = {};
    float prev_aperture = 0.0f, prev_focus = 0.0f;
};

namespace {

uint32_t geometry_flags(int group) {
    return group == 0 ? OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT : OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
}

void build_gas(NbcScene *s, int k, bool update) {
    uint32_t flags = geometry_flags(k);
    CUdeviceptr vb = s->verts[k].ptr;
    OptixBuildInput bi = {};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = 12;
    bi.triangleArray.numVertices = 3 * s->n_group[k];
    bi.triangleArray.vertexBuffers = &vb;
    bi.triangleArray.flags = &flags;
    bi.triangleArray.numSbtRecords = 1;
    OptixAccelBuildOptions ao = {};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | (s->allow_update ? OPTIX_BUILD_FLAG_ALLOW_UPDATE : 0);
    ao.operation = update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD;
    OptixAccelBufferSizes sz = {};
    OX(optixAccelComputeMemoryUsage(g.optix, &ao, &bi, 1, &sz));
    size_t temp = update ? sz.tempUpdateSizeInBytes : sz.tempSizeInBytes;
    if (!update) {
        if (s->allow_update) temp = sz.tempSizeInBytes > sz.tempUpdateSizeInBytes ? sz.tempSizeInBytes : sz.tempUpdateSizeInBytes;
        s->temp[k].reserve(temp);
        s->gas[k].reserve(sz.outputSizeInBytes);
    }
    OX(optixAccelBuild(g.optix, g.stream, &ao, &bi, 1, s->temp[k].ptr, s->temp[k].size, s->gas[k].ptr, s->gas[k].size,
                       &s->handle[k], nullptr, 0));
}

void destroy_scene(NbcScene *s) {
    if (!s) return;
    for (DBuf *b : {&s->tris, &s->triv, &s->mats, &s->objinv, &s->lights, &s->sel_cdf, &s->sel_pdf, &s->meshl,
                    &s->mesh_alias, &s->t2m, &s->p2t, &s->env_px, &s->env_alias, &s->verts[0], &s->verts[1],
                    &s->gas[0], &s->gas[1], &s->temp[0], &s->temp[1], &s->hist_hdr[0], &s->hist_hdr[1], &s->hist_alb,
                    &s->hist_nrm, &s->hist_depth, &s->tex_px, &s->tex_desc, &s->tex_mats, &s->tex_uv,
                    &s->mat_thin, &s->contact_tri, &s->contact_lists, &s->contact_idx})
        b->free();
    delete s;
}

void ensure_image_buffers(size_t npx) {
    g.acc_c.reserve(npx * 16);
    g.acc_a.reserve(npx * 16);
    g.acc_n.reserve(npx * 16);
}

// OptiX AOV denoiser on col4/alb4/nrm4 -> out4.
void run_optix_denoiser(unsigned w, unsigned h) {
    Denoiser &d = g.dn;
    Lap lap;
    if (!d.den) {
        OptixDenoiserOptions o = {};
        o.guideAlbedo = 1;
        o.guideNormal = 1;
        OX(optixDenoiserCreate(g.optix, OPTIX_DENOISER_MODEL_KIND_AOV, &o, &d.den));
    }
    if (d.w != w || d.h != h) {
        OptixDenoiserSizes sz = {};
        OX(optixDenoiserComputeMemoryResources(d.den, w, h, &sz));
        d.state_size = sz.stateSizeInBytes;
        d.scratch_size = sz.withoutOverlapScratchSizeInBytes;
        d.state.reserve(d.state_size);
        d.scratch.reserve(d.scratch_size);
        d.intensity.reserve(sizeof(float));
        OX(optixDenoiserSetup(d.den, g.stream, w, h, d.state.ptr, d.state_size, d.scratch.ptr, d.scratch_size));
        d.w = w;
        d.h = h;
        lap("denoiser setup");
    }
    auto img = [&](DBuf &b) {
        OptixImage2D im = {};
        im.data = b.ptr;
        im.width = w;
        im.height = h;
        im.rowStrideInBytes = w * 16;
        im.pixelStrideInBytes = 16;
        im.format = OPTIX_PIXEL_FORMAT_FLOAT4;
        return im;
    };
    OptixImage2D in = img(g.col4), alb = img(g.alb4), nrm = img(g.nrm4), out = img(g.out4);
    OX(optixDenoiserComputeIntensity(d.den, g.stream, &in, d.intensity.ptr, d.scratch.ptr, d.scratch_size));
    OptixDenoiserParams dp = {};
    dp.hdrIntensity = d.intensity.ptr;
    dp.blendFactor = 0.0f;
    OptixDenoiserGuideLayer gl = {};
    gl.albedo = alb;
    gl.normal = nrm;
    OptixDenoiserLayer layer = {};
    layer.input = in;
    layer.output = out;
    OX(optixDenoiserInvoke(d.den, g.stream, &dp, d.state.ptr, d.state_size, &gl, &layer, 1, 0, 0, d.scratch.ptr,
                           d.scratch_size));
}

void oidn_check(const char *what) {
    const char *m = nullptr;
    int e = g.oidn.getDeviceError(g.oidn.dev, &m);
    if (e != 0) fail("OIDN %s: %s (%d)", what, m ? m : "?", e);
}

bool oidn_load_locked(const char *path, std::string &err) {
    Oidn &o = g.oidn;
    if (o.tried) {
        err = o.err;
        return o.dev != nullptr;
    }
    o.tried = true;
    const char *names[] = {path, nullptr};
    o.lib = path && *path ? load_lib(names) : nullptr;
    if (!o.lib) {
        o.err = std::string("cannot load OIDN from ") + (path ? path : "(no path)");
        err = o.err;
        return false;
    }
#define NB_OIDN(field, sym)                                       \
    o.field = (decltype(o.field))load_sym(o.lib, sym);            \
    if (!o.field) {                                               \
        o.err = std::string("OIDN lacks ") + sym;                 \
        err = o.err;                                              \
        return false;                                             \
    }
    NB_OIDN(newCUDADevice, "oidnNewCUDADevice")
    NB_OIDN(commitDevice, "oidnCommitDevice")
    NB_OIDN(getDeviceError, "oidnGetDeviceError")
    NB_OIDN(newSharedBuffer, "oidnNewSharedBuffer")
    NB_OIDN(releaseBuffer, "oidnReleaseBuffer")
    NB_OIDN(newFilter, "oidnNewFilter")
    NB_OIDN(setFilterImage, "oidnSetFilterImage")
    NB_OIDN(setFilterBool, "oidnSetFilterBool")
    NB_OIDN(setFilterInt, "oidnSetFilterInt")
    NB_OIDN(commitFilter, "oidnCommitFilter")
    NB_OIDN(executeFilterAsync, "oidnExecuteFilterAsync")
    NB_OIDN(releaseFilter, "oidnReleaseFilter")
#undef NB_OIDN
    int ord = 0;
    if (const char *sd = getenv("HB_CUDA_DEVICE")) ord = atoi(sd);
    o.dev = o.newCUDADevice(&ord, &g.stream, 1);
    if (!o.dev) {
        o.err = "oidnNewCUDADevice failed (no CUDA device module next to the OIDN library?)";
        err = o.err;
        return false;
    }
    o.commitDevice(o.dev);
    const char *m = nullptr;
    if (o.getDeviceError(o.dev, &m) != 0) {
        o.err = std::string("OIDN CUDA device: ") + (m ? m : "?");
        o.dev = nullptr;
        err = o.err;
        return false;
    }
    return true;
}

// OIDN "RT" filter (HDR, albedo + normal guides) on col3/alb3/nrm3 -> out3, enqueued on our stream.
// `prefilter`: denoise the albedo and normal guides in place first and run the beauty filter with cleanAux (Cycles'
// default "accurate" prefilter), instead of handing OIDN the noisy guides.
void run_oidn(unsigned w, unsigned h, int quality, bool prefilter) {
    Oidn &o = g.oidn;
    CUdeviceptr want[4] = {g.col3.ptr, g.alb3.ptr, g.nrm3.ptr, g.out3.ptr};
    bool rebind = o.w != w || o.h != h || o.quality != quality || o.prefilter != (int)prefilter || !o.filt;
    for (int i = 0; i < 4; i++) rebind |= want[i] != o.ptrs[i];
    if (rebind) {
        if (o.filt) o.releaseFilter(o.filt);
        for (auto &f : o.filt_aux)
            if (f) o.releaseFilter(f), f = nullptr;
        for (auto &b : o.bufs)
            if (b) o.releaseBuffer(b), b = nullptr;
        size_t bytes = (size_t)w * h * 12;
        for (int i = 0; i < 4; i++) {
            o.bufs[i] = o.newSharedBuffer(o.dev, (void *)want[i], bytes);
            o.ptrs[i] = want[i];
        }
        o.filt = o.newFilter(o.dev, "RT");
        const char *names[4] = {"color", "albedo", "normal", "output"};
        for (int i = 0; i < 4; i++) o.setFilterImage(o.filt, names[i], o.bufs[i], 3 /*FLOAT3*/, w, h, 0, 12, (size_t)w * 12);
        o.setFilterBool(o.filt, "hdr", true);
        o.setFilterBool(o.filt, "cleanAux", prefilter);
        if (quality) o.setFilterInt(o.filt, "quality", quality);
        o.commitFilter(o.filt);
        oidn_check("commit");
        if (prefilter) {
            const char *aux[2] = {"albedo", "normal"};
            for (int k = 0; k < 2; k++) {
                o.filt_aux[k] = o.newFilter(o.dev, "RT");
                o.setFilterImage(o.filt_aux[k], aux[k], o.bufs[1 + k], 3, w, h, 0, 12, (size_t)w * 12);
                o.setFilterImage(o.filt_aux[k], "output", o.bufs[1 + k], 3, w, h, 0, 12, (size_t)w * 12);
                if (quality) o.setFilterInt(o.filt_aux[k], "quality", quality);
                o.commitFilter(o.filt_aux[k]);
                oidn_check("commit prefilter");
            }
        }
        o.w = w;
        o.h = h;
        o.quality = quality;
        o.prefilter = prefilter;
    }
    if (prefilter) {
        o.executeFilterAsync(o.filt_aux[0]);
        o.executeFilterAsync(o.filt_aux[1]);
    }
    o.executeFilterAsync(o.filt);
    oidn_check("execute");
}

float elapsed(CUevent a, CUevent b) {
    float ms = 0.0f;
    if (cu.cuEventElapsedTime(&ms, a, b) != CUDA_SUCCESS) return 0.0f;
    return ms;
}

}  // namespace

extern "C" {

int nbc_init(const char *ptx_pt, size_t ptx_pt_len, const char *const *ptx_kernels, const size_t *ptx_kernels_len, const float *tab,
             size_t n_tab, const uint32_t *sobol, size_t n_sobol, const float *ftab, size_t n_ftab,
             const float *guide_random, size_t n_guide_random, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (g.inited) {
        if (!g.init_err.empty()) {
            set_err(err, errlen, g.init_err);
            return 1;
        }
        return 0;
    }
    g.inited = true;
    try {
        if (!ptx_pt || ptx_pt_len == 0 || !ptx_kernels || !ptx_kernels_len || ptx_kernels_len[0] == 0)
            fail("this build has no CUDA kernels (nvcc was not found when it was compiled)");
        init_locked(ptx_pt, ptx_pt_len, ptx_kernels, ptx_kernels_len, tab, n_tab, sobol, n_sobol, ftab, n_ftab,
                    guide_random, n_guide_random);
    } catch (const Fail &f) {
        g.init_err = f.msg;
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

int nbc_set_extra_ptx(uint32_t kind, const char *ptx, size_t len) {
    std::lock_guard<std::mutex> lk(g.mu);
    std::string &dst = kind == 2 ? g.ptx_mk : g.ptx_g;
    dst.assign(ptx ? ptx : "", ptx ? len : 0);
    return 0;
}

int nbc_prewarm(uint32_t variant, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.inited || !g.init_err.empty()) {
        set_err(err, errlen, "CUDA backend not initialised");
        return 1;
    }
    try {
        make_current();
        pipeline(variant & 15u);
        kmod(variant & 15u);
        // Guides only run in non-textured scenes (variants without the extended bit).
        if (!(variant & 8u) && g.ptx_g.size() > 1) pipeline(variant & 15u, PK_GUIDES);
    } catch (const Fail &f) {
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

int nbc_oidn_load(const char *lib_path, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.inited || !g.init_err.empty()) {
        set_err(err, errlen, "CUDA backend not initialised");
        return 1;
    }
    try {
        make_current();
        std::string e;
        if (!oidn_load_locked(lib_path, e)) {
            set_err(err, errlen, e);
            return 1;
        }
    } catch (const Fail &f) {
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

int nbc_set_agx_lut(uint32_t n, const float *data, const float *m, float lo, float hi, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    try {
        make_current();
        upload(g.agx_lut, data, (size_t)n * n * n * 12, g.stream);
        CK(cu.cuStreamSynchronize(g.stream));
        g.agx_n = n;
        memcpy(g.agx_m, m, sizeof g.agx_m);
        g.agx_lo = lo;
        g.agx_hi = hi;
    } catch (const Fail &f) {
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

int nbc_device_name(char *out, int len) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!g.inited || !g.init_err.empty()) return 1;
    snprintf(out, (size_t)len, "%s", g.name.c_str());
    return 0;
}

NbcScene *nbc_scene_create(const NbcSceneDesc *d, double *build_ms, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    NbcScene *s = new NbcScene();
    try {
        make_current();
        CUstream st = g.stream;
        upload(s->tris, d->tris, (size_t)d->n_tris * sizeof(NbTriG), st);
        upload(s->triv, d->triv, (size_t)d->n_tris * sizeof(NbTriV), st);
        upload(s->mats, d->mats, (size_t)d->n_mats * sizeof(NbMatG), st);
        upload(s->objinv, d->objinv, (size_t)d->n_objinv_rows * 16, st);
        upload(s->lights, d->lights, (size_t)d->n_lights * sizeof(NbLightG), st);
        upload(s->sel_cdf, d->sel_cdf, (size_t)d->n_sel_cdf * 4, st);
        upload(s->sel_pdf, d->sel_pdf, (size_t)d->n_sel_pdf * 4, st);
        upload(s->meshl, d->meshl, (size_t)d->n_meshl * sizeof(NbMeshL), st);
        upload(s->mesh_alias, d->mesh_alias, (size_t)d->n_mesh_alias * sizeof(NbAlias), st);
        upload(s->t2m, d->tri_to_mesh, (size_t)d->n_tri_to_mesh * 4, st);
        upload(s->p2t, d->prim_to_tri, (size_t)d->n_prim_to_tri * 4, st);
        upload(s->env_px, d->env_px, (size_t)d->n_env_px * 16, st);
        upload(s->env_alias, d->env_alias, (size_t)d->n_env_alias * sizeof(NbAlias), st);
        if (d->n_mat_thin > 0) upload(s->mat_thin, d->mat_thin, (size_t)d->n_mat_thin * 16, st);
        if (d->n_contact_tri > 0) {
            upload(s->contact_tri, d->contact_tri, (size_t)d->n_contact_tri * 4, st);
            upload(s->contact_lists, d->contact_lists, (size_t)d->n_contact_lists * sizeof(NbContactList), st);
            // An empty partner list comes with a dangling (non-null) pointer: copy nothing, just allocate.
            upload(s->contact_idx, d->contact_idx, (size_t)d->n_contact_idx * 4, st);
        }
        s->has_texture = d->n_tex_px > 0 && d->n_tex_desc > 0;
        if (s->has_texture) {
            upload(s->tex_px, d->tex_px, (size_t)d->n_tex_px * 4, st);
            upload(s->tex_desc, d->tex_desc, (size_t)d->n_tex_desc * sizeof(NbImageDesc), st);
            upload(s->tex_mats, d->tex_mats, (size_t)d->n_tex_mats * sizeof(NbTexMat), st);
            upload(s->tex_uv, d->tex_uv, (size_t)d->n_tex_uv * sizeof(NbTexTri), st);
        }
        s->allow_update = d->allow_update != 0;
        CK(cu.cuEventRecord(g.ev[0], st));
        for (int k = 0; k < 2; k++) {
            s->n_group[k] = d->n_group_tris[k];
            if (s->n_group[k] == 0) continue;
            upload(s->verts[k], d->verts[k], (size_t)s->n_group[k] * 36, st);
            build_gas(s, k, false);
        }
        CK(cu.cuEventRecord(g.ev[1], st));
        CK(cu.cuStreamSynchronize(st));
        if (build_ms) *build_ms = elapsed(g.ev[0], g.ev[1]);
        // With only one group, both handles point at it (the kernels test has_transparent / n_opaque first).
        if (s->n_group[0] == 0) s->handle[0] = s->handle[1];
        if (s->n_group[1] == 0) s->handle[1] = s->handle[0];
    } catch (const Fail &f) {
        destroy_scene(s);
        set_err(err, errlen, f.msg);
        return nullptr;
    }
    return s;
}

void nbc_scene_destroy(NbcScene *s) {
    std::lock_guard<std::mutex> lk(g.mu);
    if (!s) return;
    if (g.ctx) cu.cuCtxSetCurrent(g.ctx);
    if (g.stream) cu.cuStreamSynchronize(g.stream);
    destroy_scene(s);
}

int nbc_scene_update(NbcScene *s, const NbcWrite *writes, uint32_t n_writes, uint32_t group_mask, int rebuild,
                     char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    try {
        make_current();
        for (uint32_t i = 0; i < n_writes; i++) {
            const NbcWrite &w = writes[i];
            DBuf *b = nullptr;
            switch (w.buf) {
                case NBC_TRIS: b = &s->tris; break;
                case NBC_TRIV: b = &s->triv; break;
                case NBC_VERTS0: b = &s->verts[0]; break;
                case NBC_VERTS1: b = &s->verts[1]; break;
                case NBC_OBJINV: b = &s->objinv; break;
                default: fail("bad buffer id %u", w.buf);
            }
            if (w.offset + w.size > b->size) fail("write out of range (buffer %u)", w.buf);
            if (w.size) CK(cu.cuMemcpyHtoDAsync(b->ptr + w.offset, w.src, w.size, g.stream));
        }
        CK(cu.cuEventRecord(g.ev[6], g.stream));
        for (int k = 0; k < 2; k++) {
            if (!(group_mask & (1u << k)) || s->n_group[k] == 0) continue;
            if (!s->allow_update) fail("scene was not created for updates");
            build_gas(s, k, !rebuild);
        }
        CK(cu.cuEventRecord(g.ev[7], g.stream));
        s->pending_refit_timing = true;
        if (s->n_group[0] == 0) s->handle[0] = s->handle[1];
        if (s->n_group[1] == 0) s->handle[1] = s->handle[0];
    } catch (const Fail &f) {
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

int nbc_render(NbcScene *s, const NbcRenderDesc *rd, NbcRenderOut *out, char *err, int errlen) {
    std::lock_guard<std::mutex> lk(g.mu);
    try {
        make_current();
        CUstream st = g.stream;
        const unsigned w = rd->P.width, h = rd->P.height;
        const size_t npx = (size_t)w * h;
        ensure_image_buffers(npx);
        unsigned variant = (rd->fc_transparent ? 1u : 0u) | (rd->fc_volume ? 2u : 0u) | (rd->fc_transmission ? 4u : 0u) |
                           (rd->fc_ext ? 8u : 0u);
        bool wavefront = true;
        if (const char *e = getenv("HB_CUDA_WAVEFRONT")) wavefront = atoi(e) != 0;
        Pipeline &p = pipeline(variant, wavefront ? PK_WAVEFRONT : PK_MEGAKERNEL);
        Globals::KMod &km = kmod(variant);

        NbLaunch L = {};
        L.P = rd->P;
        L.gas_opaque = s->handle[0];
        L.gas_transp = s->handle[1];
        L.tris = s->tris.ptr;
        L.triv = s->triv.ptr;
        L.mats = s->mats.ptr;
        L.objinv = s->objinv.ptr;
        L.lights = s->lights.ptr;
        L.sel_cdf = s->sel_cdf.ptr;
        L.sel_pdf = s->sel_pdf.ptr;
        L.meshl = s->meshl.ptr;
        L.mesh_alias = s->mesh_alias.ptr;
        L.tri_to_mesh = s->t2m.ptr;
        L.env_px = s->env_px.ptr;
        L.env_alias = s->env_alias.ptr;
        L.tab = g.tab.ptr;
        L.sobol = g.sobol.ptr;
        L.ftab = g.ftab.ptr;
        L.prim_to_tri = s->p2t.ptr;
        L.guide_random = g.guide_random.ptr;
        L.acc_c = g.acc_c.ptr;
        L.acc_a = g.acc_a.ptr;
        L.acc_n = g.acc_n.ptr;
        L.fc_transparent = variant & 1;
        L.fc_volume = (variant >> 1) & 1;
        L.fc_transmission = (variant >> 2) & 1;
        L.fc_ext = (variant >> 3) & 1;
        L.has_texture = s->has_texture ? 1u : 0u;
        L.tex_px = s->tex_px.ptr;
        L.tex_desc = s->tex_desc.ptr;
        L.tex_mats = s->tex_mats.ptr;
        L.tex_uv = s->tex_uv.ptr;
        L.mat_thin = s->mat_thin.ptr;
        L.contact_tri = s->contact_tri.ptr;
        L.contact_lists = s->contact_lists.ptr;
        L.contact_idx = s->contact_idx.ptr;
        L.use_ser = 1;
        if (const char *e = getenv("HB_CUDA_SER")) L.use_ser = atoi(e) != 0;

        // One launch-parameter slot per launch, so launches queue back to back without host waits.
        unsigned batch = rd->batch ? rd->batch : rd->sample_count;
        size_t wf_max_paths = 16u << 20;  // path records ~280 B each (cuda_pt.rs PATHS_PER_LAUNCH)
        if (const char *e = getenv("HB_WF_MAX_PATHS")) wf_max_paths = (size_t)strtoull(e, nullptr, 10);
        unsigned max_steps = 1;
        if (wavefront) {
            unsigned wb = (unsigned)(wf_max_paths / (npx ? npx : 1));
            if (wb < 1) wb = 1;
            if (batch > wb) batch = wb;
            max_steps = rd->fc_transparent ? rd->P.max_bounce + 10
                        : rd->fc_transmission ? rd->P.max_bounce + 2
                                              : (rd->P.max_bounce < 8 ? rd->P.max_bounce : 8) + 2;
            if (max_steps > 60) max_steps = 60;
            size_t n = npx * (size_t)batch;
            g.wf_rays.reserve(n * 32);
            g.wf_states.reserve(n * 48);
            g.wf_hits.reserve(n * 16);
            g.wf_outs.reserve(n * 48);
            g.wf_shadows.reserve(n * 2 * 64);
            g.wf_q0.reserve(n * 4);
            g.wf_q1.reserve(n * 4);
            g.wf_ctrl.reserve(128 * 4);
            L.use_ser = 0;
            L.wf_rays = g.wf_rays.ptr;
            L.wf_states = g.wf_states.ptr;
            L.wf_hits = g.wf_hits.ptr;
            L.wf_outs = g.wf_outs.ptr;
            L.wf_shadows = g.wf_shadows.ptr;
            L.wf_q0 = g.wf_q0.ptr;
            L.wf_q1 = g.wf_q1.ptr;
            L.wf_ctrl = g.wf_ctrl.ptr;
        }
        const bool adaptive = wavefront && rd->adapt_threshold > 0.0f && rd->adapt_step > 0 && rd->sample_start == 0;
        out->adapt_checks = 0;
        out->adapt_active_end = (uint32_t)npx;
        out->adapt_samples = (uint64_t)npx * rd->sample_count;
        L.wf_nact = (uint32_t)npx;
        L.act_list = 0;
        L.acc_h = 0;
        unsigned max_grid = (unsigned)(g.sm_count > 0 ? g.sm_count : 64) * 16u;
        const bool wf_stats = wavefront && getenv("HB_WF_STATS") != nullptr;
        std::vector<uint64_t> stat_paths(64, 0), stat_shadows(64, 0);
        // One wavefront batch whose max_steps launch records start at `slot0` (device): camera rays, then
        // intersect -> shade -> shadow per bounce step, then the per-pixel sums of the batch's `nres` pixels.
        auto run_batch = [&](CUdeviceptr slot0, unsigned n, unsigned nres) {
            OptixShaderBindingTable sbt_is = sbt_for(p, RG_WF_INTERSECT), sbt_sh = sbt_for(p, RG_WF_SHADOW);
            unsigned lw = n < (1u << 18) ? n : (1u << 18);
            CK(cu.cuMemcpyDtoDAsync(km.params, slot0, sizeof(NbLaunch), st));
            CK(cu.cuMemsetD8Async(g.wf_ctrl.ptr, 0, 128 * 4, st));
            // Step 0 needs no queue: the intersect and shade kernels start every path from its camera ray.
            for (unsigned step = 0; step < max_steps; step++) {
                CUdeviceptr slot = slot0 + step * sizeof(NbLaunch);
                OX(optixLaunch(p.pipe, st, slot, sizeof(NbLaunch), &sbt_is, lw, 1, 1));
                void *args[] = {&step};
                launch_kernel(km.wf_shade, n, args, max_grid);
                OX(optixLaunch(p.pipe, st, slot, sizeof(NbLaunch), &sbt_sh, lw, 1, 1));
            }
            launch_kernel(km.wf_resolve, nres, nullptr);
            if (wf_stats) {
                // Diagnostic: live paths entering each bounce step and shadow rays per step, summed over batches.
                uint32_t c[128];
                CK(cu.cuMemcpyDtoHAsync(c, g.wf_ctrl.ptr, sizeof c, st));
                CK(cu.cuStreamSynchronize(st));
                stat_paths[0] += n;
                for (unsigned k = 1; k < max_steps && k < 64; k++) stat_paths[k] += c[k];
                for (unsigned k = 0; k < max_steps && k < 64; k++) stat_shadows[k] += c[64 + k];
            }
        };
        std::vector<NbLaunch> slots;
        CK(cu.cuEventRecord(g.ev[0], st));
        if (adaptive) {
            // Adaptive sampling (crate::adaptive): the active pixels take the samples up to the next convergence
            // check in as few batches as the path buffers allow; the check and the neighbourhood rule then compact
            // the pixels that keep sampling into act_list (its length is read back, one host wait per check).
            g.acc_h.reserve(npx * 16);
            g.adapt_own.reserve(npx);
            g.act_list.reserve(npx * 4);
            g.adapt_cnt.reserve(16);
            L.acc_h = g.acc_h.ptr;
            const size_t cap_paths = npx * (size_t)batch;  // path buffers were sized for this
            const unsigned first = rd->adapt_first, astep = rd->adapt_step;
            g.launch.reserve((max_steps + 1) * sizeof(NbLaunch));
            slots.resize(max_steps);
            uint32_t nact = (uint32_t)npx;
            uint64_t traced = 0;
            unsigned done = 0;
            while (done < rd->sample_count) {
                unsigned stop = done < first ? first : ((done | (astep - 1)) + 1);
                if (stop > rd->sample_count) stop = rd->sample_count;
                while (done < stop) {
                    size_t capn = cap_paths / nact;
                    unsigned cnt = stop - done;
                    if (capn < 1) capn = 1;
                    if (cnt > capn) cnt = (unsigned)capn;
                    L.P.sample_start = done;
                    L.P.sample_count = cnt;
                    L.wf_nact = nact;
                    L.wf_paths = nact * cnt;
                    for (unsigned step = 0; step < max_steps; step++) {
                        slots[step] = L;
                        slots[step].wf_step = step;
                    }
                    // Stream-ordered: this copy runs after the previous batch's launches finished with the records.
                    CK(cu.cuMemcpyHtoDAsync(g.launch.ptr, slots.data(), max_steps * sizeof(NbLaunch), st));
                    run_batch(g.launch.ptr, nact * cnt, nact);
                    traced += (uint64_t)nact * cnt;
                    done += cnt;
                }
                if (done < rd->sample_count && done >= first && done % astep == 0) {
                    CUdeviceptr ac = g.acc_c.ptr, aa = g.acc_a.ptr, ah = g.acc_h.ptr, own = g.adapt_own.ptr;
                    CUdeviceptr lst = g.act_list.ptr, cnt_p = g.adapt_cnt.ptr;
                    unsigned npx32 = (unsigned)npx;
                    float thr = rd->adapt_threshold;
                    void *cargs[] = {&ac, &aa, &ah, &own, &npx32, &thr};
                    launch_kernel(km.adapt_check, npx32, cargs);
                    CK(cu.cuMemsetD8Async(cnt_p, 0, 4, st));
                    unsigned ww = w, hh = h;
                    void *dargs[] = {&own, &ah, &lst, &cnt_p, &ww, &hh};
                    launch_kernel(km.adapt_dilate, npx32, dargs, max_grid);
                    uint32_t n_live = 0;
                    CK(cu.cuMemcpyDtoHAsync(&n_live, cnt_p, 4, st));
                    CK(cu.cuStreamSynchronize(st));
                    out->adapt_checks++;
                    nact = n_live;
                    L.act_list = lst;
                    if (nact == 0) break;
                }
            }
            out->adapt_active_end = nact;
            out->adapt_samples = traced;
            slots.resize(max_steps);  // the guide launch record goes after these
        } else {
            unsigned done = 0;
            while (done < rd->sample_count) {
                L.P.sample_start = rd->sample_start + done;
                L.P.sample_count = batch < rd->sample_count - done ? batch : rd->sample_count - done;
                L.wf_paths = (uint32_t)(npx * L.P.sample_count);
                done += L.P.sample_count;
                for (unsigned step = 0; step < max_steps; step++) {
                    L.wf_step = step;
                    slots.push_back(L);
                }
            }
            // +1: the guide launch.
            g.launch.reserve((slots.size() + 1) * sizeof(NbLaunch));
            if (!slots.empty()) {
                CK(cu.cuMemcpyHtoDAsync(g.launch.ptr, slots.data(), slots.size() * sizeof(NbLaunch), st));
                if (!wavefront) {
                    OptixShaderBindingTable sbt = sbt_for(p, RG_RENDER);
                    for (size_t i = 0; i < slots.size(); i++) {
                        OX(optixLaunch(p.pipe, st, g.launch.ptr + i * sizeof(NbLaunch), sizeof(NbLaunch), &sbt, w, h, 1));
                    }
                } else {
                    for (size_t b = 0; b < slots.size(); b += max_steps) {
                        run_batch(g.launch.ptr + b * sizeof(NbLaunch), slots[b].wf_paths, (unsigned)npx);
                    }
                }
            }
        }
        if (wf_stats) {
            fprintf(stderr, "hb: wf stats (paths / shadow rays per step):");
            for (unsigned k = 0; k < max_steps && k < 64; k++)
                fprintf(stderr, " %u:%llu/%llu", k, (unsigned long long)stat_paths[k], (unsigned long long)stat_shadows[k]);
            fprintf(stderr, "\n");
        }
        CK(cu.cuEventRecord(g.ev[1], st));
        CK(cu.cuEventRecord(g.ev[2], st));
        if (rd->finalize && rd->guides) {
            NbLaunch G = L;
            G.P.sample_start = 0;
            G.P.sample_count = rd->guide_spp;
            // The guide launch uses the slot after the trace ones.
            G.use_ser = 0;
            CUdeviceptr slot = g.launch.ptr + slots.size() * sizeof(NbLaunch);
            // A pageable source is staged by the driver before the call returns.
            CK(cu.cuMemcpyHtoDAsync(slot, &G, sizeof(NbLaunch), st));
            Pipeline &pg = wavefront ? pipeline(variant, PK_GUIDES) : p;
            OptixShaderBindingTable gsbt = sbt_for(pg, RG_GUIDES);
            OX(optixLaunch(pg.pipe, st, slot, sizeof(NbLaunch), &gsbt, w, h, 1));
        }
        CK(cu.cuEventRecord(g.ev[3], st));

        out->denoised_ok = 0;
        out->rgba_ok = 0;
        if (rd->finalize) {
            bool want_oidn = rd->denoiser == 2 && w >= 4 && h >= 4 && g.oidn.dev != nullptr;
            bool want_dn = rd->denoiser == 1 && w >= 4 && h >= 4;
            unsigned disp = rd->display;
            if (disp == 2 && g.agx_n < 2) disp = 0;
            bool temporal = rd->temporal && disp && out->rgba;
            bool want3 = rd->want_raw != 0 || want_oidn || (disp && !want_dn) || temporal;
            bool want_depth = rd->want_depth || temporal;
            if (want_oidn) g.out3.reserve(npx * 12);
            if (want_dn) {
                g.col4.reserve(npx * 16);
                g.alb4.reserve(npx * 16);
                g.nrm4.reserve(npx * 16);
                g.out4.reserve(npx * 16);
                g.out3.reserve(npx * 12);
            }
            if (want3) {
                g.col3.reserve(npx * 12);
                g.alb3.reserve(npx * 12);
                g.nrm3.reserve(npx * 12);
            }
            if (want_depth) g.depth.reserve(npx * 4);
            CUdeviceptr acc_c = g.acc_c.ptr, acc_a = g.acc_a.ptr, acc_n = g.acc_n.ptr;
            unsigned npx32 = (unsigned)npx;
            float inv = 1.0f / (float)(rd->total_spp ? rd->total_spp : 1);
            unsigned adaptive = rd->adaptive;
            // Kernel arguments of type float3 (same layout: three packed floats).
            struct F3 {
                float x, y, z;
            };
            F3 cr = {rd->P.right[0], rd->P.right[1], rd->P.right[2]};
            F3 cup = {rd->P.up[0], rd->P.up[1], rd->P.up[2]};
            F3 cf = {rd->P.fwd[0], rd->P.fwd[1], rd->P.fwd[2]};
            CUdeviceptr c4 = want_dn ? g.col4.ptr : 0, a4 = want_dn ? g.alb4.ptr : 0, n4 = want_dn ? g.nrm4.ptr : 0;
            CUdeviceptr c3 = want3 ? g.col3.ptr : 0, a3 = want3 ? g.alb3.ptr : 0, n3 = want3 ? g.nrm3.ptr : 0;
            CUdeviceptr dp = want_depth ? g.depth.ptr : 0;
            void *args[] = {&acc_c, &acc_a, &acc_n, &npx32, &inv, &adaptive, &cr, &cup, &cf, &c4, &a4, &n4, &c3, &a3, &n3, &dp};
            launch_kernel(km.resolve, npx32, args);
            if (want_dn) {
                run_optix_denoiser(w, h);
                CUdeviceptr o4 = g.out4.ptr, o3 = g.out3.ptr;
                void *pargs[] = {&o4, &o3, &npx32};
                launch_kernel(km.pack3, npx32, pargs);
            }
            if (want_oidn) {
                const char *pf = getenv("HB_OIDN_PREFILTER");
                run_oidn(w, h, rd->oidn_quality, pf ? atoi(pf) != 0 : false);
            }
            out->rgba_ok = 0;
            CUdeviceptr hdr = (want_dn || want_oidn) ? g.out3.ptr : g.col3.ptr;
            if (temporal) {
                if (s->hist_w != w || s->hist_h != h) {
                    for (DBuf *b : {&s->hist_hdr[0], &s->hist_hdr[1], &s->hist_alb, &s->hist_nrm}) b->reserve(npx * 12);
                    s->hist_depth.reserve(npx * 4);
                    s->hist_w = w;
                    s->hist_h = h;
                    s->hist_valid = false;
                }
                struct Cam {
                    float v[14];
                } cam, pcam;
                memcpy(cam.v, rd->tcam, sizeof cam.v);
                memcpy(pcam.v, s->prev_cam, sizeof pcam.v);
                // A pinhole is independent of focus distance. Otherwise a focus cut
                // can project to the same pixel with a different blur footprint.
                if (s->prev_aperture != rd->P.aperture ||
                    (rd->P.aperture > 0.0f && s->prev_focus != rd->P.focus)) s->hist_valid = false;
                s->prev_aperture = rd->P.aperture;
                s->prev_focus = rd->P.focus;
                unsigned first = s->hist_valid ? 0u : 1u;
                unsigned same = s->hist_valid && memcmp(cam.v, pcam.v, sizeof cam.v) == 0;
                float alpha = 0.25f, gamma = 1.25f;
                CUdeviceptr cur = hdr, alb = g.alb3.ptr, nrm = g.nrm3.ptr, dep = g.depth.ptr;
                CUdeviceptr ph = s->hist_hdr[1 - s->hist_cur].ptr, pa = s->hist_alb.ptr, pn = s->hist_nrm.ptr,
                            pd = s->hist_depth.ptr, o = s->hist_hdr[s->hist_cur].ptr;
                unsigned ww = w, hh = h;
                void *targs[] = {&cur, &alb, &nrm, &dep, &ph, &pa, &pn, &pd, &o, &ww, &hh, &cam, &pcam, &first, &same,
                                 &alpha, &gamma};
                CK(cu.cuLaunchKernel(km.temporal, (w + 15) / 16, (h + 15) / 16, 1, 16, 16, 1, 0, st, targs, nullptr));
                void *kargs[] = {&alb, &nrm, &dep, &pa, &pn, &pd, &npx32};
                launch_kernel(km.temporal_keep, npx32, kargs);
                hdr = o;
                s->hist_cur = 1 - s->hist_cur;
                s->hist_valid = true;
                memcpy(s->prev_cam, rd->tcam, sizeof s->prev_cam);
            }
            if (disp && out->rgba) {
                g.rgba.reserve(npx * 4);
                CUdeviceptr src = hdr, dst = g.rgba.ptr, lut = g.agx_lut.ptr;
                unsigned mode = disp, n = g.agx_n;
                float k = rd->exposure_k;
                struct F3 {
                    float x, y, z;
                };
                F3 m0 = {g.agx_m[0], g.agx_m[1], g.agx_m[2]}, m1 = {g.agx_m[3], g.agx_m[4], g.agx_m[5]},
                   m2 = {g.agx_m[6], g.agx_m[7], g.agx_m[8]};
                float lo = g.agx_lo, hi = g.agx_hi;
                void *dargs[] = {&src, &dst, &npx32, &mode, &k, &lut, &n, &m0, &m1, &m2, &lo, &hi};
                launch_kernel(km.display, npx32, dargs);
            }
            CK(cu.cuEventRecord(g.ev[4], st));
            if (disp && out->rgba) {
                CK(cu.cuMemcpyDtoHAsync(out->rgba, g.rgba.ptr, npx * 4, st));
                out->rgba_ok = 1;
            }
            if ((want_dn || want_oidn) && out->denoised) {
                CK(cu.cuMemcpyDtoHAsync(out->denoised, g.out3.ptr, npx * 12, st));
                out->denoised_ok = 1;
            }
            if (rd->want_raw) {
                if (out->color) CK(cu.cuMemcpyDtoHAsync(out->color, g.col3.ptr, npx * 12, st));
                if (out->albedo) CK(cu.cuMemcpyDtoHAsync(out->albedo, g.alb3.ptr, npx * 12, st));
                if (out->normal) CK(cu.cuMemcpyDtoHAsync(out->normal, g.nrm3.ptr, npx * 12, st));
            }
            if (rd->want_depth && out->depth) CK(cu.cuMemcpyDtoHAsync(out->depth, g.depth.ptr, npx * 4, st));
            CK(cu.cuEventRecord(g.ev[5], st));
            CK(cu.cuStreamSynchronize(st));
            out->trace_ms = elapsed(g.ev[0], g.ev[1]);
            out->guide_ms = elapsed(g.ev[2], g.ev[3]);
            out->denoise_ms = (want_dn || want_oidn) ? elapsed(g.ev[3], g.ev[4]) : 0.0;
            out->readback_ms = elapsed(g.ev[4], g.ev[5]);
        } else {
            CK(cu.cuStreamSynchronize(st));
            out->trace_ms = elapsed(g.ev[0], g.ev[1]);
            out->guide_ms = 0.0;
            out->denoise_ms = 0.0;
            out->readback_ms = 0.0;
        }
        out->refit_ms = 0.0;
        if (s->pending_refit_timing) {
            out->refit_ms = elapsed(g.ev[6], g.ev[7]);
            s->pending_refit_timing = false;
        }
    } catch (const Fail &f) {
        set_err(err, errlen, f.msg);
        return 1;
    }
    return 0;
}

}  // extern "C"
