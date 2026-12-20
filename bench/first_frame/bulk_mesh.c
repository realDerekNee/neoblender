// Read-only indexed mesh spans -> ordered Blender corner stream.
// No Blender API calls on worker threads. All workers finish before returning.
// Build with clang -O3 -ffp-contract=off -fblocks -dynamiclib on Apple Silicon.
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <simd/simd.h>

typedef struct {
    const float *point;
    const int32_t *corner;
    const float *normal;
    const float *uv;
    const int32_t *tri;
    uint32_t points, corners, triangles, first, reverse;
    float world[12], inverse[9], point_tail[9], normal_tail[9];
} Mesh;

size_t nb_mesh_size(void) { return sizeof(Mesh); }

// Accumulate in the same inner dimension order as NumPy's float32 matmul.
static inline simd_float3 transform(simd_float3 x, simd_float3 y, simd_float3 z, const float *v) {
    // NumPy accumulates from positive zero, including axis-aligned normals.
    simd_float3 p = __builtin_elementwise_fma(x, (simd_float3)v[0], (simd_float3)0.f);
    p = __builtin_elementwise_fma(y, (simd_float3)v[1], p);
    return __builtin_elementwise_fma(z, (simd_float3)v[2], p);
}

static inline simd_float3 tail(const float *p, size_t i) {
    p += (i%4)*3;
    return (simd_float3){p[0],p[1],p[2]};
}

static int expand(const Mesh *m, uint32_t base, uint32_t count, float *out, int positions) {
    const float *a = m->world, *b = m->inverse;
    const simd_float3 x = {a[0],a[4],a[8]}, y = {a[1],a[5],a[9]}, z = {a[2],a[6],a[10]};
    const simd_float3 w = {a[3],a[7],a[11]};
    const simd_float3 r = {b[0],b[1],b[2]}, s = {b[3],b[4],b[5]}, t = {b[6],b[7],b[8]};
    for (uint32_t i = base; i < base+count; ++i) {
        float *p = out + ((size_t)m->first+i)*(positions ? 9 : 24);
        for (int j = 0; j < 3; ++j, p+=(positions ? 3 : 8)) {
            uint32_t k = (uint32_t)m->tri[i*3+(m->reverse ? 2-j:j)];
            if (k >= m->corners) return -2;
            uint32_t v = (uint32_t)m->corner[k];
            if (v >= m->points) return -3;
            simd_float3 pos = v >= (m->points & ~3u) ? tail(m->point_tail,v)
                                                    : transform(x,y,z,m->point+(size_t)v*3)+w;
            p[0]=pos.x; p[1]=pos.y; p[2]=pos.z;
            if (positions) {
                if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2])) return -4;
                continue;
            }
            simd_float3 n = transform(r,s,t,m->normal+(size_t)k*3);
            n /= fmaxf(sqrtf(n.x*n.x + n.y*n.y + n.z*n.z), 1.e-20f);
            if (k >= (m->corners & ~3u)) n=tail(m->normal_tail,k);
            p[3]=n.x; p[4]=n.y; p[5]=n.z;
            p[6]=m->uv ? m->uv[2*(size_t)k] : 0.f;
            p[7]=m->uv ? m->uv[2*(size_t)k+1] : 0.f;
            for (int c=0; c<8; c++) if (!isfinite(p[c])) return -4;
        }
    }
    return 0;
}

int nb_mesh_batch(const Mesh *meshes, size_t n, float *out, size_t capacity) {
    if (!out || !meshes || !n || capacity>6000000) return -1;
    size_t end=0, jobs=0;
    const size_t step=4096;
    for (size_t i=0; i<n; i++) {
        const Mesh *m=&meshes[i];
        if (!m->point || !m->normal || !m->corner || !m->tri || !m->triangles ||
            m->first<end || (size_t)m->first+m->triangles>capacity) return -1;
        end=(size_t)m->first+m->triangles;
        jobs += (m->triangles+step-1)/step;
    }
    // A bounded number of simultaneous lanes, even for thousands of instances.
    const size_t lanes=jobs<4 ? jobs : 4;
    __block _Atomic int error=0;
    dispatch_apply(lanes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t lane) {
        size_t next=lane;
        for (size_t i=0; i<n; i++) {
            const Mesh *m=&meshes[i];
            size_t chunks=(m->triangles+step-1)/step;
            while (next<chunks) {
                uint32_t base=(uint32_t)(next*step), left=m->triangles-base;
                int rc=expand(m,base,left<step ? left : (uint32_t)step,out,0);
                if (rc) { atomic_store(&error,rc); return; }
                next+=lanes;
            }
            next-=chunks;
        }
    });
    return atomic_load(&error);
}

// Called from a bounded worker pool. Require dense, disjoint output spans;
// each worker has its own array and no access to Blender or file cursors.
int nb_mesh_stream(const Mesh *meshes, size_t n, float *out, size_t count, int positions) {
    if (!out || !meshes || !n || count>6000000) return -1;
    size_t end=0;
    for (size_t i=0; i<n; i++) {
        const Mesh *m=&meshes[i];
        if (!m->point || !m->corner || !m->tri || !m->triangles || (!positions && !m->normal)
            || m->first!=end || end+m->triangles>count) return -1;
        end+=m->triangles;
    }
    if (end!=count) return -1;
    for (size_t i=0; i<n; i++) {
        int rc=expand(meshes+i,0,meshes[i].triangles,out,positions);
        if (rc) return rc;
    }
    return 0;
}

// Inflate exactly one gzip member, including trailer CRC and size checks.
// The mapped source is read-only. No temporary copy of the entire file.
#include <limits.h>
#include <zlib.h>

int nb_scene_inflate(const void *input, size_t bytes, void *output, size_t size) {
    if (!input || !output || !bytes || bytes>UINT_MAX || !size || size>(512u<<20)) return -1;
    z_stream z = {0};
    z.next_in = (Bytef *)input;
    z.avail_in = (uInt)bytes;
    z.next_out = output;
    z.avail_out = (uInt)size;
    if (inflateInit2(&z, 15+16) != Z_OK) return -2;
    int status = inflate(&z, Z_FINISH);
    int valid = status==Z_STREAM_END && z.total_in==bytes && z.total_out==size;
    return inflateEnd(&z)==Z_OK && valid ? 0 : -3;
}
