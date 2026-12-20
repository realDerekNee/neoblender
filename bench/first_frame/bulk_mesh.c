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

// Stream small, immutable batches without a Python callback per worker.
// The owner retains all input arrays and both file descriptors until join.
// A serial queue per lane bounds allocation and compute to four workers.
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    dispatch_queue_t lanes[4];
    dispatch_group_t stages[2];
    unsigned next;
    // Each serial lane advances only after both files have been written.
    _Atomic unsigned completed[4];
    _Atomic int error;
    // Pack and write nanoseconds, followed by work item count.
    _Atomic uint64_t times[2][3];
} StreamQueue;

StreamQueue *nb_stream_create(void) {
    StreamQueue *q=calloc(1,sizeof(*q));
    if (!q) return NULL;
    for (int i=0;i<4;i++) {
        q->lanes[i]=dispatch_queue_create("nb.mesh", DISPATCH_QUEUE_SERIAL);
        dispatch_set_target_queue(q->lanes[i],dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0));
    }
    for (int s=0;s<2;s++) q->stages[s]=dispatch_group_create();
    return q;
}

static int write_batch(StreamQueue *q, int stage, int fd, const Mesh *meshes, size_t n,
                       size_t first, size_t count) {
    const size_t stride=stage ? 96 : 36;
    size_t bytes=count*stride;
    off_t at=(off_t)(first*stride);
    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    float *out=malloc(bytes);
    if (!out) return -5;
    int rc=nb_mesh_stream(meshes,n,out,count,!stage);
    uint64_t packed=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (size_t done=0; !rc && done<bytes;) {
        ssize_t len=pwrite(fd,(char *)out+done,bytes-done,at+done);
        if (len<0 && errno==EINTR) continue;
        if (len<=0) { rc=-6; break; }
        done+=(size_t)len;
    }
    free(out);
    atomic_fetch_add(&q->times[stage][0],packed-start);
    atomic_fetch_add(&q->times[stage][1],clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-packed);
    atomic_fetch_add(&q->times[stage][2],1);
    return rc;
}

int nb_stream_submit(StreamQueue *q, const Mesh *span, size_t n, int xyz, int attr) {
    if (!q || n<1 || n>64 || !span || xyz<0 || attr<0 || xyz==attr) return -1;
    size_t first=span[0].first, end=first;
    for (size_t i=0;i<n;i++) {
        if (span[i].first!=end || !span[i].triangles) return -1;
        end+=span[i].triangles;
        if (end>6000000 || end-first>131072) return -1;
    }
    Mesh *items=malloc(n*sizeof(Mesh));
    if (!items) return -5;
    memcpy(items,span,n*sizeof(Mesh));
    for (size_t i=0;i<n;i++) items[i].first-=(uint32_t)first;
    unsigned ticket = ++q->next, slot = (ticket - 1) % 4;
    dispatch_queue_t lane=q->lanes[slot];
    // Serial ordering on the same lane keeps items live through both jobs.
    dispatch_group_async(q->stages[0],lane,^{
        int rc=write_batch(q,0,xyz,items,n,first,end-first);
        if (rc) atomic_store(&q->error,rc);
    });
    dispatch_group_async(q->stages[1],lane,^{
        int rc=write_batch(q,1,attr,items,n,first,end-first);
        if (rc) atomic_store(&q->error,rc);
        free(items);
        atomic_store(&q->completed[slot],ticket);
    });
    return 0;
}

// The smallest completed ticket across round-robin lanes is a conservative
// watermark. The caller must never infer a completed prefix from file length.
int nb_stream_ready(StreamQueue *q) {
    if (!q) return -1;
    unsigned ready=q->next;
    for (int i=0;i<4;i++) {
        unsigned ticket=atomic_load(&q->completed[i]);
        if (ticket<ready) ready=ticket;
    }
    int rc=atomic_load(&q->error);
    return rc ? rc : (int)ready;
}

int nb_stream_join(StreamQueue *q, int stage, uint64_t *times) {
    if (!q || stage<0 || stage>1 || !times) return -1;
    dispatch_group_wait(q->stages[stage],DISPATCH_TIME_FOREVER);
    for (int i=0;i<3;i++) times[i]=atomic_load(&q->times[stage][i]);
    return atomic_load(&q->error);
}

void nb_stream_destroy(StreamQueue *q) {
    if (!q) return;
    for (int i=0;i<2;i++) {
        dispatch_group_wait(q->stages[i],DISPATCH_TIME_FOREVER);
        dispatch_release(q->stages[i]);
    }
    for (int i=0;i<4;i++) dispatch_release(q->lanes[i]);
    free(q);
}
