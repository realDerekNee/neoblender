// Shared by native wavefront and instanced cameras. At 16-sample
// boundaries both classes have equal size (Cycles kernel/sample/pattern.h).
inline bool camera_class_a(uint sample) {
    return (popcount(sample & 0xaaaaaaaau) & 1u) != 0;
}

// kernel/film/adaptive_sampling.h compares the full sum with twice the
// class A sum. Neither the view transform nor a luminance dot product
// belongs in the linear RGB error metric.
inline bool camera_unconverged(float3 sum, float3 classA, float n, float2 config) {
    float scale = config.y / n;
    float3 error = abs(sum - 2.f * classA);
    float diff = (error.x + error.y + error.z) * scale;
    float intensity = (sum.x + sum.y + sum.z) * scale;
    float norm = intensity < 1.f ? sqrt(intensity) : intensity;
    return !(diff / (0.0001f + norm) < config.x);
}

#if !NB_NATIVE_CAMERA
constant uint cameraPaused = 0x80000000u;
inline bool needs_camera(uint2 xy, constant Batch &b, device const uint *counts) {
    return b.sample == 0u || !(counts[xy.y*b.w + xy.x] & cameraPaused);
}
#endif

// A 3x3 Boolean OR is the separable x/y box dilation. Use an immutable
// decision plane so the filter cannot cascade along rows or across groups.
// Inactive neighbours can re-enter without losing their sample prefixes.
kernel void filter_camera(constant Batch &b [[buffer(1)]],
                          device const float4 *decisions [[buffer(14)]],
                          device uint *active [[buffer(25)]],
                          uint2 xy [[thread_position_in_grid]]) {
    uint i = xy.y*b.w + xy.x;
    bool needed = false;
    for (uint y=max(xy.y,1u)-1u; y<=min(xy.y+1u,b.h-1u); ++y)
        for (uint x=max(xy.x,1u)-1u; x<=min(xy.x+1u,b.w-1u); ++x)
            needed |= decisions[y*b.w+x].w != 0.f;
#if NB_NATIVE_CAMERA
    active[i] = uint(needed);
#else
    active[i] = (active[i] & ~cameraPaused) | (needed ? 0u : cameraPaused);
#endif
}
