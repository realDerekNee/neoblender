// Fused validation, vertical flip and conversion from Metal sums to Blender
// passes. No tone mapping, image filtering, or per-pixel sample-count changes.
#include <dispatch/dispatch.h>
#include <simd/simd.h>
#include <stddef.h>
#include <stdint.h>

int nb_unpack_film(const simd_float4 *src, size_t w, size_t h, float samples,
                   simd_float4 *combined, simd_float4 *emission, simd_float4 *ao) {
    if (!src || !combined || !w || !h || samples < 1 || (!!ao != !!emission)) return -1;
    enum { parts = 8 };
    int state[parts] = {0};
    int *statuses = state;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t i) {
        simd_float4 largest = 0;
        simd_uint4 bad = 0;
        for (size_t y = h * i / parts; y < h * (i + 1) / parts; ++y) {
            size_t out = (h - y - 1) * w;
            const simd_float4 *row = src + 3 * y * w;
            for (size_t x = 0; x < w; ++x) {
                simd_float4 a = row[3*x], b = row[3*x+1], c = row[3*x+2];
                // Check all twelve components even when only Combined is used.
                const simd_uint4 exp = 0x7f800000u;
                bad |= (simd_uint4)((((simd_uint4)a & exp) == exp) |
                                   (((simd_uint4)b & exp) == exp) |
                                   (((simd_uint4)c & exp) == exp));
                simd_float4 rgba = a / samples;
                largest = simd_max(largest, rgba);
                combined[out+x] = rgba;
                if (emission) {
                    emission[out+x] = b / samples;
                    ao[out+x] = c / samples;
                }
            }
        }
        statuses[i] = simd_reduce_max(bad) ? -1 : (simd_reduce_max(largest.xyz) > 0.f);
    });
    int valid = 0;
    for (size_t i = 0; i < parts; ++i) {
        if (state[i] < 0) return -1;
        valid |= state[i];
    }
    return valid;
}
