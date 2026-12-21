// Fused validation, vertical flip and conversion from Metal sums to Blender
// passes. No tone mapping, image filtering, or per-pixel sample-count changes.
#include <dispatch/dispatch.h>
#include <simd/simd.h>
#include <stddef.h>
#include <stdint.h>

static int unpack(const simd_float4 *src, size_t w, size_t h, float samples,
                  size_t stride, simd_float4 *combined, simd_float4 *emission,
                  simd_float4 *ao, simd_float4 *env, simd_float4 *mist,
                  simd_float4 *depth, simd_float4 *noisy, simd_float4 *alpha) {
    if (!src || !(combined || emission || ao || env || mist || depth || noisy || alpha)
        || !w || !h || !(samples >= 1) || !__builtin_isfinite(samples)) return -1;
    enum { parts = 8 };
    int state[parts] = {0};
    int *statuses = state;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t i) {
        simd_float4 largest = 0;
        simd_uint4 bad = 0;
        for (size_t y = h * i / parts; y < h * (i + 1) / parts; ++y) {
            size_t out = (h - y - 1) * w;
            const simd_float4 *row = src + stride * y * w;
            for (size_t x = 0; x < w; ++x) {
                simd_float4 a = row[stride*x], b = row[stride*x+1], c = row[stride*x+2];
                // Check all components even when only Combined is used.
                const simd_uint4 exp = 0x7f800000u;
                bad |= (simd_uint4)((((simd_uint4)a & exp) == exp) |
                                   (((simd_uint4)b & exp) == exp) |
                                   (((simd_uint4)c & exp) == exp));
                simd_float4 rgba = a / samples;
                largest = simd_max(largest, rgba);
                if (combined) combined[out+x] = rgba;
                if (stride == 4) {
                    simd_float4 sky = row[4*x+3];
                    bad |= (simd_uint4)(((simd_uint4)sky & exp) == exp);
                    if (env) env[out+x] = simd_make_float4(sky.xyz / samples, 1.f);
                    if (mist) mist[out+x] = simd_make_float4(sky.www / samples, 1.f);
                    if (depth) depth[out+x] = simd_make_float4(b.www, 1.f);
                    b.w = samples;
                }
                if (alpha) alpha[out+x] = simd_make_float4(rgba.www, 1.f);
                if (noisy) noisy[out+x] = rgba;
                if (emission) emission[out+x] = b / samples;
                if (ao) ao[out+x] = c / samples;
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

int nb_unpack_film(const simd_float4 *src, size_t w, size_t h, float samples,
                   simd_float4 *combined, simd_float4 *emission, simd_float4 *ao) {
    return unpack(src,w,h,samples,3,combined,emission,ao,NULL,NULL,NULL,NULL,NULL);
}

int nb_unpack_planes(const simd_float4 *src, size_t w, size_t h, float samples,
                     size_t stride, simd_float4 *combined, simd_float4 *emission,
                     simd_float4 *ao, simd_float4 *env, simd_float4 *mist,
                     simd_float4 *depth, simd_float4 *noisy, simd_float4 *alpha) {
    if (stride != 4 && (stride != 3 || env || mist || depth)) return -1;
    return unpack(src,w,h,samples,stride,combined,emission,ao,env,mist,depth,noisy,alpha);
}
