// Small float3/float4 helpers for the CUDA device code (nb_device.h, nb_pt.cu, nb_wf.cu).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define NB_INLINE __forceinline__ __device__
// Out of line: helpers that are long but run rarely (or once per shading point). Inlined into wf_shade they raised its
// register pressure enough that the compiler stopped overlapping the hit-record loads (2x long-scoreboard stalls,
// glass 140 -> 170 ms at 128 spp on Pro 6000).
#define NB_COLD __noinline__ __device__

#define PI_F 3.14159265358979323846f
#define TAU_F 6.28318530717958647692f
#define INV_PI_F 0.31830988618379067154f
#define NB_INF __int_as_float(0x7f800000)
#define NB_FLT_MAX 3.402823466e38f

NB_INLINE float3 f3(float a) { return make_float3(a, a, a); }
NB_INLINE float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
NB_INLINE float3 f3(const float *p) { return make_float3(p[0], p[1], p[2]); }
NB_INLINE float3 xyz(float4 a) { return make_float3(a.x, a.y, a.z); }
NB_INLINE float4 f4(float3 a, float w) { return make_float4(a.x, a.y, a.z, w); }

NB_INLINE float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
NB_INLINE float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
NB_INLINE float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
NB_INLINE float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
NB_INLINE float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
NB_INLINE float3 operator*(float s, float3 a) { return make_float3(a.x * s, a.y * s, a.z * s); }
NB_INLINE float3 operator/(float3 a, float s) { float r = 1.0f / s; return make_float3(a.x * r, a.y * r, a.z * r); }
NB_INLINE float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
NB_INLINE void operator+=(float3 &a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
NB_INLINE void operator-=(float3 &a, float3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
NB_INLINE void operator*=(float3 &a, float3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
NB_INLINE void operator*=(float3 &a, float s) { a.x *= s; a.y *= s; a.z *= s; }
NB_INLINE float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
NB_INLINE float4 operator*(float4 a, float s) { return make_float4(a.x * s, a.y * s, a.z * s, a.w * s); }
NB_INLINE float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
NB_INLINE void operator+=(float4 &a, float4 b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

NB_INLINE float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
NB_INLINE float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
NB_INLINE float length(float3 a) { return sqrtf(dot(a, a)); }
NB_INLINE float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
NB_INLINE float3 clamp3(float3 x, float a, float b) { return f3(clampf(x.x, a, b), clampf(x.y, a, b), clampf(x.z, a, b)); }
NB_INLINE float3 max3(float3 a, float3 b) { return f3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
NB_INLINE float3 min3(float3 a, float3 b) { return f3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
NB_INLINE float mixf(float a, float b, float t) { return a + (b - a) * t; }
NB_INLINE float3 mix3(float3 a, float3 b, float t) { return a + (b - a) * t; }
NB_INLINE float3 exp3(float3 a) { return f3(expf(a.x), expf(a.y), expf(a.z)); }
NB_INLINE float3 sqrt3(float3 a) { return f3(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z)); }
NB_INLINE float avg3(float3 a) { return (a.x + a.y + a.z) * (1.0f / 3.0f); }
NB_INLINE float maxc(float3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
NB_INLINE bool is_zero(float3 a) { return a.x == 0.0f && a.y == 0.0f && a.z == 0.0f; }
NB_INLINE bool finite3(float3 a) { return isfinite(a.x) && isfinite(a.y) && isfinite(a.z); }
NB_INLINE float3 safe_normalize(float3 a) {
    float l = length(a);
    return l > 1e-20f ? a / l : f3(0.0f, 0.0f, 1.0f);
}
NB_INLINE float pow5(float x) { float x2 = x * x; return x2 * x2 * x; }
NB_INLINE float half_to_float(uint16_t h) { return __half2float(__ushort_as_half(h)); }
NB_INLINE float3 half3_to_float3(const uint16_t *h) {
    return f3(half_to_float(h[0]), half_to_float(h[1]), half_to_float(h[2]));
}
NB_INLINE float lum3(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
