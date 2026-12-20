// OIDN's RT UNet ("fast" quality weights) as hand-written Metal compute kernels. See metal_nn.rs.
//
// Activations: fp16, NHWC, one buffer per tensor with a 1-pixel zero border, so every 3x3 convolution reads
// its zero padding from memory: pixel (x, y) of a W x H level lives at ((y + 1) * (W + 2) + x + 1) * C.
//
// Convolutions are implicit GEMMs on the GPU's matrix units (Metal 4 tensor ops, `mpp::tensor_ops::matmul2d`):
// a threadgroup computes TM output pixels of one row x all COUT channels. In NHWC the three taps kx = 0..2 of a
// kernel row are 3 * CIN contiguous halves, so the A operand of kernel row ky is an overlapping strided view
// (extents 3*CIN x TM, row stride CIN) straight over the activation buffer, and a 3x3 convolution is three
// matmuls with K = 3 * CIN accumulated in registers. No im2col buffer, no threadgroup staging.
//
// * conv:      3x3 conv + bias + ReLU
// * conv_pool: 3x3 conv + bias + ReLU + 2x2 max pool. The four pool phases (even/odd row and column) are four
//              stride-2 GEMMs whose results share a register layout, so the pool is an element-wise max.
// * upconv:    nearest 2x upsample of src0, concat with src1, 3x3 conv + bias + ReLU. For a given output phase
//              (row and column parity) the upsampled 3x3 conv is an exact 2x2 conv on the low-res tensor with
//              summed weights (prepared on the host), so the upsampled tensor is never built and src0 costs
//              4/9 of the MACs.
// * conv_out:  last conv (3 channels, padded to 16) + ReLU + OIDN's output transform (inverse PU, 1/exposure).
// * input / autoexposure: OIDN's input transform (exposure scale, PU transfer function, aux sanitising).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// --- OIDN transfer function (core/color.h), HDR = PU curve normalised to PU(65504) = 1 ---------------
constant float PU_A = 1.41283765e+03f, PU_B = 1.64593172e+00f, PU_C = 4.31384981e-01f, PU_D = -2.94139609e-03f;
constant float PU_E = 1.92653254e-01f, PU_F = 6.26026094e-03f, PU_G = 9.98620152e-01f;
constant float PU_Y0 = 1.57945760e-06f, PU_Y1 = 3.22087631e-02f, PU_X0 = 2.23151711e-03f, PU_X1 = 3.70974749e-01f;

static float pu_forward(float y) {
  if (y <= PU_Y0) return PU_A * y;
  if (y <= PU_Y1) return PU_B * precise::pow(y, PU_C) + PU_D;
  return PU_E * precise::log(y + PU_F) + PU_G;
}
static float pu_inverse(float x) {
  if (x <= PU_X0) return x / PU_A;
  if (x <= PU_X1) return precise::pow((x - PU_D) / PU_B, 1.0f / PU_C);
  return precise::exp((x - PU_G) / PU_E) - PU_F;
}
static float sanitize(float v, float lo, float hi) { return isnan(v) ? 0.0f : clamp(v, lo, hi); }

struct InParams {
  int w, h;          // image size
  int nw, nh;        // network size (multiple of 16)
  int stride;        // floats per source pixel (3 or 4)
  float inv;         // multiplier applied to the sources (1 / spp for raw accumulation buffers, else 1)
  float norm_scale;  // 1 / PU(65504)
  float rcp_norm;    // PU(65504)
};

static float3 load3(device const float* p, int i, int stride, float inv) {
  device const float* q = p + i * stride;
  return float3(q[0] * inv, q[1] * inv, q[2] * inv);
}

// --- autoexposure (devices/gpu/gpu_autoexposure.h; bins of <= 16x16 pixels) --------------------------
kernel void ae_bins(device const float* color [[buffer(0)]], device float* bins [[buffer(1)]], constant InParams& p [[buffer(2)]],
                    device const float* albedo [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]], uint2 ng [[threadgroups_per_grid]], uint2 l [[thread_position_in_threadgroup]],
                    uint li [[thread_index_in_threadgroup]]) {
  threadgroup float sums[256];
  const int h0 = int(g.y) * p.h / int(ng.y), h1 = int(g.y + 1) * p.h / int(ng.y);
  const int w0 = int(g.x) * p.w / int(ng.x), w1 = int(g.x + 1) * p.w / int(ng.x);
  const int y = h0 + int(l.y), x = w0 + int(l.x);
  float L = 0.0f;
  if (y < h1 && x < w1) {
    const int idx = y * p.w + x;
    const float inv = (p.inv > 0.0f) ? p.inv : (1.0f / max(albedo[idx * p.stride + 3], 1.0f));
    float3 c = load3(color, idx, p.stride, inv);
    c = float3(sanitize(c.x, 0.0f, FLT_MAX), sanitize(c.y, 0.0f, FLT_MAX), sanitize(c.z, 0.0f, FLT_MAX));
    L = 0.212671f * c.x + 0.715160f * c.y + 0.072169f * c.z;
  }
  sums[li] = L;
  for (uint s = 128; s > 0; s >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < s) sums[li] += sums[li + s];
  }
  if (li == 0) bins[g.y * ng.x + g.x] = sums[0] / float((h1 - h0) * (w1 - w0));
}

kernel void ae_reduce(device const float* bins [[buffer(0)]], device float* scale [[buffer(1)]], constant int& n [[buffer(2)]],
                      uint li [[thread_index_in_threadgroup]]) {
  threadgroup float sums[1024];
  threadgroup int counts[1024];
  float s = 0.0f;
  int c = 0;
  for (int i = int(li); i < n; i += 1024) {
    const float L = bins[i];
    if (L > 1e-8f) { s += precise::log2(L); c++; }
  }
  sums[li] = s;
  counts[li] = c;
  for (uint k = 512; k > 0; k >>= 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < k) { sums[li] += sums[li + k]; counts[li] += counts[li + k]; }
  }
  if (li == 0) scale[0] = counts[0] > 0 ? 0.18f / precise::exp2(sums[0] / float(counts[0])) : 1.0f;
}

// --- input transform: 9 channels (color PU, albedo, normal) padded to 16 -----------------------------
kernel void input_process(device const float* color [[buffer(0)]], device const float* albedo [[buffer(1)]], device const float* normal [[buffer(2)]],
                          device const float* scale [[buffer(3)]], device half* dst [[buffer(4)]], constant InParams& p [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int x = int(gid.x), y = int(gid.y);
  if (x >= p.nw || y >= p.nh) return;
  float v[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  if (x < p.w && y < p.h) {
    const int i = y * p.w + x;
    const float s = scale[0];
    const float inv = (p.inv > 0.0f) ? p.inv : (1.0f / max(albedo[i * p.stride + 3], 1.0f));
    const float3 c = load3(color, i, p.stride, inv) * s;
    const float3 a = load3(albedo, i, p.stride, inv);
    const float3 n = load3(normal, i, p.stride, inv);
    for (int k = 0; k < 3; k++) {
      v[k] = pu_forward(sanitize(c[k], 0.0f, FLT_MAX)) * p.norm_scale;
      v[3 + k] = sanitize(a[k], 0.0f, 1.0f);
      v[6 + k] = sanitize(n[k], -1.0f, 1.0f) * 0.5f + 0.5f;
    }
  }
  device half4* o = (device half4*)(dst + ((y + 1) * (p.nw + 2) + x + 1) * 16);
  o[0] = half4(v[0], v[1], v[2], v[3]);
  o[1] = half4(v[4], v[5], v[6], v[7]);
  o[2] = half4(v[8], 0, 0, 0);
  o[3] = half4(0);
}

// --- convolutions -------------------------------------------------------------------------------------
struct ConvParams {
  int w, h;      // output level size
  int img_w, img_h;  // conv_out: image size (output is cropped to it)
};

// A operand: K x M view (K contiguous halves per row, rows `stride` halves apart; rows may overlap).
template <int K, int M>
static tensor<device half, extents<int32_t, K, M>, tensor_inline> aview(device half* p, int stride) {
  return tensor<device half, extents<int32_t, K, M>, tensor_inline>(p, extents<int32_t, K, M>(), array<int32_t, 2>{1, stride});
}
// B operand: K x N weights, N contiguous.
template <int K, int N>
static tensor<device half, extents<int32_t, N, K>, tensor_inline> bview(device half* p) {
  return tensor<device half, extents<int32_t, N, K>, tensor_inline>(p, extents<int32_t, N, K>());
}

template <int TM, int N, int K, int NSG>
using Mm = matmul2d<matmul2d_descriptor(TM, N, K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<NSG>>;

#define ACC_ZERO(acc) _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

// Weights: [ky][kx][CIN][COUT] (K x N per kernel row ky = 3*CIN x COUT).
template <int CIN, int COUT, int TM, int NSG>
static void conv_impl(device half* src, device half* wts, device const float* bias, device half* dst, constant ConvParams& p, uint2 tg) {
  const int W = p.w, Wp = W + 2;
  const int y = int(tg.y), x0 = int(tg.x) * TM;
  Mm<TM, COUT, 3 * CIN, NSG> op;
  auto a0 = aview<3 * CIN, TM>(src, CIN);
  auto b0 = bview<3 * CIN, COUT>(wts);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  ACC_ZERO(acc)
  for (int ky = 0; ky < 3; ky++) {
    auto a = aview<3 * CIN, TM>(src + ((y + ky) * Wp + x0) * CIN, CIN);
    auto b = bview<3 * CIN, COUT>(wts + ky * 3 * CIN * COUT);
    op.run(a, b, acc);
  }
  device half* out = dst + ((y + 1) * Wp + 1) * COUT;
  _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto idx = acc.get_multidimensional_index(i);
      const int c = idx[0], px = x0 + idx[1];
      if (px < W) out[px * COUT + c] = half(max(acc[i] + bias[c], 0.0f));
    }
  }
}

// Output level is (p.w, p.h) = half the source level.
template <int CIN, int COUT, int TM, int NSG>
static void conv_pool_impl(device half* src, device half* wts, device const float* bias, device half* dst, constant ConvParams& p, uint2 tg) {
  const int Wo = p.w, Wop = Wo + 2, Wp = 2 * Wo + 2;
  const int py = int(tg.y), x0 = int(tg.x) * TM;
  Mm<TM, COUT, 3 * CIN, NSG> op;
  auto a0 = aview<3 * CIN, TM>(src, 2 * CIN);
  auto b0 = bview<3 * CIN, COUT>(wts);
  auto best = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  for (int ph = 0; ph < 4; ph++) {
    const int t = ph >> 1, s = ph & 1;
    ACC_ZERO(acc)
    for (int ky = 0; ky < 3; ky++) {
      auto a = aview<3 * CIN, TM>(src + ((2 * py + t + ky) * Wp + 2 * x0 + s) * CIN, 2 * CIN);
      auto b = bview<3 * CIN, COUT>(wts + ky * 3 * CIN * COUT);
      op.run(a, b, acc);
    }
    if (ph == 0) {
      _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) best[i] = acc[i];
    } else {
      _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) best[i] = max(best[i], acc[i]);
    }
  }
  device half* out = dst + ((py + 1) * Wop + 1) * COUT;
  _Pragma("unroll") for (uint16_t i = 0; i < best.get_capacity(); ++i) {
    if (best.is_valid_element(i)) {
      auto idx = best.get_multidimensional_index(i);
      const int c = idx[0], px = x0 + idx[1];
      if (px < Wo) out[px * COUT + c] = half(max(best[i] + bias[c], 0.0f));
    }
  }
}

// src0: low-res (p.w/2 x p.h/2, C0 channels), src1: full-res skip (p.w x p.h, C1 channels).
// w0: [t][s][r][c][C0][COUT] summed 2x2 weights per output phase; w1: [ky][kx][C1][COUT].
// Grid: x = tiles of TM low-res columns, y = output row, z = output column parity s.
template <int C0, int C1, int COUT, int TM, int NSG>
static void upconv_impl(device half* src0, device half* src1, device half* w0, device half* w1, device const float* bias, device half* dst,
                        constant ConvParams& p, uint3 tg) {
  const int W = p.w, Wp = W + 2, W0p = W / 2 + 2;
  const int y = int(tg.y), t = y & 1, j = y >> 1, s = int(tg.z), i0 = int(tg.x) * TM;
  Mm<TM, COUT, 2 * C0, NSG> op0;
  Mm<TM, COUT, 3 * C1, NSG> op1;
  auto a0 = aview<2 * C0, TM>(src0, C0);
  auto b0 = bview<2 * C0, COUT>(w0);
  auto acc = op0.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  ACC_ZERO(acc)
  for (int r = 0; r < 2; r++) {
    auto a = aview<2 * C0, TM>(src0 + ((j + t + r) * W0p + i0 + s) * C0, C0);
    auto b = bview<2 * C0, COUT>(w0 + (((t * 2 + s) * 2 + r) * 2 * C0) * COUT);
    op0.run(a, b, acc);
  }
  for (int ky = 0; ky < 3; ky++) {
    auto a = aview<3 * C1, TM>(src1 + ((y + ky) * Wp + 2 * i0 + s) * C1, 2 * C1);
    auto b = bview<3 * C1, COUT>(w1 + ky * 3 * C1 * COUT);
    op1.run(a, b, acc);
  }
  device half* out = dst + ((y + 1) * Wp + 1 + s) * COUT;
  _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto idx = acc.get_multidimensional_index(i);
      const int c = idx[0], px = i0 + idx[1];
      if (px < W / 2) out[px * 2 * COUT + c] = half(max(acc[i] + bias[c], 0.0f));
    }
  }
}

// Last layer: CIN -> 3 channels (weights padded to 16) + ReLU + output transform, cropped to the image.
template <int CIN, int TM, int NSG>
static void conv_out_impl(device half* src, device half* wts, device const float* bias, device float* out, device const float* scale,
                          constant ConvParams& p, constant InParams& ip, uint2 tg) {
  constexpr int COUT = 16;
  const int W = p.w, Wp = W + 2;
  const int y = int(tg.y), x0 = int(tg.x) * TM;
  if (y >= p.img_h) return;
  Mm<TM, COUT, 3 * CIN, NSG> op;
  auto a0 = aview<3 * CIN, TM>(src, CIN);
  auto b0 = bview<3 * CIN, COUT>(wts);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  ACC_ZERO(acc)
  for (int ky = 0; ky < 3; ky++) {
    auto a = aview<3 * CIN, TM>(src + ((y + ky) * Wp + x0) * CIN, CIN);
    auto b = bview<3 * CIN, COUT>(wts + ky * 3 * CIN * COUT);
    op.run(a, b, acc);
  }
  const float s = scale[0];
  const float out_scale = s != 0.0f ? 1.0f / s : 0.0f;
  _Pragma("unroll") for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto idx = acc.get_multidimensional_index(i);
      const int c = idx[0], px = x0 + idx[1];
      if (c < 3 && px < p.img_w) {
        const float v = sanitize(max(acc[i] + bias[c], 0.0f), 0.0f, FLT_MAX);
        out[(y * p.img_w + px) * 3 + c] = pu_inverse(v * ip.rcp_norm) * out_scale;
      }
    }
  }
}

#define CONV(CIN, COUT, TM, NSG) \
  kernel void conv_##CIN##_##COUT(device half* src [[buffer(0)]], device half* wts [[buffer(1)]], device const float* bias [[buffer(2)]], \
                                  device half* dst [[buffer(3)]], constant ConvParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    conv_impl<CIN, COUT, TM, NSG>(src, wts, bias, dst, p, tg); }
#define CONV_POOL(CIN, COUT, TM, NSG) \
  kernel void conv_pool_##CIN##_##COUT(device half* src [[buffer(0)]], device half* wts [[buffer(1)]], device const float* bias [[buffer(2)]], \
                                       device half* dst [[buffer(3)]], constant ConvParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]]) { \
    conv_pool_impl<CIN, COUT, TM, NSG>(src, wts, bias, dst, p, tg); }
#define UPCONV(C0, C1, COUT, TM, NSG) \
  kernel void upconv_##C0##_##C1##_##COUT(device half* src0 [[buffer(0)]], device half* src1 [[buffer(1)]], device half* w0 [[buffer(2)]], \
                                          device half* w1 [[buffer(3)]], device const float* bias [[buffer(4)]], device half* dst [[buffer(5)]], \
                                          constant ConvParams& p [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    upconv_impl<C0, C1, COUT, TM, NSG>(src0, src1, w0, w1, bias, dst, p, tg); }

// Instantiations for rt_*_small (all encoder levels 32 channels; decoder 64/64/64->32/32/32).
CONV(16, 32, NN_TM, NN_NSG)
CONV(32, 32, NN_TM, NN_NSG)
CONV(64, 64, NN_TM, NN_NSG)
CONV(64, 32, NN_TM, NN_NSG)
CONV_POOL(32, 32, NN_TM, NN_NSG)
UPCONV(32, 32, 64, NN_TM, NN_NSG)
UPCONV(64, 32, 64, NN_TM, NN_NSG)
UPCONV(32, 16, 32, NN_TM, NN_NSG)

kernel void conv_out_32(device half* src [[buffer(0)]], device half* wts [[buffer(1)]], device const float* bias [[buffer(2)]],
                        device float* out [[buffer(3)]], constant ConvParams& p [[buffer(4)]], device const float* scale [[buffer(5)]],
                        constant InParams& ip [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]]) {
  conv_out_impl<32, NN_TM, NN_NSG>(src, wts, bias, out, scale, p, ip, tg);
}

// Sparse, bright paths can survive the UNet as separated white specks on
// a thin reflection. Use only the current trace. The standard error gives
// us a set of unreliable observations, independent of the predicted edges.
static float glint_luma(float3 c) {
  return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}
static float glint_support(float4 sums, float inv, float center) {
  float y = glint_luma(sums.xyz) * inv;
  float err = sqrt(max(0.f, (sums.w * inv - y * y) * inv / (1.f - inv)));
  return smoothstep(0.48f, 0.70f, err / max(y, 1e-7f))
       * smoothstep(0.50f, 1.15f, err / center);
}

static float glint_match(float3 c, float3 chroma, float z, float z0) {
  float dz = abs(z - z0) / max(z0, 1e-6f);
  float dc = distance(c / max(glint_luma(c), 1e-7f), chroma);
  return (1.f - smoothstep(0.002f, 0.008f, dz)) * (1.f - smoothstep(0.16f, 0.38f, dc));
}

kernel void smooth_glints(device const packed_float3* prediction [[buffer(0)]],
                          device const float4* sums [[buffer(1)]],
                          device const float4* normals [[buffer(2)]],
                          device packed_float3* result [[buffer(3)]],
                          constant InParams& p [[buffer(4)]],
                          uint2 tid [[thread_position_in_grid]]) {
  int2 xy = int2(tid);
  if (xy.x >= p.w || xy.y >= p.h) return;
  int i = xy.y * p.w + xy.x;
  float3 c = prediction[i];
  result[i] = packed_float3(c);
  float y = glint_luma(c);
  float z = normals[i].w;
  // Preserve colored details, sky and pixels with insufficient signal.
  if (y <= 1e-7f || z <= 0.f || max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b)) >= 0.4f * y) return;
  float3 chroma = c / y;
  int2 lo = max(-xy, int2(-13));
  int2 hi = min(int2(p.w - 1, p.h - 1) - xy, int2(13));
  float support = 0.f;
  for (int dy = max(-3, lo.y); dy <= min(3, hi.y); ++dy)
    for (int dx = max(-3, lo.x); dx <= min(3, hi.x); ++dx)
      support = max(support, glint_support(sums[i + dy * p.w + dx], p.inv, y));
  if (support < 0.05f) return;

  // Ordinary dark ridges can have high relative error, too. Demand a
  // rare contribution comparable to the brightest nearby prediction.
  // Use local contrast so the test is independent of scene exposure.
  float peak = y, spike = 0.f;
  for (int dy = max(-5, lo.y); dy <= min(5, hi.y); ++dy) {
    for (int dx = max(-5, lo.x); dx <= min(5, hi.x); ++dx) {
      int j = i + dy * p.w + dx;
      float3 v = prediction[j];
      peak = max(peak, glint_luma(v));
      float err = sqrt(max(0.f, sums[j].w)) * p.inv;
      spike = max(spike, err * glint_support(sums[j], p.inv, y));
    }
  }
  float contrast = smoothstep(0.62f, 1.12f, spike / peak);
  if (contrast <= 0.f) return;

  // Weighted covariance of noisy observations. Require spatial extent
  // and a dominant direction, so an isolated point or ordinary noise
  // cannot seed a line. Do not interpolate across depth or chroma breaks.
  float n = 0.f;
  float2 m = 0.f;
  float3 q = 0.f;
  for (int dy = lo.y; dy <= hi.y; ++dy) {
    for (int dx = lo.x; dx <= hi.x; ++dx) {
      int j = i + dy * p.w + dx;
      float w = glint_support(sums[j], p.inv, y);
      if (w <= 0.f) continue;
      float3 v = prediction[j];
      float err = sqrt(max(0.f, sums[j].w)) * p.inv;
      w *= smoothstep(0.34f, 0.73f, err / peak);
      w *= smoothstep(0.48f, 1.1f, err / max(glint_luma(v), 1e-7f));
      w *= glint_match(v, chroma, normals[j].w, z);
      float2 d = float2(dx, dy);
      n += w;
      m += w * d;
      q += w * d.xxy * d.xyy;
    }
  }
  if (n <= 1.75f) return;
  m /= n;
  q = q / n - m.xxy * m.xyy;
  float2 axis = float2(q.x - q.z, 2.f * q.y);
  float gap = length(axis);
  float major = 0.5f * (q.x + q.z + gap);
  if (major <= 4.f || gap <= 0.50f * major) return;
  float angle = 0.5f * atan2(axis.y, axis.x);
  float2 across = float2(-sin(angle), cos(angle));
  float confidence = contrast * smoothstep(1.75f, 3.4f, n) * smoothstep(4.f, 13.f, major)
                   * smoothstep(0.50f, 0.82f, gap / major)
                   * (1.f - smoothstep(1.8f, 3.25f, abs(dot(m, across))));
  if (confidence <= 0.f) return;

  // Longitudinal average with a subpixel transverse width. The input
  // and output are distinct linear HDR buffers, before any post history.
  float3 total = 0.f;
  float weight = 0.f;
  for (int dy = lo.y; dy <= hi.y; ++dy) {
    for (int dx = lo.x; dx <= hi.x; ++dx) {
      float2 d = float2(dx, dy);
      float cross = dot(across, d);
      if (abs(cross) > 2.5f) continue;
      int j = i + dy * p.w + dx;
      float3 v = prediction[j];
      float w = glint_match(v, chroma, normals[j].w, z);
      w *= exp(-0.5f * (cross * cross / (0.67f * 0.67f) + dot(d, d) / (7.28f * 7.28f)));
      total += w * v;
      weight += w;
    }
  }
  if (weight > 4.f) result[i] = packed_float3(mix(c, total / weight, confidence * smoothstep(4.f, 12.f, weight)));
}
