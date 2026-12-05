#include "kernels.h"

#include <arm_neon.h>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>

namespace fq {

// ---------------------------------------------------------------------------------------------------------------
// FP8 E4M3 -> f16 in 4 NEON ops per 8 values:  t = b << 7 (widen);  f16 = (t & 0x3F80) | ((t << 1) & 0x8000)
// The resulting half equals value * 2^-8 exactly (subnormals included), so callers multiply the block scale by 256.
// ---------------------------------------------------------------------------------------------------------------
static inline void fp8x16_to_f32x16(uint8x16_t b, float32x4_t out[4]) {
  const uint16x8_t mag = vdupq_n_u16(0x3F80), sgn = vdupq_n_u16(0x8000);
  uint16x8_t t0 = vshll_n_u8(vget_low_u8(b), 7);
  uint16x8_t t1 = vshll_high_n_u8(b, 7);
  uint16x8_t h0 = vbslq_u16(sgn, vshlq_n_u16(t0, 1), vandq_u16(t0, mag));
  uint16x8_t h1 = vbslq_u16(sgn, vshlq_n_u16(t1, 1), vandq_u16(t1, mag));
  float16x8_t f0 = vreinterpretq_f16_u16(h0), f1 = vreinterpretq_f16_u16(h1);
  out[0] = vcvt_f32_f16(vget_low_f16(f0));
  out[1] = vcvt_high_f32_f16(f0);
  out[2] = vcvt_f32_f16(vget_low_f16(f1));
  out[3] = vcvt_high_f32_f16(f1);
}

static inline void bf16x8_to_f32x8(uint16x8_t w, float32x4_t& lo, float32x4_t& hi) {
  lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w), 16));
  hi = vreinterpretq_f32_u32(vshll_high_n_u16(w, 16));
}

// ---- multi-token row dot products: weight row decoded once, used for NT tokens ----
template <int NT>
static inline void bf16_row_dot(const uint16_t* w, const float* x, int xstride, int cols, float* out) {
  float32x4_t acc[NT][2];
  for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = vdupq_n_f32(0);
  int c = 0;
  for (; c + 8 <= cols; c += 8) {
    float32x4_t lo, hi;
    bf16x8_to_f32x8(vld1q_u16(w + c), lo, hi);
    for (int t = 0; t < NT; t++) {
      const float* xt = x + (size_t)t * xstride + c;
      acc[t][0] = vfmaq_f32(acc[t][0], lo, vld1q_f32(xt));
      acc[t][1] = vfmaq_f32(acc[t][1], hi, vld1q_f32(xt + 4));
    }
  }
  for (int t = 0; t < NT; t++) {
    float s = vaddvq_f32(vaddq_f32(acc[t][0], acc[t][1]));
    for (int cc = c; cc < cols; cc++) s += bf16_to_f32(w[cc]) * x[(size_t)t * xstride + cc];
    out[t] = s;
  }
}

template <int NT>
static inline void fp8_row_dot(const uint8_t* w, const float* srow, const float* x, int xstride, int cols, float* out) {
  float tot[NT];
  for (int t = 0; t < NT; t++) tot[t] = 0;
  for (int c0 = 0, cb = 0; c0 < cols; c0 += 128, cb++) {
    int c1 = std::min(cols, c0 + 128);
    float32x4_t acc[NT][2];
    for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = vdupq_n_f32(0);
    int c = c0;
    for (; c + 16 <= c1; c += 16) {
      float32x4_t wf[4];
      fp8x16_to_f32x16(vld1q_u8(w + c), wf);
      for (int t = 0; t < NT; t++) {
        const float* xt = x + (size_t)t * xstride + c;
        acc[t][0] = vfmaq_f32(acc[t][0], wf[0], vld1q_f32(xt));
        acc[t][1] = vfmaq_f32(acc[t][1], wf[1], vld1q_f32(xt + 4));
        acc[t][0] = vfmaq_f32(acc[t][0], wf[2], vld1q_f32(xt + 8));
        acc[t][1] = vfmaq_f32(acc[t][1], wf[3], vld1q_f32(xt + 12));
      }
    }
    float s = srow[cb] * 256.0f;
    for (int t = 0; t < NT; t++) {
      float p = vaddvq_f32(vaddq_f32(acc[t][0], acc[t][1]));
      // scalar tail (exact decode), already in true units -> divide out the 256 folded into s
      for (int cc = c; cc < c1; cc++) p += fp8e4m3_to_f32(w[cc]) * (1.0f / 256.0f) * x[(size_t)t * xstride + cc];
      tot[t] += p * s;
    }
  }
  for (int t = 0; t < NT; t++) out[t] = tot[t];
}

template <int NT>
static void linear_rows_nt(const Linear& W, const float* x, float* y, int ystride, int r0, int r1) {
  float o[NT];
  for (int r = r0; r < r1; r++) {
    if (W.kind == Linear::BF16) {
      bf16_row_dot<NT>(W.bf16 + (size_t)r * W.cols, x, W.cols, W.cols, o);
    } else {
      fp8_row_dot<NT>(W.fp8 + (size_t)r * W.cols, W.scale + (size_t)(r / 128) * W.scale_cols, x, W.cols, W.cols, o);
    }
    for (int t = 0; t < NT; t++) y[(size_t)t * ystride + r] = o[t];
  }
}

static void linear_rows_T(const Linear& W, const float* x, float* y, int T, int r0, int r1) {
  int t = 0;
  for (; t + 4 <= T; t += 4) linear_rows_nt<4>(W, x + (size_t)t * W.cols, y + (size_t)t * W.rows, W.rows, r0, r1);
  switch (T - t) {
    case 3: linear_rows_nt<3>(W, x + (size_t)t * W.cols, y + (size_t)t * W.rows, W.rows, r0, r1); break;
    case 2: linear_rows_nt<2>(W, x + (size_t)t * W.cols, y + (size_t)t * W.rows, W.rows, r0, r1); break;
    case 1: linear_rows_nt<1>(W, x + (size_t)t * W.cols, y + (size_t)t * W.rows, W.rows, r0, r1); break;
    default: break;
  }
}

void linear_rows_1(const Linear& W, const float* x, float* y, int r0, int r1) {
  linear_rows_nt<1>(W, x, y, W.rows, r0, r1);
}

float row_dot(const Linear& W, int r, const float* x) {
  float o;
  if (W.kind == Linear::BF16) bf16_row_dot<1>(W.bf16 + (size_t)r * W.cols, x, W.cols, W.cols, &o);
  else fp8_row_dot<1>(W.fp8 + (size_t)r * W.cols, W.scale + (size_t)(r / 128) * W.scale_cols, x, W.cols, W.cols, &o);
  return o;
}

// Dequantize rows [r0, r1) to f32 (row-major, cols wide).
static void dequant_rows(const Linear& W, int r0, int r1, float* out) {
  for (int r = r0; r < r1; r++) {
    float* o = out + (size_t)(r - r0) * W.cols;
    if (W.kind == Linear::BF16) {
      const uint16_t* w = W.bf16 + (size_t)r * W.cols;
      int c = 0;
      for (; c + 8 <= W.cols; c += 8) {
        float32x4_t lo, hi;
        bf16x8_to_f32x8(vld1q_u16(w + c), lo, hi);
        vst1q_f32(o + c, lo);
        vst1q_f32(o + c + 4, hi);
      }
      for (; c < W.cols; c++) o[c] = bf16_to_f32(w[c]);
    } else {
      const uint8_t* w = W.fp8 + (size_t)r * W.cols;
      const float* srow = W.scale + (size_t)(r / 128) * W.scale_cols;
      for (int c0 = 0, cb = 0; c0 < W.cols; c0 += 128, cb++) {
        int c1 = std::min(W.cols, c0 + 128);
        float32x4_t s = vdupq_n_f32(srow[cb] * 256.0f);
        int c = c0;
        for (; c + 16 <= c1; c += 16) {
          float32x4_t wf[4];
          fp8x16_to_f32x16(vld1q_u8(w + c), wf);
          for (int k = 0; k < 4; k++) vst1q_f32(o + c + 4 * k, vmulq_f32(wf[k], s));
        }
        for (; c < c1; c++) o[c] = fp8e4m3_to_f32(w[c]) * srow[cb];
      }
    }
  }
}

void linear(const Linear& W, const float* x, float* y, int T, ThreadPool& pool) {
  if (T >= 16) {
    // Prefill: dequantize a slab of rows to f32 and hand the GEMM to Accelerate (runs on the SME/AMX units).
    const int slab = std::max(128, std::min(W.rows, (int)(16u << 20) / (W.cols * 4) / 128 * 128));
    std::vector<float> buf((size_t)slab * W.cols);
    for (int r0 = 0; r0 < W.rows; r0 += slab) {
      int r1 = std::min(W.rows, r0 + slab), nr = r1 - r0;
      pool.parallel_for(nr, std::max(1, nr / (pool.size() * 4)), [&](int64_t a, int64_t b) {
        dequant_rows(W, r0 + (int)a, r0 + (int)b, buf.data() + a * W.cols);
      });
      // y[:, r0:r1] = x [T, cols] * buf^T [cols, nr]
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, nr, W.cols, 1.0f, x, W.cols, buf.data(), W.cols, 0.0f,
                  y + r0, W.rows);
    }
    return;
  }
  // Decode / small batch: bandwidth bound GEMV, each weight row streamed once for all T tokens.
  int grain = std::max(1, std::min(64, W.rows / (pool.size() * 8)));
  pool.parallel_for(W.rows, grain, [&](int64_t a, int64_t b) { linear_rows_T(W, x, y, T, (int)a, (int)b); });
}

void quantize_to_fp8(Linear& L, ThreadPool& pool) {
  if (L.kind != Linear::BF16) return;
  int br = (L.rows + 127) / 128, bc = (L.cols + 127) / 128;
  L.own_q.resize((size_t)L.rows * L.cols);
  L.own_s.resize((size_t)br * bc);
  pool.parallel_for((int64_t)br * bc, 1, [&](int64_t a, int64_t b) {
    for (int64_t blk = a; blk < b; blk++) {
      int rb = (int)(blk / bc), cb = (int)(blk % bc);
      int r0 = rb * 128, r1 = std::min(L.rows, r0 + 128), c0 = cb * 128, c1 = std::min(L.cols, c0 + 128);
      float amax = 0;
      for (int r = r0; r < r1; r++)
        for (int c = c0; c < c1; c++) amax = std::max(amax, std::fabs(bf16_to_f32(L.bf16[(size_t)r * L.cols + c])));
      float s = amax > 0 ? amax / 448.0f : 1.0f;
      float inv = 1.0f / s;
      L.own_s[blk] = s;
      for (int r = r0; r < r1; r++)
        for (int c = c0; c < c1; c++)
          L.own_q[(size_t)r * L.cols + c] = f32_to_fp8e4m3(bf16_to_f32(L.bf16[(size_t)r * L.cols + c]) * inv);
    }
  });
  L.kind = Linear::FP8;
  L.fp8 = L.own_q.data();
  L.scale = L.own_s.data();
  L.scale_cols = bc;
  L.bf16 = nullptr;
}

float dot_f32(const float* a, const float* b, int n) {
  float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  float s = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < n; i++) s += a[i] * b[i];
  return s;
}

void axpy_f32(float* y, const float* x, float a, int n) {
  float32x4_t va = vdupq_n_f32(a);
  int i = 0;
  for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), vld1q_f32(x + i), va));
  for (; i < n; i++) y[i] += a * x[i];
}

float sumsq_f32(const float* a, int n) { return dot_f32(a, a, n); }

}  // namespace fq
