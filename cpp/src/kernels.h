#pragma once
#include <vector>

#include "common.h"
#include "threadpool.h"

namespace fq {

// A dense projection y = W x with W [rows, cols] stored either as BF16 or as FP8-E4M3 with one float scale per
// 128x128 block (DeepSeek/Qwen "weight_block_size" layout; scale = weight_scale_inv, dequant = q * scale).
struct Linear {
  enum Kind { None, BF16, FP8 } kind = None;
  int rows = 0, cols = 0;
  const uint16_t* bf16 = nullptr;
  const uint8_t* fp8 = nullptr;
  const float* scale = nullptr;  // [ceil(rows/128), ceil(cols/128)]
  int scale_cols = 0;
  // Owned storage when we re-quantize BF16 -> FP8 at load time.
  std::vector<uint8_t> own_q;
  std::vector<float> own_s;

  size_t bytes() const {
    return kind == BF16 ? (size_t)rows * cols * 2 : (size_t)rows * cols + own_s.size() * 4;
  }
};

// Quantize a BF16 linear in place to block-FP8 (128x128, amax/448 scale, RNE). Uses the pool.
void quantize_to_fp8(Linear& L, ThreadPool& pool);

// y[t, r] = sum_c W[r, c] * x[t, c] for t < T. x: [T, cols], y: [T, rows]. If accumulate, y += result*alpha.
void linear(const Linear& W, const float* x, float* y, int T, ThreadPool& pool);

// Rows [r0, r1) only, single thread (used inside fused parallel regions, e.g. MoE experts).
void linear_rows_1(const Linear& W, const float* x, float* y, int r0, int r1);

// Dot of one FP8/BF16 row with x (single token).
float row_dot(const Linear& W, int r, const float* x);

// --- small vector helpers (NEON) ---
float dot_f32(const float* a, const float* b, int n);
void axpy_f32(float* y, const float* x, float a, int n);
float sumsq_f32(const float* a, int n);

}  // namespace fq
