// GENERATED from metal/kernels.metal by scripts/gen_shaders.sh — edit that file, not this one.
let metalSource = #"""
// Qwen4-MoE Metal kernels — single source shared by the Swift engine (scripts/gen_shaders.sh -> Shaders.swift)
// and the C++ engine (embedded by CMake). Compiled at runtime from source.
// Metal kernels for the Qwen4-MoE decoder. Compiled at runtime (MTLDevice.makeLibrary(source:)).
// Conventions: activations are float32; weights are BF16 or FP8-E4M3 with 128x128 block scales (q * scale).
// FP8 -> half uses the bit trick  h = (b & 0x7F) << 7 | (b & 0x80) << 8  ==  value * 2^-8  (exact, incl. subnormals),
// and the 2^8 is folded into the block scale.
#include <metal_stdlib>
using namespace metal;

constant float FP8_FIX = 256.0f;

inline float bf16f(ushort u) { return as_type<float>(uint(u) << 16); }

// 4 fp8 bytes packed in a uint -> 4 floats (value * 2^-8)
inline float4 fp8x4(uint x) {
  uint lo = x & 0x00FF00FFu;          // bytes 0,2
  uint hi = (x >> 8) & 0x00FF00FFu;   // bytes 1,3
  uint hl = ((lo & 0x007F007Fu) << 7) | ((lo & 0x00800080u) << 8);
  uint hh = ((hi & 0x007F007Fu) << 7) | ((hi & 0x00800080u) << 8);
  half2 a = as_type<half2>(hl);  // e0, e2
  half2 b = as_type<half2>(hh);  // e1, e3
  return float4(a.x, b.x, a.y, b.y);
}
inline float fp8f(uchar b) {
  ushort h = ushort((uint(b & 0x7F) << 7) | (uint(b & 0x80) << 8));
  return float(as_type<half>(h)) * FP8_FIX;
}

// Weight rows in the released checkpoint are only 8-byte aligned (safetensors packs tensors after an arbitrary-length
// header), so 16-byte weight vectors are fetched as two 8-byte loads; across a simdgroup they still coalesce into
// contiguous 512-byte segments.
inline uint4 wld(device const uint2* p, uint c) { uint2 a = p[2 * c], b = p[2 * c + 1]; return uint4(a.x, a.y, b.x, b.y); }

inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

struct GemvArgs { uint rows; uint cols; uint scols; uint T; uint ystride; uint xstride; };

// ---------------------------------------------------------------- GEMV (decode / tiny batches, T <= 4)
// one simdgroup per output row, 8 rows per threadgroup.
kernel void gemv_bf16(device const ushort* W [[buffer(0)]], device const float* X [[buffer(1)]],
                      device float* Y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint r = tg * 8 + sg;
  if (r >= a.rows) return;
  device const uint2* w4 = (device const uint2*)(W + (ulong)r * a.cols);
  float acc[4] = {0, 0, 0, 0};
  uint n8 = a.cols / 8;
  for (uint c = lane; c < n8; c += 32) {
    uint4 v = wld(w4, c);
    float4 w0 = float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xFFFF0000u),
                       as_type<float>(v.y << 16), as_type<float>(v.y & 0xFFFF0000u));
    float4 w1 = float4(as_type<float>(v.z << 16), as_type<float>(v.z & 0xFFFF0000u),
                       as_type<float>(v.w << 16), as_type<float>(v.w & 0xFFFF0000u));
    for (uint t = 0; t < 4; t++) {
      if (t >= a.T) break;
      device const float4* x4 = (device const float4*)(X + (ulong)t * a.xstride + c * 8);
      acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
    }
  }
  for (uint t = 0; t < 4; t++) {
    if (t >= a.T) break;
    float s = simd_sum(acc[t]);
    if (lane == 0) Y[(ulong)t * a.ystride + r] = s;
  }
}

kernel void gemv_fp8(device const uchar* W [[buffer(0)]], device const float* S [[buffer(4)]],
                     device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                     constant GemvArgs& a [[buffer(3)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  uint r = tg * 8 + sg;
  if (r >= a.rows) return;
  device const uint2* w4 = (device const uint2*)(W + (ulong)r * a.cols);
  device const float* srow = S + (r / 128) * a.scols;
  float acc[4] = {0, 0, 0, 0};
  uint n16 = a.cols / 16;
  for (uint c = lane; c < n16; c += 32) {
    uint4 v = wld(w4, c);
    float s = srow[c / 8] * FP8_FIX;
    float4 w0 = fp8x4(v.x) * s, w1 = fp8x4(v.y) * s, w2 = fp8x4(v.z) * s, w3 = fp8x4(v.w) * s;
    for (uint t = 0; t < 4; t++) {
      if (t >= a.T) break;
      device const float4* x4 = (device const float4*)(X + (ulong)t * a.xstride + c * 16);
      acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]) + dot(w2, x4[2]) + dot(w3, x4[3]);
    }
  }
  for (uint t = 0; t < 4; t++) {
    if (t >= a.T) break;
    float s = simd_sum(acc[t]);
    if (lane == 0) Y[(ulong)t * a.ystride + r] = s;
  }
}

// Split-K GEMV for projections with few output rows (router, hyper-connection down, k/v, shared expert...):
// one 256-thread threadgroup per row, the 8 simdgroups split the columns -> enough threads to saturate bandwidth.
template <bool FP8>
inline void gemv_sk_impl(device const uchar* W, device const float* S, device const float* X, device float* Y,
                         constant GemvArgs& a, uint r, uint sg, uint lane, threadgroup float* part) {
  float acc[4] = {0, 0, 0, 0};
  uint tid = sg * 32 + lane;
  if (FP8) {
    device const uint2* w4 = (device const uint2*)(W + (ulong)r * a.cols);
    device const float* srow = S + (r / 128) * a.scols;
    uint n16 = a.cols / 16;
    for (uint c = tid; c < n16; c += 256) {
      uint4 v = wld(w4, c);
      float s = srow[c / 8] * FP8_FIX;
      float4 w0 = fp8x4(v.x) * s, w1 = fp8x4(v.y) * s, w2 = fp8x4(v.z) * s, w3 = fp8x4(v.w) * s;
      for (uint t = 0; t < 4; t++) {
        if (t >= a.T) break;
        device const float4* x4 = (device const float4*)(X + (ulong)t * a.xstride + c * 16);
        acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]) + dot(w2, x4[2]) + dot(w3, x4[3]);
      }
    }
  } else {
    device const uint2* w4 = (device const uint2*)(W + (ulong)r * a.cols * 2);
    uint n8 = a.cols / 8;
    for (uint c = tid; c < n8; c += 256) {
      uint4 v = wld(w4, c);
      float4 w0 = float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xFFFF0000u),
                         as_type<float>(v.y << 16), as_type<float>(v.y & 0xFFFF0000u));
      float4 w1 = float4(as_type<float>(v.z << 16), as_type<float>(v.z & 0xFFFF0000u),
                         as_type<float>(v.w << 16), as_type<float>(v.w & 0xFFFF0000u));
      for (uint t = 0; t < 4; t++) {
        if (t >= a.T) break;
        device const float4* x4 = (device const float4*)(X + (ulong)t * a.xstride + c * 8);
        acc[t] += dot(w0, x4[0]) + dot(w1, x4[1]);
      }
    }
  }
  for (uint t = 0; t < 4; t++) {
    float v = simd_sum(acc[t]);
    if (lane == 0) part[t * 8 + sg] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < a.T) {
    float v = 0;
    for (uint i = 0; i < 8; i++) v += part[lane * 8 + i];
    Y[(ulong)lane * a.ystride + r] = v;
  }
}
kernel void gemv_bf16_sk(device const uchar* W [[buffer(0)]], device const float* X [[buffer(1)]],
                         device float* Y [[buffer(2)]], constant GemvArgs& a [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  gemv_sk_impl<false>(W, nullptr, X, Y, a, tg, sg, lane, part);
}
kernel void gemv_fp8_sk(device const uchar* W [[buffer(0)]], device const float* S [[buffer(4)]],
                        device const float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                        constant GemvArgs& a [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  gemv_sk_impl<true>(W, S, X, Y, a, tg, sg, lane, part);
}

// ---------------------------------------------------------------- GEMM (prefill): Y[T,R] = X[T,K] * W[R,K]^T
// Threadgroup tile 32 tokens x 64 rows, K step 32, 4 simdgroups (2x2), half inputs, float accumulate.
struct GemmArgs { uint T; uint R; uint K; uint scols; uint isfp8; };

#ifndef GEMM_T
#define GEMM_T float
#endif
typedef GEMM_T gemm_t;
kernel void gemm_w(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
                   device float* Y [[buffer(2)]], constant GemmArgs& a [[buffer(3)]],
                   device const float* S [[buffer(4)]],
                   uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BT = 32, BR = 64, BK = 32;
  threadgroup gemm_t Xs[BT * BK];
  threadgroup gemm_t Ws[BR * BK];
  threadgroup float Cs[4][16 * 32];
  uint t0 = tgp.y * BT, r0 = tgp.x * BR;
  uint sgT = (sg / 2) * 16, sgR = (sg % 2) * 32;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0);
  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    // X tile: 32x32, 8 per thread
    {
      uint row = tid / 4, col = (tid % 4) * 8;
      uint t = t0 + row;
      for (uint q = 0; q < 8; q++) {
        uint k = k0 + col + q;
        Xs[row * BK + col + q] = (t < a.T && k < a.K) ? gemm_t(X[(ulong)t * a.K + k]) : gemm_t(0);
      }
    }
    // W tile: 64x32, 16 per thread
    {
      uint row = tid / 2, col = (tid % 2) * 16;
      uint r = r0 + row;
      if (a.isfp8) {
        float s = (r < a.R) ? S[(r / 128) * a.scols + (k0 + col) / 128] : 0.0f;
        device const uchar* wr = W + (ulong)r * a.K;
        for (uint q = 0; q < 16; q++) {
          uint k = k0 + col + q;
          Ws[row * BK + col + q] = (r < a.R && k < a.K) ? gemm_t(fp8f(wr[k]) * s) : gemm_t(0);
        }
      } else {
        device const ushort* wr = (device const ushort*)W + (ulong)r * a.K;
        for (uint q = 0; q < 16; q++) {
          uint k = k0 + col + q;
          Ws[row * BK + col + q] = (r < a.R && k < a.K) ? gemm_t(bf16f(wr[k])) : gemm_t(0);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_matrix<gemm_t, 8, 8> A[2], B[4];
      for (uint i = 0; i < 2; i++) simdgroup_load(A[i], Xs + (sgT + 8 * i) * BK + kk, BK);
      for (uint j = 0; j < 4; j++) simdgroup_load(B[j], Ws + (sgR + 8 * j) * BK + kk, BK, ulong2(0, 0), true);
      for (uint i = 0; i < 2; i++)
        for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], A[i], B[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* C = Cs[sg];
  for (uint i = 0; i < 2; i++)
    for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], C + (8 * i) * 32 + 8 * j, 32);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  uint lane = tid % 32;
  for (uint e = lane; e < 16 * 32; e += 32) {
    uint tt = t0 + sgT + e / 32, rr = r0 + sgR + e % 32;
    if (tt < a.T && rr < a.R) Y[(ulong)tt * a.R + rr] = C[e];
  }
}


// ---------------------------------------------------------------- MoE (decode): experts addressed via pointer table
struct ExpertPtrs {
  device const uchar* g; device const float* gs;
  device const uchar* u; device const float* us;
  device const uchar* d; device const float* ds;
};
struct MoeArgs { uint hidden; uint inter; uint K; uint gscols; uint dscols; uint accum; uint T; };  // K = slots per token

// H[k][i] = silu(gate_k[i] . x) * (up_k[i] . x)   for the K routed experts (activation fused)
kernel void moe_gate_up(device const ExpertPtrs* tab [[buffer(0)]], device const uint* ids [[buffer(1)]],
                        device const float* X [[buffer(2)]], device float* H [[buffer(3)]],
                        constant MoeArgs& a [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint row = tg * 8 + sg;
  uint I = a.inter;
  if (row >= a.T * a.K * I) return;
  uint tk = row / I, r = row % I;  // tk = t * K + k
  uint t = tk / a.K;
  X += (ulong)t * a.hidden;
  ExpertPtrs p = tab[ids[tk]];
  device const uint2* g4 = (device const uint2*)(p.g + (ulong)r * a.hidden);
  device const uint2* u4 = (device const uint2*)(p.u + (ulong)r * a.hidden);
  device const float* gs = p.gs + (r / 128) * a.gscols;
  device const float* us = p.us + (r / 128) * a.gscols;
  float ag = 0, au = 0;
  for (uint c = lane; c < a.hidden / 16; c += 32) {
    uint4 vg = wld(g4, c), vu = wld(u4, c);
    device const float4* x4 = (device const float4*)(X + c * 16);
    float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
    ag += (dot(fp8x4(vg.x), x0) + dot(fp8x4(vg.y), x1) + dot(fp8x4(vg.z), x2) + dot(fp8x4(vg.w), x3)) * gs[c / 8];
    au += (dot(fp8x4(vu.x), x0) + dot(fp8x4(vu.y), x1) + dot(fp8x4(vu.z), x2) + dot(fp8x4(vu.w), x3)) * us[c / 8];
  }
  ag = simd_sum(ag) * FP8_FIX;
  au = simd_sum(au) * FP8_FIX;
  if (lane == 0) H[tk * I + r] = silu(ag) * au;
}

// Y[r] += sum_k w_k * down_k[r,:] . H[k]
kernel void moe_down(device const ExpertPtrs* tab [[buffer(0)]], device const uint* ids [[buffer(1)]],
                     device const float* wts [[buffer(2)]], device const float* H [[buffer(3)]],
                     device float* Y [[buffer(4)]], constant MoeArgs& a [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  // expert pointers + weights cached in threadgroup memory (avoids the ids -> table -> weight load chain per row)
  threadgroup ExpertPtrs tp[16];
  threadgroup float wk[16];
  uint t = (tg * 8) / a.hidden;  // hidden % 8 == 0: a threadgroup never straddles tokens
  if (tid < a.K && t < a.T) { tp[tid] = tab[ids[t * a.K + tid]]; wk[tid] = wts[t * a.K + tid]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rr = tg * 8 + sg;
  if (rr >= a.T * a.hidden) return;
  uint r = rr % a.hidden;
  uint I = a.inter;
  H += (ulong)t * a.K * I;
  Y += (ulong)t * a.hidden;
  float tot = 0;  // per-lane partial; a single simd_sum at the end
  for (uint k = 0; k < a.K; k++) {
    ExpertPtrs p = tp[k];
    device const uint2* w4 = (device const uint2*)(p.d + (ulong)r * I);
    device const float* srow = p.ds + (r / 128) * a.dscols;
    device const float4* h4 = (device const float4*)(H + k * I);
    float acc = 0;
    for (uint c = lane; c < I / 16; c += 32) {
      uint4 v = wld(w4, c);
      acc += (dot(fp8x4(v.x), h4[c * 4]) + dot(fp8x4(v.y), h4[c * 4 + 1]) + dot(fp8x4(v.z), h4[c * 4 + 2]) +
              dot(fp8x4(v.w), h4[c * 4 + 3])) * srow[c / 8];
    }
    tot += wk[k] * acc;
  }
  tot = simd_sum(tot);
  if (lane == 0) Y[r] = (a.accum ? Y[r] : 0.0f) + tot * FP8_FIX;
}

// softmax over E router logits, top-K (ties -> lower index), renormalise
kernel void router_topk(device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]],
                        device float* wts [[buffer(2)]], constant uint& E [[buffer(3)]], constant uint& K [[buffer(4)]],
                        constant uint& norm [[buffer(5)]], device const float* sgate [[buffer(6)]],
                        constant uint& shared [[buffer(7)]], uint tid [[thread_index_in_threadgroup]],
                        uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tt [[threadgroup_position_in_grid]]) {
  // one threadgroup per token; slots per token = K (+1 with the shared-expert slot)
  uint stride = K + (shared != 0xFFFFFFFFu ? 1 : 0);
  logits += (ulong)tt * E; ids += tt * stride; wts += tt * stride; sgate += tt;
  // simdgroup reductions: 1 barrier per selection round (double-buffered scratch) instead of log2(nthr)
  threadgroup float p[1024];
  threadgroup float sv[2][32];
  threadgroup uint si[2][32];
  uint nsg = (nthr + 31) / 32;
  float mx = -INFINITY;
  for (uint e = tid; e < E; e += nthr) mx = max(mx, logits[e]);
  mx = simd_max(mx);
  if (lane == 0) sv[0][sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = -INFINITY;
  for (uint q = 0; q < nsg; q++) mx = max(mx, sv[0][q]);
  float sum = 0;
  for (uint e = tid; e < E; e += nthr) { float v = exp(logits[e] - mx); p[e] = v; sum += v; }
  sum = simd_sum(sum);
  if (lane == 0) sv[1][sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0;
  for (uint q = 0; q < nsg; q++) tot += sv[1][q];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float wsum = 0;
  for (uint k = 0; k < K; k++) {
    uint b = k & 1;
    float bv = -1; uint bi = 0xFFFFFFFFu;
    for (uint e = tid; e < E; e += nthr) if (p[e] > bv) { bv = p[e]; bi = e; }  // own elements only
    float m = simd_max(bv);
    uint mi = simd_min(bv == m ? bi : 0xFFFFFFFFu);
    if (lane == 0) { sv[b][sg] = m; si[b][sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float wv = -1; uint wi = 0xFFFFFFFFu;
    for (uint q = 0; q < nsg; q++) {
      float v = sv[b][q]; uint ix = si[b][q];
      if (v > wv || (v == wv && ix < wi)) { wv = v; wi = ix; }
    }
    if (wi % nthr == tid) p[wi] = -2;  // owner removes the winner
    if (tid == 0) { ids[k] = wi; wts[k] = wv / tot; }
    wsum += wv / tot;
  }
  if (tid == 0 && norm) for (uint k = 0; k < K; k++) wts[k] /= wsum;
  // shared expert folded into the routed kernels as slot K (weight sigmoid(shared_expert_gate . x))
  if (tid == 0 && shared != 0xFFFFFFFFu) { ids[K] = shared; wts[K] = sigm(sgate[0]); }
}

// ---------------------------------------------------------------- fused hyper-connection mixer (decode, T = 1)
// Uses linearity: W . (H*w*r_g) = sum_g r_g * (W_g . (H_g*w_g)), so the group RMS norm is folded into the GEMV.
// hc_down: rows [0,nd) -> A = silu(down . Hn / hc); rows [nd, nd+ni) -> Z = inject . Hn; TG 0 also writes r_g.
struct HcArgs { uint hs; uint hc; float eps; uint nd; uint ni; uint dfp8; uint dscols; uint ifp8; uint iscols; uint ncols; };
#define HC_MAX 8
kernel void hc_down(device const float* H [[buffer(0)]], device const float* w1p [[buffer(1)]],
                    device const uchar* Wd [[buffer(2)]], device const float* Sd [[buffer(3)]],
                    device const uchar* Wi [[buffer(4)]], device const float* Si [[buffer(5)]],
                    device float* A [[buffer(6)]], device float* Z [[buffer(7)]], device float* R [[buffer(8)]],
                    constant HcArgs& a [[buffer(9)]],
                    uint2 tg2 [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][2 * HC_MAX];
  uint row = tg2.x, t = tg2.y;  // grid y = token (T <= 4)
  H += (ulong)t * a.hs * a.hc; A += t * a.nd; Z += t * a.ni; R += t * a.hc;
  bool inj = row >= a.nd;
  uint r = inj ? row - a.nd : row;
  bool fp8 = inj ? a.ifp8 : a.dfp8;
  uint scols = inj ? a.iscols : a.dscols;
  device const uchar* W = inj ? Wi : Wd;
  device const float* S = inj ? Si : Sd;
  // loop over streams explicitly (scalar accumulators, no dynamically indexed register arrays)
  for (uint g = 0; g < a.hc; g++) {
    float acc = 0, ss = 0;
    if (fp8) {
      device const uint2* w4 = (device const uint2*)(W + (ulong)r * a.ncols + g * a.hs);
      device const float* srow = S + (r / 128) * scols + g * a.hs / 128;
      device const float4* x4 = (device const float4*)(H + g * a.hs);
      device const float4* n4 = (device const float4*)(w1p + g * a.hs);
      for (uint c = tid; c < a.hs / 16; c += 256) {
        float4 x0 = x4[c * 4], x1 = x4[c * 4 + 1], x2 = x4[c * 4 + 2], x3 = x4[c * 4 + 3];
        ss += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);
        uint4 v = wld(w4, c);
        acc += (dot(fp8x4(v.x), x0 * n4[c * 4]) + dot(fp8x4(v.y), x1 * n4[c * 4 + 1]) +
                dot(fp8x4(v.z), x2 * n4[c * 4 + 2]) + dot(fp8x4(v.w), x3 * n4[c * 4 + 3])) * srow[c / 8];
      }
      acc *= FP8_FIX;
    } else {
      device const uint2* w4 = (device const uint2*)(W + ((ulong)r * a.ncols + g * a.hs) * 2);
      device const float4* x4 = (device const float4*)(H + g * a.hs);
      device const float4* n4 = (device const float4*)(w1p + g * a.hs);
      for (uint c = tid; c < a.hs / 8; c += 256) {
        float4 x0 = x4[c * 2], x1 = x4[c * 2 + 1];
        ss += dot(x0, x0) + dot(x1, x1);
        uint4 v = wld(w4, c);
        float4 w0 = float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xFFFF0000u),
                           as_type<float>(v.y << 16), as_type<float>(v.y & 0xFFFF0000u));
        float4 w1 = float4(as_type<float>(v.z << 16), as_type<float>(v.z & 0xFFFF0000u),
                           as_type<float>(v.w << 16), as_type<float>(v.w & 0xFFFF0000u));
        acc += dot(w0, x0 * n4[c * 2]) + dot(w1, x1 * n4[c * 2 + 1]);
      }
    }
    float u = simd_sum(acc), v = simd_sum(ss);
    if (lane == 0) { part[sg][g] = u; part[sg][HC_MAX + g] = v; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float out = 0;
    for (uint g = 0; g < a.hc; g++) {
      float u = 0, v = 0;
      for (uint i = 0; i < 8; i++) { u += part[i][g]; v += part[i][HC_MAX + g]; }
      float rg = rsqrt(v / a.hs + a.eps);
      out += u * rg;
      if (row == 0) R[g] = rg;
    }
    if (inj) Z[r] = out;
    else A[r] = silu(out / a.hc);
  }
}

// mixed[j] = mean_s sigmoid(up[s*hs+j] . A) * H[s*hs+j] * w[s*hs+j] * r_s     (one simdgroup per channel j)
struct HcUpArgs { uint hs; uint hc; uint K; uint fp8; uint scols; };
kernel void hc_up_mix(device const float* H [[buffer(0)]], device const float* w1p [[buffer(1)]],
                      device const uchar* W [[buffer(2)]], device const float* S [[buffer(3)]],
                      device const float* A [[buffer(4)]], device const float* R [[buffer(5)]],
                      device float* O [[buffer(6)]], constant HcUpArgs& a [[buffer(7)]],
                      uint2 tg2 [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  uint j = tg2.x * 8 + sg, t = tg2.y;
  H += (ulong)t * a.hs * a.hc; A += t * a.K; R += t * a.hc; O += t * a.hs;
  if (j >= a.hs) return;
  float res = 0;
  for (uint s = 0; s < a.hc; s++) {
    uint row = s * a.hs + j;
    float d = 0;
    if (a.fp8) {
      device const uint2* w4 = (device const uint2*)(W + (ulong)row * a.K);
      device const float* srow = S + (row / 128) * a.scols;
      for (uint c = lane; c < a.K / 16; c += 32) {
        uint4 v = wld(w4, c);
        device const float4* x4 = (device const float4*)(A + c * 16);
        d += (dot(fp8x4(v.x), x4[0]) + dot(fp8x4(v.y), x4[1]) + dot(fp8x4(v.z), x4[2]) + dot(fp8x4(v.w), x4[3])) *
             srow[c / 8];
      }
      d *= FP8_FIX;
    } else {
      device const uint2* w4 = (device const uint2*)(W + (ulong)row * a.K * 2);
      for (uint c = lane; c < a.K / 8; c += 32) {
        uint4 v = wld(w4, c);
        float4 w0 = float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xFFFF0000u),
                           as_type<float>(v.y << 16), as_type<float>(v.y & 0xFFFF0000u));
        float4 w1 = float4(as_type<float>(v.z << 16), as_type<float>(v.z & 0xFFFF0000u),
                           as_type<float>(v.w << 16), as_type<float>(v.w & 0xFFFF0000u));
        device const float4* x4 = (device const float4*)(A + c * 8);
        d += dot(w0, x4[0]) + dot(w1, x4[1]);
      }
    }
    d = simd_sum(d);
    res += sigm(d) * H[row] * w1p[row] * R[s];
  }
  if (lane == 0) O[j] = res / a.hc;
}

// MTP input streams: O[t][s][i] = A[(t*hc + s)*hs + i] + B[t*hs + i]   (fc_hidden per stream + fc_embedding)
kernel void mtp_combine(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]],
                        device float* O [[buffer(2)]], constant uint& hs [[buffer(3)]], constant uint& hc [[buffer(4)]],
                        constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint c = i % hs, t = i / (hs * hc);
  O[i] = A[i] + B[(ulong)t * hs + c];
}
kernel void copy_f32(device const float* A [[buffer(0)]], device float* B [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
  if (i < n) B[i] = A[i];
}

// ---------------------------------------------------------------- norms & elementwise
// out[g] = x[g] * rsqrt(mean(x[g]^2) + eps) * w1p[(g % groups)]   (w1p already 1 + w)
kernel void rms_group(device const float* X [[buffer(0)]], device const float* w1p [[buffer(1)]],
                      device float* O [[buffer(2)]], constant uint& gsize [[buffer(3)]],
                      constant uint& groups [[buffer(4)]], constant float& eps [[buffer(5)]],
                      uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device const float* x = X + (ulong)g * gsize;
  float s = 0;
  for (uint i = tid; i < gsize; i += nthr) s += x[i] * x[i];
  s = simd_sum(s);
  if (lane == 0) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = lane < (nthr + 31) / 32 ? part[lane] : 0;
    v = simd_sum(v);
    if (lane == 0) part[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(part[0] / gsize + eps);
  device const float* w = w1p + (g % groups) * gsize;
  for (uint i = tid; i < gsize; i += nthr) O[(ulong)g * gsize + i] = x[i] * inv * w[i];
}

kernel void silu_scale(device float* A [[buffer(0)]], constant float& sc [[buffer(1)]], constant uint& n [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  if (i < n) A[i] = silu(A[i] * sc);
}
kernel void silu_mul(device const float* G [[buffer(0)]], device const float* U [[buffer(1)]],
                     device float* O [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < n) O[i] = silu(G[i]) * U[i];
}
// mixed[t,i] = mean_s sigmoid(M[t,s,i]) * Hn[t,s,i]
kernel void hc_mix(device const float* M [[buffer(0)]], device const float* Hn [[buffer(1)]],
                   device float* O [[buffer(2)]], constant uint& hs [[buffer(3)]], constant uint& hc [[buffer(4)]],
                   constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint t = i / hs, c = i % hs;
  float s = 0;
  for (uint k = 0; k < hc; k++) { ulong o = ((ulong)t * hc + k) * hs + c; s += sigm(M[o]) * Hn[o]; }
  O[i] = s / hc;
}
// H[t,s,i] += 2*sigmoid(Z[t,s]/hc) * Y[t,i]
kernel void hc_inject(device float* H [[buffer(0)]], device const float* Y [[buffer(1)]],
                      device const float* Z [[buffer(2)]], constant uint& hs [[buffer(3)]], constant uint& hc [[buffer(4)]],
                      constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint c = i % hs, ts = i / hs, t = ts / hc;
  H[i] += 2.0f * sigm(Z[ts] / hc) * Y[(ulong)t * hs + c];
}
kernel void embed(device const ushort* E [[buffer(0)]], device const uint* ids [[buffer(1)]],
                  device float* H [[buffer(2)]], constant uint& hs [[buffer(3)]], constant uint& hc [[buffer(4)]],
                  constant uint& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint c = i % hs, t = i / (hs * hc);
  H[i] = bf16f(E[(ulong)ids[t] * hs + c]);
}
// Y[t,i] = sigmoid(SG[t]) * Y[t,i]   (shared expert gate)
kernel void row_sigmoid_scale(device float* Y [[buffer(0)]], device const float* SG [[buffer(1)]],
                              constant uint& hs [[buffer(2)]], constant uint& n [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
  if (i < n) Y[i] *= sigm(SG[i / hs]);
}
kernel void gather_rows(device const float* X [[buffer(0)]], device const uint* idx [[buffer(1)]],
                        device float* O [[buffer(2)]], constant uint& cols [[buffer(3)]], constant uint& n [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
  if (i < n) O[i] = X[(ulong)idx[i / cols] * cols + i % cols];
}
kernel void scatter_add_rows(device const float* X [[buffer(0)]], device const uint* idx [[buffer(1)]],
                             device const float* w [[buffer(2)]], device float* O [[buffer(3)]],
                             constant uint& cols [[buffer(4)]], constant uint& n [[buffer(5)]],
                             uint i [[thread_position_in_grid]]) {
  if (i < n) { uint r = i / cols; O[(ulong)idx[r] * cols + i % cols] += w[r] * X[i]; }
}

// Y[t, c] += sum_k w[t*K + k] * D[pos[t*K + k] - lo, c] over the slots whose rows lie in this pass [lo, hi)
// (grouped MoE prefill; fixed slot order: deterministic)
kernel void moe_combine(device const float* D [[buffer(0)]], device const uint* pos [[buffer(1)]],
                        device const float* w [[buffer(2)]], device float* Y [[buffer(3)]],
                        constant uint& hs [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& n [[buffer(6)]],
                        constant uint2& range [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint t = i / hs, c = i % hs;
  float acc = 0;
  for (uint k = 0; k < K; k++) {
    uint p = pos[t * K + k];
    if (p >= range.x && p < range.y) acc += w[t * K + k] * D[(ulong)(p - range.x) * hs + c];
  }
  Y[i] += acc;
}

// ---------------------------------------------------------------- Gated DeltaNet
// causal depthwise conv (kernel K) + SiLU over T steps, rolling state [(K-1)][C]; in place on X [T][C]
kernel void dn_conv(device float* X [[buffer(0)]], device float* st [[buffer(1)]], device const float* w [[buffer(2)]],
                    constant uint& T [[buffer(3)]], constant uint& C [[buffer(4)]], constant uint& K [[buffer(5)]],
                    device float* stck [[buffer(6)]], constant uint& ck [[buffer(7)]],
                    uint c [[thread_position_in_grid]]) {
  if (c >= C) return;
  float win[8];
  for (uint j = 0; j + 1 < K; j++) win[j] = st[j * C + c];
  for (uint t = 0; t < T; t++) {
    win[K - 1] = X[(ulong)t * C + c];
    float o = 0;
    for (uint j = 0; j < K; j++) o += w[c * K + j] * win[j];
    for (uint j = 0; j + 1 < K; j++) win[j] = win[j + 1];
    X[(ulong)t * C + c] = silu(o);
    if (t >= ck && t + 1 < T)  // checkpoints after steps ck..T-2 (speculative rollback), one state each
      for (uint j = 0; j + 1 < K; j++) stck[(ulong)(t - ck) * (K - 1) * C + j * C + c] = win[j];
  }
  for (uint j = 0; j + 1 < K; j++) st[j * C + c] = win[j];
}
// l2-normalise q,k heads (q also * 1/sqrt(dk)); one simdgroup per (t, head)
kernel void dn_qk_norm(device float* X [[buffer(0)]], constant uint& C [[buffer(1)]], constant uint& nk [[buffer(2)]],
                       constant uint& dk [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint t = g / (2 * nk), h = g % (2 * nk);
  device float* v = X + (ulong)t * C + h * dk;
  float s = 0;
  for (uint i = lane; i < dk; i += 32) s += v[i] * v[i];
  s = simd_sum(s);
  float inv = rsqrt(s + 1e-6f);
  if (h < nk) inv *= rsqrt(float(dk));
  for (uint i = lane; i < dk; i += 32) v[i] *= inv;
}
struct DnArgs { uint T; uint C; uint nk; uint nv; uint dk; uint dv; uint vd; float eps; };
// Register-resident DeltaNet recurrence (dk = dv = 128): 1024 threads per value head, thread (r, j) owns rows
// [16r, 16r+16) of state column j. The state is read once and written once per call (for all T steps), and
// q/k L2-normalisation is done in-threadgroup (no separate dn_qk_norm pass).
#define DN_D 128
#define DN_RG 8
#define DN_ROWS (DN_D / DN_RG)
kernel void dn_recurrent_reg(device const float* X [[buffer(0)]], device const float* Z [[buffer(1)]],
                             device const float* B [[buffer(2)]], device const float* A [[buffer(3)]],
                             device float* S [[buffer(4)]], device const float* negA [[buffer(5)]],
                             device const float* dtb [[buffer(6)]], device const float* nw [[buffer(7)]],
                             device float* O [[buffer(8)]], constant DnArgs& a [[buffer(9)]],
                             device float* Sck [[buffer(10)]], constant uint& ck [[buffer(11)]],
                             uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[DN_D], ks[DN_D], red[DN_RG * DN_D], part[32], nrm[2];
  uint j = tid % DN_D, r = tid / DN_D, i0 = r * DN_ROWS;
  uint kh = h / (a.nv / a.nk), kd = a.nk * DN_D;
  device float* Sh = S + (ulong)h * DN_D * DN_D;
  float s[DN_ROWS];
  for (uint q = 0; q < DN_ROWS; q++) s[q] = Sh[(i0 + q) * DN_D + j];
  float qscale = rsqrt(float(DN_D));
  for (uint t = 0; t < a.T; t++) {
    device const float* row = X + (ulong)t * a.C;
    // load q,k (simdgroups 0-3 -> q, 4-7 -> k) and their squared norms
    if (tid < 2 * DN_D) {
      bool isk = tid >= DN_D;
      uint i = tid % DN_D;
      float x = row[(isk ? kd : 0) + kh * DN_D + i];
      (isk ? ks : qs)[i] = x;
      float sq = simd_sum(x * x);
      if (lane == 0) part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      nrm[0] = rsqrt(part[0] + part[1] + part[2] + part[3] + 1e-6f) * qscale;
      nrm[1] = rsqrt(part[4] + part[5] + part[6] + part[7] + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qn = nrm[0], kn = nrm[1];
    float beta = sigm(B[t * a.nv + h]);
    float av = A[t * a.nv + h] + dtb[h];
    float sp = av > 20.0f ? av : log(1.0f + exp(av));
    float g = exp(negA[h] * sp);
    float kv = 0;
    for (uint q = 0; q < DN_ROWS; q++) { s[q] *= g; kv += s[q] * ks[i0 + q]; }
    red[tid] = kv * kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kvt = 0;
    for (uint rr = 0; rr < DN_RG; rr++) kvt += red[rr * DN_D + j];
    float v = row[2 * kd + h * DN_D + j];
    float delta = (v - kvt) * beta * kn;  // k_i normalised = ks[i] * kn
    float o = 0;
    for (uint q = 0; q < DN_ROWS; q++) { s[q] += ks[i0 + q] * delta; o += s[q] * qs[i0 + q]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    red[tid] = o * qn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r == 0) {
      float ot = 0;
      for (uint rr = 0; rr < DN_RG; rr++) ot += red[rr * DN_D + j];
      float ss = simd_sum(ot * ot);
      if (lane == 0) part[8 + sg] = ss;
      red[j] = ot;  // only this thread reads red[j] below; other r==0 threads touch other j
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r == 0) {
      float tot = part[8] + part[9] + part[10] + part[11];
      float inv = rsqrt(tot / DN_D + a.eps);
      float z = Z[(ulong)t * a.vd + h * DN_D + j];
      O[(ulong)t * a.vd + h * DN_D + j] = nw[j] * (red[j] * inv) * sigm(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= ck && t + 1 < a.T) {  // checkpoints: state after steps ck..T-2 (speculative decoding rollback)
      device float* Sc = Sck + ((ulong)(t - ck) * a.nv + h) * DN_D * DN_D;
      for (uint q = 0; q < DN_ROWS; q++) Sc[(i0 + q) * DN_D + j] = s[q];
    }
  }
  for (uint q = 0; q < DN_ROWS; q++) Sh[(i0 + q) * DN_D + j] = s[q];
}

// Chunked gated delta rule (prefill): the same recurrence as dn_recurrent_reg, DNC_L tokens at a time.
// Per chunk, with G_t = cumulative log decay inside the chunk (inclusive), gamma_t = exp(G_t), S0 = state at chunk start:
//   A_ts = beta_t exp(G_t - G_s) (k_t . k_s)  (s < t),   R = beta * (V - gamma * (K S0))
//   delta = (I + A)^-1 R                       (forward substitution, one lane per state column)
//   O_t  = gamma_t (q_t S0) + sum_{s<=t} exp(G_t - G_s) (q_t . k_s) delta_s
//   S    = gamma_L S0 + sum_t exp(G_L - G_t) k_t delta_t^T
// One threadgroup per (value head, block of DNC_J state columns): columns of S evolve independently.
// Writes the raw core output to O; dn_norm_gate applies the gated RMSNorm (it needs the whole head).
#define DNC_L 16
#define DNC_J 32
// 8 simdgroups; simdgroup sg keeps the 8x8 state tiles of column tile (sg % 4) and row tiles (sg / 4) * 8 .. +8 in
// registers. Products with the state use simdgroup_matrix (float); the triangular solve is per lane.
// dn_chunk with raw (unnormalised) k / q read straight from X as 8x8 tiles: the L2 norms are applied to the products
// instead (k^ = kn k, q^ = qn q), which frees threadgroup memory for longer chunks. X must have >= L rows of finite
// padding past the last token.
template <uint L>
inline void dn_chunk_dev(device const float* X, device const float* B, device const float* A, device float* S,
                         device const float* negA, device const float* dtb, device float* O, constant DnArgs& a,
                         uint tg, uint tid, uint sg, uint lane,
                         threadgroup float* Gr, threadgroup float* Xp, threadgroup float* Qp, threadgroup float* Rm,
                         threadgroup float* Gm, threadgroup float* Bt, threadgroup float* Kn, threadgroup float* Qn) {
  constexpr uint J = DNC_J, D = DN_D, NB = D / J, NT = 256, LB = L / 8;
  uint h = tg / NB, jb = (tg % NB) * J;
  uint kh = h / (a.nv / a.nk), kd = a.nk * D;
  uint jt = sg % 4, ih = sg / 4;
  device float* Sh = S + (ulong)h * D * D + jb + jt * 8;
  simdgroup_float8x8 St[8];
  for (uint b = 0; b < 8; b++) simdgroup_load(St[b], Sh + (ulong)(ih * 64 + b * 8) * D, D);
  float qscale = rsqrt(float(D));
  for (uint c0 = 0; c0 < a.T; c0 += L) {
    uint n = min(L, a.T - c0);
    device const float* Kr = X + (ulong)c0 * a.C + kd + kh * D;   // row t: Kr + t * C
    device const float* Qr = X + (ulong)c0 * a.C + kh * D;
    for (uint rr = sg; rr < 2 * L; rr += NT / 32) {
      uint t = rr % L;
      bool isq = rr >= L;
      float inv = 0;
      if (t < n) {
        float4 x = *(device const float4*)((isq ? Qr : Kr) + (ulong)t * a.C + lane * 4);
        inv = rsqrt(simd_sum(dot(x, x)) + 1e-6f) * (isq ? qscale : 1.0f);
      }
      if (lane == 0) (isq ? Qn : Kn)[t] = inv;
    }
    if (tid < L) {
      float beta = 0, lg = 0;
      if (tid < n) {
        uint t = c0 + tid;
        beta = sigm(B[t * a.nv + h]);
        float av = A[t * a.nv + h] + dtb[h];
        float sp = av > 20.0f ? av : log(1.0f + exp(av));
        lg = negA[h] * sp;
      }
      Bt[tid] = beta;
      Gm[tid] = lg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
      for (uint t = 1; t < L; t++) Gm[t] += Gm[t - 1];
    for (uint q = sg; q < 2 * LB * LB; q += NT / 32) {  // raw Gram tiles: K K^T, Q K^T
      uint m = q / (LB * LB), ti = (q % (LB * LB)) / LB, si = q % LB;
      device const float* Lm = m ? Qr : Kr;
      simdgroup_float8x8 acc(0), x, y;
      for (uint ib = 0; ib < D / 8; ib++) {
        simdgroup_load(x, Lm + (ulong)ti * 8 * a.C + ib * 8, a.C);
        simdgroup_load(y, Kr + (ulong)si * 8 * a.C + ib * 8, a.C, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, x, y, acc);
      }
      simdgroup_store(acc, Gr + m * L * L + ti * 8 * L + si * 8, L);
    }
    for (uint tb = 0; tb < LB; tb++) {  // raw partial K S0, Q S0 over this simdgroup's 64 state rows
      simdgroup_float8x8 ax(0), aq(0), x;
      for (uint b = 0; b < 8; b++) {
        uint ib = ih * 8 + b;
        simdgroup_load(x, Kr + (ulong)tb * 8 * a.C + ib * 8, a.C);
        simdgroup_multiply_accumulate(ax, x, St[b], ax);
        simdgroup_load(x, Qr + (ulong)tb * 8 * a.C + ib * 8, a.C);
        simdgroup_multiply_accumulate(aq, x, St[b], aq);
      }
      simdgroup_store(ax, Xp + ih * L * J + tb * 8 * J + jt * 8, J);
      simdgroup_store(aq, Qp + ih * L * J + tb * 8 * J + jt * 8, J);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < L * L; e += NT) {  // A and P in place of the Gram matrices
      uint t = e / L, s2 = e % L;
      float dg = exp(Gm[t] - Gm[s2 <= t ? s2 : t]);
      Gr[e] = s2 < t ? Bt[t] * dg * Kn[t] * Kn[s2] * Gr[e] : 0.0f;
      Gr[L * L + e] = s2 <= t ? dg * Qn[t] * Kn[s2] * Gr[L * L + e] : 0.0f;
    }
    for (uint e = tid; e < L * J; e += NT) {
      uint t = e / J, jj = e % J;
      float v = t < n ? X[(ulong)(c0 + t) * a.C + 2 * kd + h * D + jb + jj] : 0.0f;
      float gt = exp(Gm[t]);
      Rm[e] = Bt[t] * (v - gt * Kn[t] * (Xp[e] + Xp[L * J + e]));
      Qp[e] = gt * Qn[t] * (Qp[e] + Qp[L * J + e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {  // delta = (I + A)^-1 R, in place; lane = column
      float d[L];
      for (uint t = 0; t < L; t++) {
        float acc = Rm[t * J + lane];
        for (uint s2 = 0; s2 < t; s2++) acc -= Gr[t * L + s2] * d[s2];
        d[t] = acc;
        Rm[t * J + lane] = acc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gL = Gm[L - 1];
    for (uint e = tid; e < L * J; e += NT) {  // outputs; Xp <- kn_t exp(G_L - G_t) delta_t for the state update
      uint t = e / J, jj = e % J;
      float o = Qp[e];
      for (uint s2 = 0; s2 <= t; s2++) o += Gr[L * L + t * L + s2] * Rm[s2 * J + jj];
      if (t < n) O[(ulong)(c0 + t) * a.vd + h * D + jb + jj] = o;
      Xp[e] = Kn[t] * exp(gL - Gm[t]) * Rm[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float egL = exp(gL);
    for (uint b = 0; b < 8; b++) {  // S = gamma_L S + K^T (scaled delta)
      uint ib = ih * 8 + b;
      St[b].thread_elements()[0] *= egL;
      St[b].thread_elements()[1] *= egL;
      simdgroup_float8x8 kt, r;
      for (uint tb = 0; tb < LB; tb++) {
        simdgroup_load(kt, Kr + (ulong)tb * 8 * a.C + ib * 8, a.C, ulong2(0, 0), true);
        simdgroup_load(r, Xp + tb * 8 * J + jt * 8, J);
        simdgroup_multiply_accumulate(St[b], kt, r, St[b]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint b = 0; b < 8; b++) simdgroup_store(St[b], Sh + (ulong)(ih * 64 + b * 8) * D, D);
}

#define DN_CHUNK_DEV(name, L) \
kernel void name(device const float* X [[buffer(0)]], device const float* B [[buffer(2)]], \
                 device const float* A [[buffer(3)]], device float* S [[buffer(4)]], \
                 device const float* negA [[buffer(5)]], device const float* dtb [[buffer(6)]], \
                 device float* O [[buffer(8)]], constant DnArgs& a [[buffer(9)]], \
                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float Gr[2 * L * L], Xp[2 * L * DNC_J], Qp[2 * L * DNC_J], Rm[L * DNC_J]; \
  threadgroup float Gm[L], Bt[L], Kn[L], Qn[L]; \
  dn_chunk_dev<L>(X, B, A, S, negA, dtb, O, a, tg, tid, sg, lane, Gr, Xp, Qp, Rm, Gm, Bt, Kn, Qn); }
DN_CHUNK_DEV(dn_chunk16, 16)

// O = nw * rmsnorm(O) * sigmoid(Z) per (token, head) row of DN_D; one simdgroup per row
kernel void dn_norm_gate(device float* O [[buffer(0)]], device const float* Z [[buffer(1)]],
                         device const float* nw [[buffer(2)]], constant DnArgs& a [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device float4* o4 = (device float4*)(O + (ulong)row * DN_D);
  device const float4* z4 = (device const float4*)(Z + (ulong)row * DN_D);
  float4 o = o4[lane];
  float inv = rsqrt(simd_sum(dot(o, o)) / DN_D + a.eps);
  float4 z = z4[lane], w = ((device const float4*)nw)[lane];
  o4[lane] = w * (o * inv) / (1.0f + exp(-z));
}

// one threadgroup per value head, one thread per state column j (no cross-thread reduction in the recurrence)
kernel void dn_recurrent(device const float* X [[buffer(0)]], device const float* Z [[buffer(1)]],
                         device const float* B [[buffer(2)]], device const float* A [[buffer(3)]],
                         device float* S [[buffer(4)]], device const float* negA [[buffer(5)]],
                         device const float* dtb [[buffer(6)]], device const float* nw [[buffer(7)]],
                         device float* O [[buffer(8)]], constant DnArgs& a [[buffer(9)]],
                         uint h [[threadgroup_position_in_grid]], uint j [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[256], ks[256], part[32];
  uint kh = h / (a.nv / a.nk), kd = a.nk * a.dk;
  device float* Sh = S + (ulong)h * a.dk * a.dv;
  uint nsg = (a.dv + 31) / 32;
  for (uint t = 0; t < a.T; t++) {
    device const float* row = X + (ulong)t * a.C;
    for (uint i = j; i < a.dk; i += a.dv) { qs[i] = row[kh * a.dk + i]; ks[i] = row[kd + kh * a.dk + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta = sigm(B[t * a.nv + h]);
    float av = A[t * a.nv + h] + dtb[h];
    float sp = av > 20.0f ? av : log(1.0f + exp(av));
    float g = exp(negA[h] * sp);
    float o = 0;
    if (j < a.dv) {
      float v = row[2 * kd + h * a.dv + j];
      float kv = 0;
      for (uint i = 0; i < a.dk; i++) { float s = Sh[i * a.dv + j] * g; Sh[i * a.dv + j] = s; kv += s * ks[i]; }
      float delta = (v - kv) * beta;
      for (uint i = 0; i < a.dk; i++) { float s = Sh[i * a.dv + j] + ks[i] * delta; Sh[i * a.dv + j] = s; o += s * qs[i]; }
    }
    float ss = simd_sum(o * o);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
    for (uint q = 0; q < nsg; q++) tot += part[q];
    if (j < a.dv) {
      float inv = rsqrt(tot / a.dv + a.eps);
      float z = Z[(ulong)t * a.vd + h * a.dv + j];
      O[(ulong)t * a.vd + h * a.dv + j] = nw[j] * (o * inv) * sigm(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------- attention
struct AttnArgs { uint T; uint pos0; uint nh; uint nkv; uint hd; uint rot; float theta; float eps;
                  uint ih; uint id; uint G; uint gbudget; uint maxsel; uint ms1; uint ms2; };

// RoPE over x[0, rot) in rotate-half pairs (i, i + rot/2). Positions are (T, H, W) rope positions (RP: 3 uints per
// cache position); interleaved M-RoPE takes frequency j's position from H if j % 3 == 1 && j < 3*ms1, from W if
// j % 3 == 2 && j < 3*ms2, else from T. Text tokens have T == H == W (plain RoPE).
inline void rope_tg(threadgroup float* x, uint rot, device const uint* p3, uint ms1, uint ms2, float theta, uint tid,
                    uint nthr) {
  uint h = rot / 2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float a = 0, b = 0, cs = 0, sn = 0;
  bool act = tid < h;
  if (act) {
    uint c = (tid % 3 == 1 && tid < 3 * ms1) ? 1 : (tid % 3 == 2 && tid < 3 * ms2) ? 2 : 0;
    float pos = float(p3[c]);
    // precise trig: angles reach ~1e5 rad at long context, where fast-math range reduction breaks down
    float inv = precise::divide(1.0f, precise::pow(theta, (2.0f * tid) / rot));
    float f = pos * inv;
    cs = precise::cos(f); sn = precise::sin(f);
    a = x[tid]; b = x[tid + h];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (act) { x[tid] = a * cs - b * sn; x[tid + h] = b * cs + a * sn; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float tg_sum(float v, threadgroup float* part, uint sg, uint lane, uint nthr) {
  v = simd_sum(v);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (uint q = 0; q < (nthr + 31) / 32; q++) t += part[q];
  return t;
}

// per (t, head): q heads [0,nh): norm+rope -> Q, gate -> G;  kv heads [nh, nh+nkv): norm+rope K, append K/V (half)
kernel void attn_prep(device const float* QG [[buffer(0)]], device const float* Kin [[buffer(1)]],
                      device const float* Vin [[buffer(2)]], device float* Q [[buffer(3)]], device float* Gt [[buffer(4)]],
                      device half* Kc [[buffer(5)]], device half* Vc [[buffer(6)]],
                      device const float* qn [[buffer(7)]], device const float* kn [[buffer(8)]],
                      constant AttnArgs& a [[buffer(9)]], device const uint* RP [[buffer(10)]],
                      uint g [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint nthr [[threads_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float x[512], part[32];
  uint nhh = a.nh + a.nkv;
  uint t = g / nhh, h = g % nhh, hd = a.hd;
  device const uint* pos = RP + (ulong)(a.pos0 + t) * 3;
  bool isq = h < a.nh;
  device const float* src = isq ? QG + ((ulong)t * a.nh + h) * 2 * hd : Kin + ((ulong)t * a.nkv + (h - a.nh)) * hd;
  float ss = 0;
  for (uint i = tid; i < hd; i += nthr) { float v = src[i]; x[i] = v; ss += v * v; }
  float tot = tg_sum(ss, part, sg, lane, nthr);
  float inv = rsqrt(tot / hd + a.eps);
  device const float* w = isq ? qn : kn;
  for (uint i = tid; i < hd; i += nthr) x[i] = x[i] * inv * w[i];
  rope_tg(x, a.rot, pos, a.ms1, a.ms2, a.theta, tid, nthr);
  if (isq) {
    for (uint i = tid; i < hd; i += nthr) {
      Q[((ulong)t * a.nh + h) * hd + i] = x[i];
      Gt[((ulong)t * a.nh + h) * hd + i] = src[hd + i];
    }
  } else {
    uint kvh = h - a.nh;
    ulong o = ((ulong)(a.pos0 + t) * a.nkv + kvh) * hd;
    for (uint i = tid; i < hd; i += nthr) {
      Kc[o + i] = half(x[i]);
      Vc[o + i] = half(Vin[((ulong)t * a.nkv + kvh) * hd + i]);
    }
  }
}

// indexer: per (t, h in [0, ih]): h < ih -> q norm+rope into IQ; h == ih -> raw key appended to IK[pos]
kernel void idx_prep(device const float* QK [[buffer(0)]], device float* IQ [[buffer(1)]], device float* IK [[buffer(2)]],
                     device const float* qn [[buffer(3)]], constant AttnArgs& a [[buffer(4)]],
                     device const uint* RP [[buffer(5)]], uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float x[512], part[32];
  uint t = g / (a.ih + 1), h = g % (a.ih + 1), id = a.id;
  device const float* src = QK + (ulong)t * (a.ih + 1) * id + h * id;
  if (h == a.ih) {
    for (uint i = tid; i < id; i += nthr) IK[(ulong)(a.pos0 + t) * id + i] = src[i];
    return;
  }
  float ss = 0;
  for (uint i = tid; i < id; i += nthr) { float v = src[i]; x[i] = v; ss += v * v; }
  float tot = tg_sum(ss, part, sg, lane, nthr);
  float inv = rsqrt(tot / id + a.eps);
  for (uint i = tid; i < id; i += nthr) x[i] = x[i] * inv * qn[i];
  rope_tg(x, a.rot, RP + (ulong)(a.pos0 + t) * 3, a.ms1, a.ms2, a.theta, tid, nthr);
  for (uint i = tid; i < id; i += nthr) IQ[((ulong)t * a.ih + h) * id + i] = x[i];
}

// compress groups [g0, g0+n): mean of G raw keys -> norm -> rope at the rope position of the group's first token
kernel void idx_compress(device const float* IK [[buffer(0)]], device float* KC [[buffer(1)]],
                         device const float* kn [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                         constant uint& g0 [[buffer(4)]], device const uint* RP [[buffer(5)]],
                         uint gi [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint nthr [[threads_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float x[512], part[32];
  uint g = g0 + gi, id = a.id;
  float ss = 0;
  for (uint i = tid; i < id; i += nthr) {
    float s = 0;
    for (uint j = 0; j < a.G; j++) s += IK[(ulong)(g * a.G + j) * id + i];
    s /= a.G;
    x[i] = s;
    ss += s * s;
  }
  float tot = tg_sum(ss, part, sg, lane, nthr);
  float inv = rsqrt(tot / id + a.eps);
  for (uint i = tid; i < id; i += nthr) x[i] = x[i] * inv * kn[i];
  rope_tg(x, a.rot, RP + (ulong)(g * a.G) * 3, a.ms1, a.ms2, a.theta, tid, nthr);
  for (uint i = tid; i < id; i += nthr) KC[(ulong)g * id + i] = x[i];
}

// QSA selection for query t (one threadgroup per query, 1024 threads). Writes SEL[t][0:count] (sorted token
// indices) and CNT[t] (0xFFFFFFFF = dense: attend to all tokens <= pos). Top-gbudget groups by
// sum_h relu(q_h . kc_g); ties broken toward lower group index.
// QSA scores, parallel over (group block, query): SC[t][g] = sum_h relu(q_h . kc_g)  for complete groups g < cg(t).
// One thread per group; the query heads live in threadgroup memory.
kernel void qsa_score(device const float* IQ [[buffer(0)]], device const float* KC [[buffer(1)]],
                      device float* SC [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                      constant uint& scstride [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 q4[4 * 32];  // ih <= 4, id = 128
  uint t = tg.y, p = a.pos0 + t, cg = (p + 1) / a.G;
  if (cg <= a.gbudget) return;  // dense attention for this query
  uint nq4 = a.ih * a.id / 4;
  device const float4* qs = (device const float4*)(IQ + (ulong)t * a.ih * a.id);
  for (uint i = tid; i < nq4; i += 256) q4[i] = qs[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint g = tg.x * 256 + tid;
  if (g >= cg) return;
  device const float4* k4 = (device const float4*)(KC + (ulong)g * a.id);
  uint n4 = a.id / 4;
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (uint i = 0; i < n4; i++) {
    float4 k = k4[i];
    d0 += dot(q4[i], k);
    if (a.ih > 1) d1 += dot(q4[n4 + i], k);
    if (a.ih > 2) d2 += dot(q4[2 * n4 + i], k);
    if (a.ih > 3) d3 += dot(q4[3 * n4 + i], k);
  }
  SC[(ulong)t * scstride + g] = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
}

// top-gbudget groups per query (ties -> lower index) from precomputed scores: 4-pass radix select of the k-th
// largest key (non-negative floats order like their bit patterns), then an index-ordered compaction.
// exclusive prefix sum over the threadgroup (nthr <= 1024, multiple of 32); returns (prefix, total)
inline uint2 tg_exclusive_scan(uint v, threadgroup uint* part, uint sg, uint lane, uint nsg) {
  uint pre = simd_prefix_exclusive_sum(v);
  if (lane == 31) part[sg] = pre + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint x = lane < nsg ? part[lane] : 0;
    uint px = simd_prefix_exclusive_sum(x);
    if (lane < nsg) part[lane] = px;
    if (lane == 31) part[32] = px + x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 r = uint2(pre + part[sg], part[32]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// top-gbudget groups per query (ties -> lower index) from precomputed scores: 4-pass radix select of the k-th
// largest key (non-negative floats order like their bit patterns), then an index-ordered compaction.
kernel void qsa_select(device const float* IQ [[buffer(0)]], device const float* KC [[buffer(1)]],
                       device float* SC [[buffer(2)]], device uint* SEL [[buffer(3)]], device uint* CNT [[buffer(4)]],
                       constant AttnArgs& a [[buffer(5)]], constant uint& scstride [[buffer(6)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint part[33];
  threadgroup uint shared_u[4];
  threadgroup atomic_uint hist[256];
  uint p = a.pos0 + t, cg = (p + 1) / a.G;
  if (cg <= a.gbudget) { if (tid == 0) CNT[t] = 0xFFFFFFFFu; return; }
  uint nsg = nthr / 32;
  device float* sc = SC + (ulong)t * scstride;
  uint k = a.gbudget;
  uint prefix = 0, hmask = 0, krem = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = tid; g < cg; g += nthr) {
      uint kk = as_type<uint>(sc[g]);
      if ((kk & hmask) == prefix) atomic_fetch_add_explicit(&hist[(kk >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // suffix counts over bins 255..0 via a scan on reversed bins (threads 0..255): find the bin holding rank krem
    uint c = tid < 256 ? atomic_load_explicit(&hist[255 - tid], memory_order_relaxed) : 0;
    uint2 sc2 = tg_exclusive_scan(c, part, sg, lane, nsg);  // sc2.x = count in bins above (255 - tid)
    if (tid < 256 && sc2.x < krem && sc2.x + c >= krem) { shared_u[1] = 255 - tid; shared_u[2] = krem - sc2.x; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= shared_u[1] << shift;
    hmask |= 255u << shift;
    krem = shared_u[2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint thr = prefix;  // value of the k-th largest key
  // contiguous chunk per thread: count (> thr) and (== thr), then exclusive scans
  uint chunk = (cg + nthr - 1) / nthr, b0 = min(cg, tid * chunk), b1 = min(cg, b0 + chunk);
  uint ngt = 0, neq = 0;
  for (uint g = b0; g < b1; g++) { uint kk = as_type<uint>(sc[g]); ngt += kk > thr; neq += kk == thr; }
  uint2 gt = tg_exclusive_scan(ngt, part, sg, lane, nsg);
  uint2 eq = tg_exclusive_scan(neq, part, sg, lane, nsg);
  uint need_eq = k - gt.y;
  // selected groups in index order: rank = #selected before my chunk
  uint rank = gt.x + min(eq.x, need_eq);
  uint eq_seen = eq.x;
  device uint* sel = SEL + (ulong)t * a.maxsel;
  for (uint g = b0; g < b1; g++) {
    uint kk = as_type<uint>(sc[g]);
    bool take = kk > thr || (kk == thr && eq_seen < need_eq);
    if (kk == thr) eq_seen++;
    if (take) { for (uint j = 0; j < a.G; j++) sel[rank * a.G + j] = g * a.G + j; rank++; }
  }
  if (tid == 0) {
    uint n = k * a.G;
    for (uint i = cg * a.G; i <= p; i++) sel[n++] = i;
    CNT[t] = n;
  }
}

// Flash-decoding split count of one query row, from its own key count only (sdiv = {keys per split, max splits}),
// so a position is reduced in the same order whether it is decoded alone or inside a multi-token verify chunk.
// The dispatch's S is an upper bound; splits >= the row's count do nothing. sdiv.x == 0: use S (forced).
static inline uint split_count(uint n, uint S, uint2 sdiv, uint maxsel) {
  if (sdiv.x == 0) return S;
  return clamp(min(n, maxsel) / sdiv.x, 1u, min(S, sdiv.y));
}

// attention for (t, head, split): one threadgroup of 8 simdgroups; each simdgroup runs an online softmax over a
// strided subset of the split's selected tokens (lane owns hd/32 dims); partial states merged in threadgroup memory.
// S == 1: writes the gated output. S > 1 (decode, flash-decoding): writes (M, L, acc[hd]) partials for attn_combine,
// so a single query's 2k selected keys are spread over nh*S threadgroups instead of nh.
kernel void attn_fwd(device const float* Q [[buffer(0)]], device const half* Kc [[buffer(1)]],
                     device const half* Vc [[buffer(2)]], device const uint* SEL [[buffer(3)]],
                     device const uint* CNT [[buffer(4)]], device const float* Gt [[buffer(5)]],
                     device float* O [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                     device float* PART [[buffer(8)]], constant uint& S [[buffer(9)]],
                     constant uint2& sdiv [[buffer(10)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float ms[8], ls[8];
  threadgroup float accs[8 * 256];  // hd <= 256 (host-checked); 8 KB keeps several threadgroups resident per core
  uint g = tg.x, sp = tg.y;
  uint t = g / a.nh, h = g % a.nh, hd = a.hd, dpl = hd / 32;
  uint kvh = h / (a.nh / a.nkv);
  uint p = a.pos0 + t;
  uint cnt = CNT[t];
  bool dense = cnt == 0xFFFFFFFFu;
  uint n = dense ? p + 1 : cnt;
  uint Sr = split_count(n, S, sdiv, a.maxsel);
  if (sp >= Sr) return;
  uint chunk = (n + Sr - 1) / Sr, j0 = sp * chunk, j1 = min(n, j0 + chunk);
  device const uint* sel = SEL + (ulong)t * a.maxsel;
  float q[16], acc[16];
  device const float* qp = Q + ((ulong)t * a.nh + h) * hd;
  float scale = rsqrt(float(hd));
  for (uint d = 0; d < dpl; d++) { q[d] = qp[lane * dpl + d] * scale; acc[d] = 0; }
  float m = -INFINITY, l = 0;
  for (uint j = j0 + sg; j < j1; j += 8) {
    uint idx = dense ? j : sel[j];
    ulong base = ((ulong)idx * a.nkv + kvh) * hd + lane * dpl;
    float s = 0;
    for (uint d = 0; d < dpl; d++) s += q[d] * float(Kc[base + d]);
    s = simd_sum(s);
    float mn = max(m, s);
    float corr = exp(m - mn), pw = exp(s - mn);
    l = l * corr + pw;
    for (uint d = 0; d < dpl; d++) acc[d] = acc[d] * corr + pw * float(Vc[base + d]);
    m = mn;
  }
  if (lane == 0) { ms[sg] = m; ls[sg] = l; }
  for (uint d = 0; d < dpl; d++) accs[sg * hd + lane * dpl + d] = acc[d];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = -INFINITY;
  for (uint s = 0; s < 8; s++) if (ls[s] > 0) M = max(M, ms[s]);
  float L = 0;
  for (uint s = 0; s < 8; s++) if (ls[s] > 0) L += ls[s] * exp(ms[s] - M);
  if (Sr == 1) {
    for (uint i = tid; i < hd; i += 256) {
      float v = 0;
      for (uint s = 0; s < 8; s++) if (ls[s] > 0) v += accs[s * hd + i] * exp(ms[s] - M);
      ulong o = ((ulong)t * a.nh + h) * hd + i;
      O[o] = v / L * sigm(Gt[o]);
    }
  } else {
    device float* pp = PART + ((ulong)g * S + sp) * (hd + 2);
    if (tid == 0) { pp[0] = M; pp[1] = L; }
    for (uint i = tid; i < hd; i += 256) {
      float v = 0;
      for (uint s = 0; s < 8; s++) if (ls[s] > 0) v += accs[s * hd + i] * exp(ms[s] - M);
      pp[2 + i] = v;  // unnormalised, relative to M
    }
  }
}

// GQA-shared attention: one threadgroup per (t, kv head, split); simdgroup i is query head kvh*qpk + i (qpk <= 8).
// K/V tiles of 16 selected tokens are loaded once into threadgroup memory and reused by all qpk heads.
#define AT_KT 16
#define AT_HD 256
kernel void attn_gqa(device const float* Q [[buffer(0)]], device const half* Kc [[buffer(1)]],
                     device const half* Vc [[buffer(2)]], device const uint* SEL [[buffer(3)]],
                     device const uint* CNT [[buffer(4)]], device const float* Gt [[buffer(5)]],
                     device float* O [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                     device float* PART [[buffer(8)]], constant uint& S [[buffer(9)]],
                     constant uint2& sdiv [[buffer(10)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half4 kt[AT_KT * AT_HD / 4], vt[AT_KT * AT_HD / 4];
  uint qpk = a.nh / a.nkv, hd = a.hd, h4 = hd / 4;
  uint t = tg.x / a.nkv, kvh = tg.x % a.nkv, sp = tg.y;
  uint h = kvh * qpk + sg;
  bool act = sg < qpk;
  uint p = a.pos0 + t;
  uint cnt = CNT[t];
  bool dense = cnt == 0xFFFFFFFFu;
  uint n = dense ? p + 1 : cnt;
  uint Sr = split_count(n, S, sdiv, a.maxsel);
  if (sp >= Sr) return;
  uint chunk = (n + Sr - 1) / Sr, j0 = min(n, sp * chunk), j1 = min(n, j0 + chunk);
  device const uint* sel = SEL + (ulong)t * a.maxsel;
  // lane owns dims [lane*dpl, lane*dpl + dpl) as dpl/4 half4 vectors
  uint dpl4 = hd / 128;  // half4 per lane (2 for hd = 256)
  float4 q[2] = {0, 0}, acc[2] = {0, 0};
  float scale = rsqrt(float(hd));
  if (act) {
    device const float4* qp = (device const float4*)(Q + ((ulong)t * a.nh + h) * hd);
    for (uint d = 0; d < dpl4; d++) q[d] = qp[lane * dpl4 + d] * scale;
  }
  float m = -INFINITY, l = 0;
  for (uint jb = j0; jb < j1; jb += AT_KT) {
    uint nt = min((uint)AT_KT, j1 - jb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < nt * h4; i += 256) {
      uint r = i / h4, c = i % h4;
      uint idx = dense ? jb + r : sel[jb + r];
      ulong base = ((ulong)idx * a.nkv + kvh) * h4 + c;
      kt[r * h4 + c] = ((device const half4*)Kc)[base];
      vt[r * h4 + c] = ((device const half4*)Vc)[base];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (act) {
      for (uint r = 0; r < nt; r++) {
        float s = 0;
        for (uint d = 0; d < dpl4; d++) s += dot(q[d], float4(kt[r * h4 + lane * dpl4 + d]));
        s = simd_sum(s);
        float mn = max(m, s);
        float corr = exp(m - mn), pw = exp(s - mn);
        l = l * corr + pw;
        for (uint d = 0; d < dpl4; d++) acc[d] = acc[d] * corr + pw * float4(vt[r * h4 + lane * dpl4 + d]);
        m = mn;
      }
    }
  }
  if (!act) return;
  if (Sr == 1) {
    ulong o = ((ulong)t * a.nh + h) * hd;
    for (uint d = 0; d < dpl4; d++) {
      uint i = (lane * dpl4 + d) * 4;
      float4 gt = float4(Gt[o + i], Gt[o + i + 1], Gt[o + i + 2], Gt[o + i + 3]);
      float4 v = acc[d] / l * (1.0f / (1.0f + exp(-gt)));
      O[o + i] = v.x; O[o + i + 1] = v.y; O[o + i + 2] = v.z; O[o + i + 3] = v.w;
    }
  } else {
    device float* pp = PART + (((ulong)t * a.nh + h) * S + sp) * (hd + 2);
    if (lane == 0) { pp[0] = m; pp[1] = l; }
    for (uint d = 0; d < dpl4; d++) {
      uint i = (lane * dpl4 + d) * 4;
      pp[2 + i] = acc[d].x; pp[3 + i] = acc[d].y; pp[4 + i] = acc[d].z; pp[5 + i] = acc[d].w;
    }
  }
}

// Prefill GQA attention with simdgroup matrices: one threadgroup per (token, kv head) handles its 8 query heads
// together. Keys in blocks of 32: scores Q K^T (8 x 32, float q x half k) and P V (8 x 256) as 8x8 matrix products,
// online softmax per block (one exp per score, no per-key reductions). Requires 8 query heads per kv head, hd = 256.
#define AM_KB 32
#define AM_KS 264  // padded row stride (halfs) of the staged K / V block
kernel void attn_gqa_mma(device const float* Q [[buffer(0)]], device const half* Kc [[buffer(1)]],
                         device const half* Vc [[buffer(2)]], device const uint* SEL [[buffer(3)]],
                         device const uint* CNT [[buffer(4)]], device const float* Gt [[buffer(5)]],
                         device float* O [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint HD = 256, NQ = 8, KB = AM_KB, KS = AM_KS;
  threadgroup float Qs[NQ * HD];        // scaled q of the 8 heads; reused for the final accumulators
  threadgroup half KV[KB * KS];         // K block, then V block
  threadgroup float Sp[2 * NQ * KB];    // partial scores (two halves of the head dim); [0] reused for P
  threadgroup float Dg[64], Lh[NQ];
  uint t = tg / a.nkv, kvh = tg % a.nkv, h4 = HD / 4;
  uint p = a.pos0 + t, cnt = CNT[t];
  bool dense = cnt == 0xFFFFFFFFu;
  uint n = dense ? p + 1 : cnt;
  device const uint* sel = SEL + (ulong)t * a.maxsel;
  float scale = rsqrt(float(HD));
  for (uint i = tid; i < NQ * h4; i += 256) {
    uint hh = i / h4, c = i % h4;
    ((threadgroup float4*)Qs)[i] = ((device const float4*)(Q + ((ulong)t * a.nh + kvh * NQ + hh) * HD))[c] * scale;
  }
  if (tid < 64) Dg[tid] = 0;
  simdgroup_float8x8 acc[4];
  for (uint i = 0; i < 4; i++) acc[i] = simdgroup_float8x8(0);
  float m = -INFINITY, l = 0;  // softmax state of head sg (simdgroup sg, all lanes)
  uint jt = sg % 4, kh = sg / 4;
  for (uint jb = 0; jb < n; jb += KB) {
    uint nt = min(KB, n - jb);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < KB * h4; i += 256) {
      uint r = i / h4, c = i % h4;
      half4 v = 0;
      if (r < nt) {
        uint idx = dense ? jb + r : sel[jb + r];
        v = ((device const half4*)Kc)[((ulong)idx * a.nkv + kvh) * h4 + c];
      }
      *(threadgroup half4*)(KV + r * KS + c * 4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // scores: tile of keys jt*8..+8 over head dims kh*128..+128
      simdgroup_float8x8 sc(0), qt;
      simdgroup_half8x8 kt;
      for (uint d = kh * 128; d < kh * 128 + 128; d += 8) {
        simdgroup_load(qt, Qs + d, HD);
        simdgroup_load(kt, KV + jt * 8 * KS + d, KS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sc, qt, kt, sc);
      }
      simdgroup_store(sc, Sp + kh * NQ * KB + jt * 8, KB);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // online softmax for head sg (lane = key), P into Sp[0]; meanwhile stage the V block
      float s = lane < nt ? Sp[sg * KB + lane] + Sp[NQ * KB + sg * KB + lane] : -INFINITY;
      float mn = max(m, simd_max(s));
      float corr = exp(m - mn), pw = exp(s - mn);
      l = l * corr + simd_sum(pw);
      m = mn;
      Sp[sg * KB + lane] = pw;
      if (lane == 0) Dg[sg * 9] = corr;
    }
    for (uint i = tid; i < KB * h4; i += 256) {
      uint r = i / h4, c = i % h4;
      half4 v = 0;
      if (r < nt) {
        uint idx = dense ? jb + r : sel[jb + r];
        v = ((device const half4*)Vc)[((ulong)idx * a.nkv + kvh) * h4 + c];
      }
      *(threadgroup half4*)(KV + r * KS + c * 4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // acc = diag(corr) acc + P V for head dims sg*32..+32
      simdgroup_float8x8 dg, pt;
      simdgroup_half8x8 vt;
      simdgroup_load(dg, Dg, 8);
      for (uint i = 0; i < 4; i++) simdgroup_multiply(acc[i], dg, acc[i]);
      for (uint kk = 0; kk < KB / 8; kk++) {
        simdgroup_load(pt, Sp + kk * 8, KB);
        for (uint i = 0; i < 4; i++) {
          simdgroup_load(vt, KV + kk * 8 * KS + sg * 32 + i * 8, KS);
          simdgroup_multiply_accumulate(acc[i], pt, vt, acc[i]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < 4; i++) simdgroup_store(acc[i], Qs + sg * 32 + i * 8, HD);
  if (lane == 0) Lh[sg] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < NQ * HD; i += 256) {
    uint hh = i / HD, d = i % HD;
    ulong o = ((ulong)t * a.nh + kvh * NQ + hh) * HD + d;
    O[o] = Qs[i] / Lh[hh] * (1.0f / (1.0f + exp(-Gt[o])));
  }
}

// merge the S split partials of each (t, head) and apply the output gate
kernel void attn_combine(device const float* PART [[buffer(0)]], device const float* Gt [[buffer(1)]],
                         device float* O [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                         constant uint& S [[buffer(4)]], device const uint* CNT [[buffer(5)]],
                         constant uint2& sdiv [[buffer(6)]],
                         uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  uint hd = a.hd;
  uint t = g / a.nh, cnt = CNT[t];
  uint Sr = split_count(cnt == 0xFFFFFFFFu ? a.pos0 + t + 1 : cnt, S, sdiv, a.maxsel);
  if (Sr == 1) return;  // the attention kernel wrote this row's output directly
  device const float* pp = PART + (ulong)g * S * (hd + 2);
  float M = -INFINITY;
  for (uint s = 0; s < Sr; s++) if (pp[s * (hd + 2) + 1] > 0) M = max(M, pp[s * (hd + 2)]);
  float L = 0;
  for (uint s = 0; s < Sr; s++) {
    float ls = pp[s * (hd + 2) + 1];
    if (ls > 0) L += ls * exp(pp[s * (hd + 2)] - M);
  }
  for (uint i = tid; i < hd; i += 256) {
    float v = 0;
    for (uint s = 0; s < Sr; s++) {
      device const float* q = pp + s * (hd + 2);
      if (q[1] > 0) v += q[2 + i] * exp(q[0] - M);
    }
    ulong o = (ulong)g * hd + i;
    O[o] = v / L * sigm(Gt[o]);
  }
}

// ---------------------------------------------------------------- PLE
// gv[t,s,:] = sigmoid(ssqrt(key_n[t,s].qn[t,s] / sqrt(hs))) * val[t,:]
kernel void ple_gate(device const float* Kn [[buffer(0)]], device const float* Qn [[buffer(1)]],
                     device const float* V [[buffer(2)]], device float* GV [[buffer(3)]],
                     constant uint& hs [[buffer(4)]], constant uint& hc [[buffer(5)]],
                     uint g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  uint t = g / hc;
  ulong o = (ulong)g * hs;
  float d = 0;
  for (uint i = tid; i < hs; i += nthr) d += Kn[o + i] * Qn[o + i];
  float gt = tg_sum(d, part, sg, lane, nthr) / sqrt(float(hs));
  gt = sqrt(max(fabs(gt), 1e-6f)) * sign(gt);
  float s = sigm(gt);
  for (uint i = tid; i < hs; i += nthr) GV[o + i] = s * V[(ulong)t * hs + i];
}
// dilated causal depthwise conv + SiLU, H += GV + conv(GVN); rolling state of P=(K-1)*dil steps
kernel void ple_conv(device const float* GVN [[buffer(0)]], device const float* GV [[buffer(1)]],
                     device float* st [[buffer(2)]], device const float* w [[buffer(3)]], device float* H [[buffer(4)]],
                     constant uint& T [[buffer(5)]], constant uint& W [[buffer(6)]], constant uint& K [[buffer(7)]],
                     constant uint& dil [[buffer(8)]], device float* stck [[buffer(9)]], constant uint& ck [[buffer(10)]],
                     uint c [[thread_position_in_grid]]) {
  if (c >= W) return;
  uint P = (K - 1) * dil;
  for (uint s = ck; s < T && s + 1 < T; s++) {  // checkpoints after steps ck..T-2: last P inputs of [state ; GVN[0..s]]
    for (uint j = 0; j < P; j++) {
      int src = int(s + 1) + int(j) - int(P);
      stck[(ulong)(s - ck) * P * W + j * W + c] = src < 0 ? st[(uint)(src + int(P)) * W + c] : GVN[(ulong)src * W + c];
    }
  }
  for (uint t = 0; t < T; t++) {
    float o = 0;
    for (uint j = 0; j < K; j++) {
      int src = int(t) + int(j * dil) - int(P);
      float x = src < 0 ? st[(uint)(src + int(P)) * W + c] : GVN[(ulong)src * W + c];
      o += w[c * K + j] * x;
    }
    H[(ulong)t * W + c] += GV[(ulong)t * W + c] + silu(o);
  }
  // new state = last P inputs of [state ; GVN]
  float tmp[16];
  for (uint j = 0; j < P; j++) {
    int src = int(T) + int(j) - int(P);
    tmp[j] = src < 0 ? st[(uint)(src + int(P)) * W + c] : GVN[(ulong)src * W + c];
  }
  for (uint j = 0; j < P; j++) st[j * W + c] = tmp[j];
}

// ---------------------------------------------------------------- BF16 -> block FP8 re-quantisation
inline uchar f32_to_e4m3(float x) {
  // exact RNE float -> e4m3fn via integer ops (immune to fast-math)
  uint u = as_type<uint>(x);
  uchar sign = uchar((u >> 24) & 0x80);
  float a = as_type<float>(u & 0x7FFFFFFFu);
  if (a >= 448.0f) return sign | 0x7E;
  if (a < 1.0f / 1024.0f) return sign;
  int E = int((as_type<uint>(a) >> 23) & 0xFF) - 127;
  if (E < -6) {  // subnormal: m = rne(a * 512)  (exact scaling by power of two)
    float v = a * 512.0f;
    return sign | uchar(int(rint(v)));
  }
  uint mant = as_type<uint>(a) & 0x7FFFFFu;   // 23-bit mantissa, keep top 3 with RNE
  uint keep = mant >> 20, rest = mant & 0xFFFFFu;
  if (rest > 0x80000u || (rest == 0x80000u && (keep & 1u))) keep++;
  if (keep == 8u) { keep = 0; E++; }
  int code = min(((E + 7) << 3) | int(keep), 0x7E);
  return sign | uchar(code);
}
kernel void quant_fp8_block(device const ushort* Wb [[buffer(0)]], device uchar* Q [[buffer(1)]],
                            device float* S [[buffer(2)]], constant uint& rows [[buffer(3)]],
                            constant uint& cols [[buffer(4)]], uint2 b [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[256];
  uint r0 = b.y * 128, c0 = b.x * 128;
  uint scols = (cols + 127) / 128;
  float amax = 0;
  for (uint e = tid; e < 128 * 128; e += 256) {
    uint r = r0 + e / 128, c = c0 + e % 128;
    if (r < rows && c < cols) amax = max(amax, fabs(bf16f(Wb[(ulong)r * cols + c])));
  }
  red[tid] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] = max(red[tid], red[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float sc = red[0] > 0 ? precise::divide(red[0], 448.0f) : 1.0f;
  if (tid == 0) S[b.y * scols + b.x] = sc;
  float inv = precise::divide(1.0f, sc);
  for (uint e = tid; e < 128 * 128; e += 256) {
    uint r = r0 + e / 128, c = c0 + e % 128;
    if (r < rows && c < cols) Q[(ulong)r * cols + c] = f32_to_e4m3(bf16f(Wb[(ulong)r * cols + c]) * inv);
  }
}


// image rows: H[row, s, :] = OV[k, :] for every stream s (vision features replace the token embedding)
kernel void embed_override(device float* H [[buffer(0)]], device const float* OV [[buffer(1)]],
                           device const uint* ROWS [[buffer(2)]], constant uint& hs [[buffer(3)]],
                           constant uint& hc [[buffer(4)]], constant uint& n [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  uint c = i % hs, s = (i / hs) % hc, k = i / (hs * hc);
  H[((ulong)ROWS[k] * hc + s) * hs + c] = OV[(ulong)k * hs + c];
}

// ------------------------------------------------------------------------------------------------ vision tower
struct VisArgs { uint N; uint Np; uint nh; uint hd; float theta; float scale; };

inline float gelu_tanh_f(float x) {
  return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
inline float erf_f(float x) {  // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7)
  float s = sign(x), a = fabs(x), t = 1.0f / (1.0f + 0.3275911f * a);
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) *
                       t * precise::exp(-a * a);
  return s * y;
}

// LayerNorm (with bias) of one row per threadgroup
kernel void vis_layernorm(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]],
                          device const float* B [[buffer(2)]], device float* Y [[buffer(3)]],
                          constant uint& cols [[buffer(4)]], constant float& eps [[buffer(5)]],
                          uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint nthr [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[32];
  device const float* x = X + (ulong)r * cols;
  float s = 0;
  for (uint i = tid; i < cols; i += nthr) s += x[i];
  float mean = tg_sum(s, part, sg, lane, nthr) / cols;
  float v = 0;
  for (uint i = tid; i < cols; i += nthr) { float d = x[i] - mean; v += d * d; }
  float inv = rsqrt(tg_sum(v, part, sg, lane, nthr) / cols + eps);
  for (uint i = tid; i < cols; i += nthr) Y[(ulong)r * cols + i] = (x[i] - mean) * inv * W[i] + B[i];
}
// Y = act(Y + b): act 0 none, 1 gelu (tanh), 2 gelu (erf)
kernel void vis_bias_act(device float* Y [[buffer(0)]], device const float* b [[buffer(1)]],
                         constant uint& cols [[buffer(2)]], constant uint& n [[buffer(3)]],
                         constant uint& act [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  float v = Y[i] + b[i % cols];
  if (act == 1) v = gelu_tanh_f(v);
  else if (act == 2) v = 0.5f * v * (1.0f + erf_f(v * 0.7071067811865476f));
  Y[i] = v;
}
// X += Y + b (residual)
kernel void vis_bias_residual(device float* X [[buffer(0)]], device const float* Y [[buffer(1)]],
                              device const float* b [[buffer(2)]], constant uint& cols [[buffer(3)]],
                              constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i < n) X[i] += Y[i] + b[i % cols];
}
// qkv bias + 2D rotary embedding (rotate-half pairs (j, j + hd/2); frequency j < hd/4 uses the patch row, the rest
// the column) -> Q (pre-scaled), K, V as [Np][nh*hd]. One thread per (patch, head, j < hd/2).
kernel void vis_qkv_rope(device const float* QKV [[buffer(0)]], device const float* bq [[buffer(1)]],
                         device const uint* RP [[buffer(2)]], device float* Q [[buffer(3)]],
                         device float* K [[buffer(4)]], device float* V [[buffer(5)]],
                         constant VisArgs& a [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  uint hh = a.hd / 2, qq = hh / 2;
  if (i >= a.Np * a.nh * hh) return;
  uint j = i % hh, h = (i / hh) % a.nh, n = i / (hh * a.nh), D = a.nh * a.hd;
  device const float* row = QKV + (ulong)n * 3 * D;
  uint c0 = h * a.hd + j, c1 = c0 + hh;
  float q0 = row[c0] + bq[c0], q1 = row[c1] + bq[c1];
  float k0 = row[D + c0] + bq[D + c0], k1 = row[D + c1] + bq[D + c1];
  float pos = float(j < qq ? RP[2 * n] : RP[2 * n + 1]);
  uint fj = j < qq ? j : j - qq;
  float f = pos * precise::divide(1.0f, precise::pow(a.theta, (2.0f * fj) / float(hh)));
  float cs = precise::cos(f), sn = precise::sin(f);
  ulong o = (ulong)n * D;
  Q[o + c0] = (q0 * cs - q1 * sn) * a.scale;
  Q[o + c1] = (q1 * cs + q0 * sn) * a.scale;
  K[o + c0] = k0 * cs - k1 * sn;
  K[o + c1] = k1 * cs + k0 * sn;
  V[o + c0] = row[2 * D + c0] + bq[2 * D + c0];
  V[o + c1] = row[2 * D + c1] + bq[2 * D + c1];
}
// Bidirectional attention over the N patches of one image, head_dim 72: threadgroup = (32 queries, head), 4
// simdgroups of 8 query rows. Blocks of 32 keys; Q.K^T and P.V as 8x8 matrix products, online softmax per row
// (4 lanes per row). Rows >= N are padding (keys masked, outputs not written).
#define VA_HD 72
#define VA_KS 76
kernel void vis_attn(device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]],
                     device const float* V [[buffer(2)]], device float* O [[buffer(3)]],
                     constant VisArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint HD = VA_HD, KS = VA_KS, KB = 32, NT = HD / 8;
  threadgroup float Ks[KB * KS], Vs[KB * KS], Sp[4 * 8 * KB], Dg[4 * 64], Lr[32];
  threadgroup float* Qs = Ks;  // Q staging (before the key loop) and output staging (after it) share the K tile
  uint qb = tg.x * 32, h = tg.y, D = a.nh * HD;
  for (uint i = tid; i < 32 * HD; i += 128) {
    uint r = i / HD, c = i % HD;
    Qs[r * KS + c] = Q[(ulong)(qb + r) * D + h * HD + c];
  }
  for (uint i = tid; i < 4 * 64; i += 128) Dg[i] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 qt[NT], acc[NT];
  for (uint d = 0; d < NT; d++) {
    simdgroup_load(qt[d], Qs + sg * 8 * KS + d * 8, KS);
    acc[d] = simdgroup_float8x8(0);
  }
  float m = -INFINITY, l = 0;  // softmax state of row r (the 4 lanes of a row agree)
  uint r = lane / 4, cq = (lane % 4) * 8;
  threadgroup float* sp = Sp + sg * 8 * KB;
  for (uint jb = 0; jb < a.N; jb += KB) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < KB * HD; i += 128) {
      uint rr = i / HD, c = i % HD;
      ulong o = (ulong)(jb + rr) * D + h * HD + c;
      Ks[rr * KS + c] = K[o];
      Vs[rr * KS + c] = V[o];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jt = 0; jt < KB / 8; jt++) {
      simdgroup_float8x8 sc(0), kt;
      for (uint d = 0; d < NT; d++) {
        simdgroup_load(kt, Ks + jt * 8 * KS + d * 8, KS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sc, qt[d], kt, sc);
      }
      simdgroup_store(sc, sp + jt * 8, KB);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float s[8], mx = -INFINITY;
    for (uint c = 0; c < 8; c++) {
      s[c] = jb + cq + c < a.N ? sp[r * KB + cq + c] : -INFINITY;
      mx = max(mx, s[c]);
    }
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 2));
    float mn = max(m, mx), corr = exp(m - mn), ps = 0;
    for (uint c = 0; c < 8; c++) {
      float pw = exp(s[c] - mn);
      sp[r * KB + cq + c] = pw;
      ps += pw;
    }
    ps += simd_shuffle_xor(ps, 1);
    ps += simd_shuffle_xor(ps, 2);
    l = l * corr + ps;
    m = mn;
    if (lane % 4 == 0) Dg[sg * 64 + r * 9] = corr;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dg, pt, vt;
    simdgroup_load(dg, Dg + sg * 64, 8);
    for (uint i = 0; i < NT; i++) simdgroup_multiply(acc[i], dg, acc[i]);
    for (uint kk = 0; kk < KB / 8; kk++) {
      simdgroup_load(pt, sp + kk * 8, KB);
      for (uint i = 0; i < NT; i++) {
        simdgroup_load(vt, Vs + kk * 8 * KS + i * 8, KS);
        simdgroup_multiply_accumulate(acc[i], pt, vt, acc[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < NT; i++) simdgroup_store(acc[i], Qs + sg * 8 * KS + i * 8, KS);
  if (lane % 4 == 0) Lr[sg * 8 + r] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 32 * HD; i += 128) {
    uint rr = i / HD, c = i % HD;
    if (qb + rr < a.N) O[(ulong)(qb + rr) * D + h * HD + c] = Qs[rr * KS + c] / Lr[rr];
  }
}

#if __METAL_VERSION__ >= 400
// Prefill GEMM on the GPU matrix units (Metal 4 tensor ops, M5 neural accelerators): same Y = X * W^T as gemm_w with
// half inputs staged in threadgroup memory and float accumulation (~2.7x gemm_w). Tile 32 tokens x 64 rows, K step 64,
// 4 simdgroups. Requires K % 8 == 0 (8-byte weight loads).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
kernel void gemm_tc(device const float* X [[buffer(0)]], device const uchar* W [[buffer(1)]],
                    device float* Y [[buffer(2)]], constant GemmArgs& a [[buffer(3)]],
                    device const float* S [[buffer(4)]],
                    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr int BT = 32, BR = 64, BK = 64, NT = 128;
  threadgroup half Xs[BT * BK];
  threadgroup half Ws[BR * BK];
  constexpr auto desc = matmul2d_descriptor(BT, BR, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  using TX = tensor<threadgroup half, extents<int, BK, BT>, tensor_inline>;
  using TW = tensor<threadgroup half, extents<int, BK, BR>, tensor_inline>;
  TX tX(Xs, extents<int, BK, BT>());
  TW tW(Ws, extents<int, BK, BR>());
  auto cT = op.get_destination_cooperative_tensor<TX, TW, float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0;
  uint t0 = tgp.y * BT, r0 = tgp.x * BR;
  for (uint k0 = 0; k0 < a.K; k0 += BK) {
    for (uint e = tid; e < BT * BK / 4; e += NT) {
      uint row = e / (BK / 4), col = (e % (BK / 4)) * 4;
      uint t = t0 + row, k = k0 + col;
      float4 v = (t < a.T && k < a.K) ? *(device const float4*)(X + (ulong)t * a.K + k) : float4(0);
      *(threadgroup half4*)(Xs + row * BK + col) = half4(v);
    }
    for (uint e = tid; e < BR * BK / 8; e += NT) {
      uint row = e / (BK / 8), col = (e % (BK / 8)) * 8;
      uint r = r0 + row, k = k0 + col;
      half4 h0 = 0, h1 = 0;
      if (r < a.R && k < a.K) {
        if (a.isfp8) {
          float s = S[(r / 128) * a.scols + k / 128] * FP8_FIX;
          uint2 w = *(device const uint2*)(W + (ulong)r * a.K + k);
          h0 = half4(fp8x4(w.x) * s);
          h1 = half4(fp8x4(w.y) * s);
        } else {
          device const uint2* wr = (device const uint2*)(W + ((ulong)r * a.K + k) * 2);
          uint2 p = wr[0], q = wr[1];
          h0 = half4(bf16f(p.x & 0xFFFF), bf16f(p.x >> 16), bf16f(p.y & 0xFFFF), bf16f(p.y >> 16));
          h1 = half4(bf16f(q.x & 0xFFFF), bf16f(q.x >> 16), bf16f(q.y & 0xFFFF), bf16f(q.y >> 16));
        }
      }
      *(threadgroup half4*)(Ws + row * BK + col) = h0;
      *(threadgroup half4*)(Ws + row * BK + col + 4) = h1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  tensor<device float, dextents<int, 2>, tensor_inline> tY(Y, dextents<int, 2>(a.R, a.T));
  auto sY = tY.slice(r0, t0);
  cT.store(sY);
}

// Grouped MoE prefill on the tensor units: tokens sorted by expert, one tile = up to 32 consecutive rows of one expert.
// moe_gu_tc: H[row] = silu(gate_e . X[idx[row]]) * (up_e . X[idx[row]])   (grid: inter/64 x tiles)
// moe_dn_tc: D[row - lo] = down_e . H[row]  (rows of one pass)           (grid: hidden/64 x tiles)
// moe_combine: Y[t] += sum_k w[t,k] * D[pos[t,k]]  (fixed slot order: deterministic)
struct MoeTile { uint e; uint r0; uint n; uint pad; };

template <bool GATHER>
inline void moe_load_x(threadgroup half* Xs, device const float* X, device const uint* idx, MoeTile tl, uint k0,
                       uint K, uint tid) {
  constexpr uint BT = 32, BK = 64, NT = 128;
  for (uint e = tid; e < BT * BK / 4; e += NT) {
    uint row = e / (BK / 4), col = (e % (BK / 4)) * 4, k = k0 + col;
    float4 v = 0;
    if (row < tl.n && k < K) {
      ulong src = GATHER ? (ulong)idx[tl.r0 + row] : (ulong)(tl.r0 + row);
      v = *(device const float4*)(X + src * K + k);
    }
    *(threadgroup half4*)(Xs + row * BK + col) = half4(v);
  }
}
inline void moe_load_w(threadgroup half* Ws, device const uchar* W, device const float* S, uint scols, uint r0,
                       uint R, uint k0, uint K, uint tid) {
  constexpr uint BR = 64, BK = 64, NT = 128;
  for (uint e = tid; e < BR * BK / 8; e += NT) {
    uint row = e / (BK / 8), col = (e % (BK / 8)) * 8, r = r0 + row, k = k0 + col;
    half4 h0 = 0, h1 = 0;
    if (r < R && k < K) {
      float s = S[(r / 128) * scols + k / 128] * FP8_FIX;
      uint2 w = *(device const uint2*)(W + (ulong)r * K + k);
      h0 = half4(fp8x4(w.x) * s);
      h1 = half4(fp8x4(w.y) * s);
    }
    *(threadgroup half4*)(Ws + row * BK + col) = h0;
    *(threadgroup half4*)(Ws + row * BK + col + 4) = h1;
  }
}

kernel void moe_gu_tc(device const ExpertPtrs* tab [[buffer(0)]], device const MoeTile* tiles [[buffer(1)]],
                      device const uint* idx [[buffer(2)]], device const float* X [[buffer(3)]],
                      device float* H [[buffer(4)]], constant MoeArgs& a [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr int BT = 32, BR = 64, BK = 64;
  threadgroup half Xs[BT * BK], Gs[BR * BK], Us[BR * BK];
  constexpr auto desc = matmul2d_descriptor(BT, BR, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  using TX = tensor<threadgroup half, extents<int, BK, BT>, tensor_inline>;
  using TW = tensor<threadgroup half, extents<int, BK, BR>, tensor_inline>;
  TX tX(Xs, extents<int, BK, BT>());
  TW tG(Gs, extents<int, BK, BR>()), tU(Us, extents<int, BK, BR>());
  auto cG = op.get_destination_cooperative_tensor<TX, TW, float>();
  auto cU = op.get_destination_cooperative_tensor<TX, TW, float>();
  for (uint16_t i = 0; i < cG.get_capacity(); ++i)
    if (cG.is_valid_element(i)) { cG[i] = 0; cU[i] = 0; }
  MoeTile tl = tiles[tgp.y];
  ExpertPtrs p = tab[tl.e];
  uint r0 = tgp.x * BR, K = a.hidden;
  for (uint k0 = 0; k0 < K; k0 += BK) {
    moe_load_x<true>(Xs, X, idx, tl, k0, K, tid);
    moe_load_w(Gs, p.g, p.gs, a.gscols, r0, a.inter, k0, K, tid);
    moe_load_w(Us, p.u, p.us, a.gscols, r0, a.inter, k0, K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tG, cG);
    op.run(tX, tU, cU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint16_t i = 0; i < cG.get_capacity(); ++i)
    if (cG.is_valid_element(i)) cG[i] = silu(cG[i]) * cU[i];
  tensor<device float, dextents<int, 2>, tensor_inline> tH(H, dextents<int, 2>(a.inter, tl.r0 + tl.n));
  auto sH = tH.slice(r0, tl.r0);
  cG.store(sH);
}

kernel void moe_dn_tc(device const ExpertPtrs* tab [[buffer(0)]], device const MoeTile* tiles [[buffer(1)]],
                      device const float* H [[buffer(2)]], device float* D [[buffer(3)]],
                      constant MoeArgs& a [[buffer(4)]], constant uint& lo [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  constexpr int BT = 32, BR = 64, BK = 64;
  threadgroup half Xs[BT * BK], Ws[BR * BK];
  constexpr auto desc = matmul2d_descriptor(BT, BR, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  using TX = tensor<threadgroup half, extents<int, BK, BT>, tensor_inline>;
  using TW = tensor<threadgroup half, extents<int, BK, BR>, tensor_inline>;
  TX tX(Xs, extents<int, BK, BT>());
  TW tW(Ws, extents<int, BK, BR>());
  auto cT = op.get_destination_cooperative_tensor<TX, TW, float>();
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0;
  MoeTile tl = tiles[tgp.y];
  ExpertPtrs p = tab[tl.e];
  uint r0 = tgp.x * BR, K = a.inter;
  for (uint k0 = 0; k0 < K; k0 += BK) {
    moe_load_x<false>(Xs, H, nullptr, tl, k0, K, tid);
    moe_load_w(Ws, p.d, p.ds, a.dscols, r0, a.hidden, k0, K, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tX, tW, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // D holds rows [lo, ...) of this pass
  tensor<device float, dextents<int, 2>, tensor_inline> tD(D, dextents<int, 2>(a.hidden, tl.r0 - lo + tl.n));
  auto sD = tD.slice(r0, tl.r0 - lo);
  cT.store(sD);
}
#endif
"""#
