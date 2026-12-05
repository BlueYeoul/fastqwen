#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define FQ_CHECK(cond, ...)                                                   \
  do {                                                                        \
    if (!(cond)) {                                                            \
      fprintf(stderr, "fatal: " __VA_ARGS__);                                 \
      fprintf(stderr, "  (%s:%d)\n", __FILE__, __LINE__);                     \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

namespace fq {

// A GPU command buffer failed at run time (typically kIOGPUCommandBufferCallbackErrorOutOfMemory when the system runs
// short of memory). The engine's state is undefined afterwards: Engine::recover() before using it again.
struct GpuError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline float bf16_to_f32(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// FP8 E4M3 (fn variant, bias 7) -> float. Exact for all finite codes.
// Trick used by the SIMD kernels: f16 bits = sign<<15 | (code&0x7F)<<7 gives value * 2^-8 (bias 15 vs 7),
// including subnormals, so the 2^8 is folded into the block scale.
inline float fp8e4m3_to_f32(uint8_t c) {
  uint32_t s = (c & 0x80u) << 24;
  uint32_t e = (c >> 3) & 0xF, m = c & 7;
  float v;
  if (e == 0) v = (float)m * (1.0f / 512.0f);  // 2^-6 * m/8
  else v = std::ldexp(1.0f + m / 8.0f, (int)e - 7);
  uint32_t u;
  memcpy(&u, &v, 4);
  u |= s;
  memcpy(&v, &u, 4);
  return v;
}

// float -> FP8 E4M3 (round-to-nearest-even, saturating at 448).
inline uint8_t f32_to_fp8e4m3(float x) {
  uint8_t sign = std::signbit(x) ? 0x80 : 0;
  float a = std::fabs(x);
  if (!(a == a)) return sign | 0x7E;
  if (a >= 448.0f) return sign | 0x7E;
  if (a < 1.0f / 1024.0f) {  // below half of min subnormal 2^-9
    return sign;
  }
  int e;
  std::frexp(a, &e);  // a = f * 2^e, f in [0.5,1) -> exponent of leading bit is e-1
  int E = e - 1;
  if (E < -6) {  // subnormal: units of 2^-9
    int m = (int)std::nearbyint(a * 512.0f);
    return sign | (uint8_t)m;  // m==8 naturally becomes min normal (exp=1, mant=0)
  }
  int m = (int)std::nearbyint((std::ldexp(a, -E) - 1.0f) * 8.0f);
  if (m == 8) { m = 0; E += 1; }
  int code = ((E + 7) << 3) | m;
  if (code > 0x7E) code = 0x7E;
  return sign | (uint8_t)code;
}

inline uint16_t f32_to_f16_bits(float f) {
  _Float16 h = (_Float16)f;
  uint16_t b;
  memcpy(&b, &h, 2);
  return b;
}
inline float f16_bits_to_f32(uint16_t b) {
  _Float16 h;
  memcpy(&h, &b, 2);
  return (float)h;
}

}  // namespace fq
