// rvc-native: ISA selection.
//   x86-64  : <immintrin.h> (AVX2 + FMA + F16C).  Nothing else is defined here.
//   AArch64 : the subset of the AVX intrinsics that rvc-native uses is implemented with NEON below.  A 256-bit
//             vector is a pair of 128-bit NEON registers; AArch64 has 32 of them, so the 12-accumulator
//             micro-kernel (conv.hpp) keeps all 24 halves in registers.  Every operation maps to the NEON
//             operation with the same IEEE result (fused multiply-add stays fused, round-to-nearest-even
//             conversions stay so), so the arithmetic and its order are the same as on x86.
// Clean-room implementation. No third-party code.
#pragma once

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#define RVCN_X86 1

#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#include <cstdint>
#define RVCN_NEON 1

#define RVCN_SI inline __attribute__((always_inline))

struct __m256 {
  float32x4_t lo, hi;
};
struct __m256d {
  float64x2_t lo, hi;
};
struct __m256i {
  int32x4_t lo, hi;
};
using __m128 = float32x4_t;
using __m128i = uint16x8_t;  // only used to carry 8 half-precision values (or one in lane 0)

// ---- load / store / set ----
RVCN_SI __m256 _mm256_setzero_ps() { return {vdupq_n_f32(0.f), vdupq_n_f32(0.f)}; }
RVCN_SI __m256 _mm256_set1_ps(float v) { return {vdupq_n_f32(v), vdupq_n_f32(v)}; }
RVCN_SI __m256 _mm256_broadcast_ss(const float* p) {
  const float32x4_t v = vld1q_dup_f32(p);
  return {v, v};
}
RVCN_SI __m256 _mm256_loadu_ps(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
RVCN_SI __m256 _mm256_load_ps(const float* p) { return _mm256_loadu_ps(p); }
RVCN_SI void _mm256_storeu_ps(float* p, __m256 v) {
  vst1q_f32(p, v.lo);
  vst1q_f32(p + 4, v.hi);
}
RVCN_SI void _mm256_store_ps(float* p, __m256 v) { _mm256_storeu_ps(p, v); }
RVCN_SI __m128 _mm_load_ps(const float* p) { return vld1q_f32(p); }
RVCN_SI __m128 _mm_set_ss(float v) { return vsetq_lane_f32(v, vdupq_n_f32(0.f), 0); }
RVCN_SI float _mm_cvtss_f32(__m128 v) { return vgetq_lane_f32(v, 0); }

// ---- arithmetic ----
RVCN_SI __m256 _mm256_add_ps(__m256 a, __m256 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
RVCN_SI __m256 _mm256_sub_ps(__m256 a, __m256 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
RVCN_SI __m256 _mm256_mul_ps(__m256 a, __m256 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
RVCN_SI __m256 _mm256_div_ps(__m256 a, __m256 b) { return {vdivq_f32(a.lo, b.lo), vdivq_f32(a.hi, b.hi)}; }
RVCN_SI __m256 _mm256_max_ps(__m256 a, __m256 b) { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
RVCN_SI __m256 _mm256_min_ps(__m256 a, __m256 b) { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }
// a * b + c and c - a * b, fused (one rounding), like FMA3
RVCN_SI __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}
RVCN_SI __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) {
  return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
}
RVCN_SI __m128 _mm_add_ps(__m128 a, __m128 b) { return vaddq_f32(a, b); }
RVCN_SI __m128 _mm_add_ss(__m128 a, __m128 b) {
  return vsetq_lane_f32(vgetq_lane_f32(a, 0) + vgetq_lane_f32(b, 0), a, 0);
}

// ---- rounding / integer ----
#ifndef _MM_FROUND_TO_NEAREST_INT
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_NO_EXC 8
#endif
// Only round-to-nearest-even is used.
RVCN_SI __m256 _mm256_round_ps(__m256 a, int) { return {vrndnq_f32(a.lo), vrndnq_f32(a.hi)}; }
RVCN_SI __m256i _mm256_cvtps_epi32(__m256 a) { return {vcvtnq_s32_f32(a.lo), vcvtnq_s32_f32(a.hi)}; }
RVCN_SI __m256i _mm256_set1_epi32(int v) { return {vdupq_n_s32(v), vdupq_n_s32(v)}; }
RVCN_SI __m256i _mm256_setr_epi32(int a, int b, int c, int d, int e, int f, int g, int h) {
  const int32_t l[4] = {a, b, c, d}, u[4] = {e, f, g, h};
  return {vld1q_s32(l), vld1q_s32(u)};
}
RVCN_SI __m256i _mm256_add_epi32(__m256i a, __m256i b) { return {vaddq_s32(a.lo, b.lo), vaddq_s32(a.hi, b.hi)}; }
RVCN_SI __m256i _mm256_slli_epi32(__m256i a, int n) {
  const int32x4_t s = vdupq_n_s32(n);
  return {vshlq_s32(a.lo, s), vshlq_s32(a.hi, s)};
}
RVCN_SI __m256 _mm256_castsi256_ps(__m256i a) { return {vreinterpretq_f32_s32(a.lo), vreinterpretq_f32_s32(a.hi)}; }

// ---- bitwise / select ----
#define RVCN_BITOP(name, expr)                                                           \
  RVCN_SI __m256 name(__m256 a, __m256 b) {                                              \
    const uint32x4_t al = vreinterpretq_u32_f32(a.lo), ah = vreinterpretq_u32_f32(a.hi); \
    const uint32x4_t bl = vreinterpretq_u32_f32(b.lo), bh = vreinterpretq_u32_f32(b.hi); \
    return {vreinterpretq_f32_u32(expr(al, bl)), vreinterpretq_f32_u32(expr(ah, bh))};   \
  }
#define RVCN_ANDN(a, b) vbicq_u32(b, a)  // ~a & b
RVCN_BITOP(_mm256_and_ps, vandq_u32)
RVCN_BITOP(_mm256_or_ps, vorrq_u32)
RVCN_BITOP(_mm256_xor_ps, veorq_u32)
RVCN_BITOP(_mm256_andnot_ps, RVCN_ANDN)
#undef RVCN_ANDN
#undef RVCN_BITOP
#ifndef _CMP_LT_OQ
#define _CMP_LT_OQ 17
#endif
// Only "less than, ordered" is used.
RVCN_SI __m256 _mm256_cmp_ps(__m256 a, __m256 b, int) {
  return {vreinterpretq_f32_u32(vcltq_f32(a.lo, b.lo)), vreinterpretq_f32_u32(vcltq_f32(a.hi, b.hi))};
}
// Selects b where the sign bit of the mask is set, else a.
RVCN_SI __m256 _mm256_blendv_ps(__m256 a, __m256 b, __m256 mask) {
  const uint32x4_t ml = vcltzq_s32(vreinterpretq_s32_f32(mask.lo)), mh = vcltzq_s32(vreinterpretq_s32_f32(mask.hi));
  return {vbslq_f32(ml, b.lo, a.lo), vbslq_f32(mh, b.hi, a.hi)};
}
// result[i] = a[idx[i] & 7]
RVCN_SI __m256 _mm256_permutevar8x32_ps(__m256 a, __m256i idx) {
  float v[8], r[8];
  int32_t ix[8];
  vst1q_f32(v, a.lo);
  vst1q_f32(v + 4, a.hi);
  vst1q_s32(ix, idx.lo);
  vst1q_s32(ix + 4, idx.hi);
  for (int i = 0; i < 8; ++i) r[i] = v[ix[i] & 7];
  return {vld1q_f32(r), vld1q_f32(r + 4)};
}

// ---- 128-bit pieces (horizontal sum) ----
RVCN_SI __m128 _mm256_castps256_ps128(__m256 a) { return a.lo; }
RVCN_SI __m128 _mm256_extractf128_ps(__m256 a, int i) { return i ? a.hi : a.lo; }
// (b[2], b[3], a[2], a[3])
RVCN_SI __m128 _mm_movehl_ps(__m128 a, __m128 b) { return vcombine_f32(vget_high_f32(b), vget_high_f32(a)); }
RVCN_SI __m128 _mm_shuffle_ps(__m128 a, __m128 b, int imm) {
  float x[4], y[4], r[4];
  vst1q_f32(x, a);
  vst1q_f32(y, b);
  r[0] = x[imm & 3];
  r[1] = x[(imm >> 2) & 3];
  r[2] = y[(imm >> 4) & 3];
  r[3] = y[(imm >> 6) & 3];
  return vld1q_f32(r);
}

// ---- double precision (statistics of the normalization layers) ----
RVCN_SI __m256d _mm256_setzero_pd() { return {vdupq_n_f64(0.0), vdupq_n_f64(0.0)}; }
RVCN_SI __m256d _mm256_set1_pd(double v) { return {vdupq_n_f64(v), vdupq_n_f64(v)}; }
RVCN_SI __m256d _mm256_cvtps_pd(__m128 a) { return {vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(a)}; }
RVCN_SI __m256d _mm256_add_pd(__m256d a, __m256d b) { return {vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi)}; }
RVCN_SI __m256d _mm256_sub_pd(__m256d a, __m256d b) { return {vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi)}; }
RVCN_SI __m256d _mm256_fmadd_pd(__m256d a, __m256d b, __m256d c) {
  return {vfmaq_f64(c.lo, a.lo, b.lo), vfmaq_f64(c.hi, a.hi, b.hi)};
}
RVCN_SI __m256d _mm256_loadu_pd(const double* p) { return {vld1q_f64(p), vld1q_f64(p + 2)}; }
RVCN_SI void _mm256_storeu_pd(double* p, __m256d v) {
  vst1q_f64(p, v.lo);
  vst1q_f64(p + 2, v.hi);
}
RVCN_SI void _mm256_store_pd(double* p, __m256d v) { _mm256_storeu_pd(p, v); }

// ---- half precision <-> single (FCVTL / FCVTN: base ARMv8.0 Advanced SIMD, no fp16 arithmetic extension) ----
RVCN_SI __m128i _mm_loadu_si128(const __m128i* p) { return vld1q_u16(reinterpret_cast<const uint16_t*>(p)); }
RVCN_SI __m128i _mm_load_si128(const __m128i* p) { return _mm_loadu_si128(p); }
RVCN_SI __m128i _mm_cvtsi32_si128(int v) {
  return vsetq_lane_u16(uint16_t(uint32_t(v) >> 16), vsetq_lane_u16(uint16_t(v), vdupq_n_u16(0), 0), 1);
}
RVCN_SI int _mm_cvtsi128_si32(__m128i v) { return int(uint32_t(vgetq_lane_u16(v, 0)) | (uint32_t(vgetq_lane_u16(v, 1)) << 16)); }
RVCN_SI __m128 _mm_cvtph_ps(__m128i h) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))); }
RVCN_SI __m256 _mm256_cvtph_ps(__m128i h) {
  return {vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)))};
}
// Rounds to nearest even (FPCR default), like _MM_FROUND_TO_NEAREST_INT.
RVCN_SI __m128i _mm_cvtps_ph(__m128 v, int) { return vcombine_u16(vreinterpret_u16_f16(vcvt_f16_f32(v)), vdup_n_u16(0)); }

// ---- control register: flush-to-zero.  MXCSR bits FTZ|DAZ (0x8040) <-> FPCR.FZ (bit 24) ----
RVCN_SI unsigned _mm_getcsr() {
  uint64_t v;
  __asm__ volatile("mrs %0, fpcr" : "=r"(v));
  return (v & (uint64_t(1) << 24)) ? 0x8040u : 0u;
}
RVCN_SI void _mm_setcsr(unsigned csr) {
  uint64_t v;
  __asm__ volatile("mrs %0, fpcr" : "=r"(v));
  v = (csr & 0x8000u) ? (v | (uint64_t(1) << 24)) : (v & ~(uint64_t(1) << 24));
  __asm__ volatile("msr fpcr, %0" : : "r"(v));
}

// ---- spin-wait hint.  `yield` is close to a no-op on most cores; `isb` stalls the pipeline for a few tens of
// cycles, which is nearer to what `pause` does on x86.  Default: isb.  -DRVCN_ARM_PAUSE_YIELD selects yield.
RVCN_SI void _mm_pause() {
#if defined(RVCN_ARM_PAUSE_YIELD)
  __asm__ volatile("yield");
#else
  __asm__ volatile("isb");
#endif
}

#ifndef _MM_HINT_T0
#define _MM_HINT_T0 3
#endif
RVCN_SI void _mm_prefetch(const char* p, int) { __builtin_prefetch(p, 0, 3); }

#undef RVCN_SI

#else
#error "rvc-native: unsupported architecture (x86-64 with AVX2/FMA/F16C or AArch64 with NEON)"
#endif
