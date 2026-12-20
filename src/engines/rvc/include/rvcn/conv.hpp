// rvc-native: cache-aware 1-D convolution / transposed convolution.
// Clean-room implementation. No third-party code.
//
// Layout
//   activations : channels-last [T][C], rows 64-byte aligned, zero margins (see Seq)
//   weights     : packed [oc/16][tap][ic][16]  (fp32 or fp16), i.e. for one block of 16
//                 output channels the kernel walks the weights strictly sequentially.
// Micro-kernel
//   NT(<=6) time steps x 16 output channels are held in 12 ymm accumulators; for every
//   (tap, input channel) two weight vectors are loaded and NT input scalars are broadcast
//   (12 FMA per 8 loads).  This is the BLIS "6x16" shape applied directly to the
//   convolution without im2col: channels-last input makes the NT scalars addressable as
//   base + j * row_stride.
// Blocking
//   task       = (sub-convolution, 16-channel output block, time block of TB rows)
//   TileOuter  : for tile { for tap { for ic } }   accumulators stay in registers,
//                weights for the block are streamed (good when they fit L1)
//   TapOuter   : for tap { for tile { for ic } }   one tap's weights (ic*64 B) stay in L1,
//                partial sums live in a per-thread L1 scratch [TB][16]
// AArch64 (NEON)
//   The same kernel runs with every ymm replaced by two 128-bit registers (simd.hpp): NT time steps x 16
//   output channels = 4*NT accumulators (NT = 6: 24 accumulators + 4 weight registers + 1 broadcast = 29 of the
//   32 registers).  Two forms of the inner step can be selected at run time (Exec::lane):
//     broadcast (default) : per input channel, NT load-and-duplicate (LD1R) + 4*NT FMA      -- as on x86
//     lane                : per 4 input channels, NT plain loads of 4 inputs and 16*NT FMA-by-element
//                           (FMLA by lane), i.e. no duplicate step; needs NT more registers, so NT <= 5
//   Together with Exec::nt this gives the shapes NT x 16 for NT = 1..6 (broadcast) and 1..5 (lane).  The wide
//   shapes of both forms run at nearly the same speed, so the default is the same as on x86: broadcast, NT = 6.
//   Experimental third form (Exec::half16, needs the ARMv8.2 half-precision arithmetic extension, fp16-stored
//   weights only): the products are accumulated in half precision, 8 output channels per register (half the
//   FMAs), and added to the fp32 accumulators every `half_flush` input channels.  NOT exact: the partial sums
//   are rounded to half precision.
// A transposed convolution is decomposed into `stride` phase sub-convolutions that write
// to interleaved output rows, so it shares the same kernel.
#pragma once
#include "core.hpp"

namespace rvcn {

enum class Post : uint8_t { None, Relu, LRelu };
enum class Order : uint8_t { Auto, TileOuter, TapOuter };

constexpr int kMaxTB = 384;  // rows per task (partial sums: kMaxTB * 64 B per thread)
constexpr int kWDec = 512 * 16;  // floats of decoded-weight scratch per thread (fp16 slices -> fp32 once)
constexpr size_t kScratchFloats = size_t(kMaxTB) * 16 + kWDec;  // per-thread scratch size

struct Exec {
  ThreadPool* pool = nullptr;
  float** scratch = nullptr;  // [threads] -> kScratchFloats floats
  Order order = Order::Auto;
  size_t tap_outer_bytes = 32 * 1024;  // Auto: TapOuter when per-block weights exceed this
  int tb_bytes = 32 * 1024;            // target input bytes per time block
  bool prefetch = true;                // software prefetch of the next weight slice
  int tasks_per_thread = 3;            // parallel granularity target
  int nt = 6;                          // micro-kernel time width, 1..6
#if defined(RVCN_NEON)
  bool lane = false;                   // NEON: FMA-by-element inner step (see the header comment); nt is capped at 5
  bool half16 = false;                 // NEON + fp16 arithmetic: half-precision accumulation for fp16 weights (inexact)
#endif
  int ic_chunk = 256;                  // TapOuter: input channels per partial-sum pass (0 = all)
  bool decode = true;                  // fp16 weights: convert a slice to fp32 once when it is reused by >= 2 tiles
};

struct PackedConv {
  struct Sub {
    const void* w = nullptr;  // [nob][K][ic][16]
    int K = 0;
    int x_t = 1, x_k = 1, x_0 = 0;  // input row for (t, k) = x_0 + t*x_t + k*x_k
    int d_t = 1, d_0 = 0;           // output row for t = d_0 + t*d_t
    const int* koff = nullptr;      // optional per-tap input row offsets (replaces k*x_k; 2-D kernels)
    int c_off = 0;                  // first input channel (grouped convolutions)
    int ob_off = 0;                 // first 16-channel output block (grouped convolutions)
  };
  int ic = 0, oc = 0, nob = 0, nsub = 0;
  bool half = false;
  Sub sub[16];
  const float* bias = nullptr;   // [oc]
  const float* scale = nullptr;  // [oc] or null (weight-norm scale kept separate for fp16 storage)
  uint64_t macs_per_t = 0;       // multiply-accumulates per unit of T (for reporting)
};

struct ConvIO {
  const float* src = nullptr;  // logical input row 0
  int src_C = 0;               // floats per input row (>= ic; the first ic channels are used)
  float* dst = nullptr;        // logical output row 0 (channel offset already applied)
  int dst_C = 0;               // floats per output row
  const float* add = nullptr;  // optional residual with dst geometry (may alias dst)
  int T = 0;                   // number of time steps per sub-convolution
  Post post = Post::None;
  float slope = 0.f;
  bool post_first = false;     // true: dst = act(conv) + add   (default: act(conv + add))
};

namespace detail {

struct WF {
  using T = float;
#if defined(RVCN_NEON)
  static constexpr bool lane = false;
  static constexpr bool half16 = false;
#endif
  static RVCN_INLINE __m256 ld(const T* p) { return _mm256_load_ps(p); }
};
struct WH {
  using T = uint16_t;
#if defined(RVCN_NEON)
  static constexpr bool lane = false;
  static constexpr bool half16 = false;
#endif
  static RVCN_INLINE __m256 ld(const T* p) {
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
  }
};

#if defined(RVCN_NEON)
// Weight types that select the FMA-by-element inner step.
template <class W>
struct Lane : W {
  static constexpr bool lane = true;
};
// acc[j] += w * x[j][U] for one input channel (U = element of the 4 loaded inputs).
template <int NT, int U>
RVCN_INLINE void lane_step(__m256* a, __m256 w0, __m256 w1, const float32x4_t* xv) {
#pragma GCC unroll 8
  for (int j = 0; j < NT; ++j) {
    a[2 * j].lo = vfmaq_laneq_f32(a[2 * j].lo, w0.lo, xv[j], U);
    a[2 * j].hi = vfmaq_laneq_f32(a[2 * j].hi, w0.hi, xv[j], U);
    a[2 * j + 1].lo = vfmaq_laneq_f32(a[2 * j + 1].lo, w1.lo, xv[j], U);
    a[2 * j + 1].hi = vfmaq_laneq_f32(a[2 * j + 1].hi, w1.hi, xv[j], U);
  }
}
// Four input channels at a time; returns the number of channels consumed (a multiple of 4).  Each accumulator
// receives the same products in the same order as in the broadcast form with one chain.
template <int NT, class W>
RVCN_INLINE int accum_lane(__m256* a, const typename W::T* w, const float* x, ptrdiff_t xs, int ic) {
  int c = 0;
  for (; c + 4 <= ic; c += 4) {
    float32x4_t xv[NT];
#pragma GCC unroll 8
    for (int j = 0; j < NT; ++j) xv[j] = vld1q_f32(x + j * xs + c);
    lane_step<NT, 0>(a, W::ld(w), W::ld(w + 8), xv);
    lane_step<NT, 1>(a, W::ld(w + 16), W::ld(w + 24), xv);
    lane_step<NT, 2>(a, W::ld(w + 32), W::ld(w + 40), xv);
    lane_step<NT, 3>(a, W::ld(w + 48), W::ld(w + 56), xv);
    w += 64;
  }
  return c;
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define RVCN_NEON_FP16 1
// Experimental: half-precision accumulation (fp16 weights are used as stored, inputs are narrowed on the fly).
template <class W>
struct Half : W {
  static constexpr bool half16 = true;
};
// Input channels accumulated in fp16 before the sums are widened into the fp32 accumulators (multiple of 8).
// Smaller = more accurate and slower.  Global on purpose: a tuning knob of the experimental form.
inline int half_flush = 32;
template <int NT, int U>
RVCN_INLINE void half_step(float16x8_t* h, float16x8_t w0, float16x8_t w1, const float16x4_t* xv) {
#pragma GCC unroll 8
  for (int j = 0; j < NT; ++j) {
    h[2 * j] = vfmaq_lane_f16(h[2 * j], w0, xv[j], U);
    h[2 * j + 1] = vfmaq_lane_f16(h[2 * j + 1], w1, xv[j], U);
  }
}
RVCN_INLINE float16x8_t ld_h(const uint16_t* p) { return vreinterpretq_f16_u16(vld1q_u16(p)); }
// Four input channels into one chain of 2*NT half-precision accumulators.
template <int NT>
RVCN_INLINE void half_group(float16x8_t* h, const uint16_t* w, const float* x, ptrdiff_t xs) {
  float16x4_t xv[NT];
#pragma GCC unroll 8
  for (int j = 0; j < NT; ++j) xv[j] = vcvt_f16_f32(vld1q_f32(x + j * xs));
  half_step<NT, 0>(h, ld_h(w), ld_h(w + 8), xv);
  half_step<NT, 1>(h, ld_h(w + 16), ld_h(w + 24), xv);
  half_step<NT, 2>(h, ld_h(w + 32), ld_h(w + 40), xv);
  half_step<NT, 3>(h, ld_h(w + 48), ld_h(w + 56), xv);
}
// Two independent chains (alternate groups of 4 input channels) so that 4*NT >= 16 FMAs are in flight for
// NT >= 4; registers: 4*NT accumulators + NT inputs + 2 weights (NT = 5: 27).  Returns the number of input
// channels consumed (a multiple of 4).
template <int NT>
RVCN_INLINE int accum_half(__m256* a, const uint16_t* w, const float* x, ptrdiff_t xs, int ic) {
  const int n4 = ic & ~3;
  int c = 0;
  while (c < n4) {
    float16x8_t h[4 * NT];
#pragma GCC unroll 32
    for (int i = 0; i < 4 * NT; ++i) h[i] = vdupq_n_f16(0);
    const int stop = c + half_flush < n4 ? c + half_flush : n4;
    for (; c + 8 <= stop; c += 8) {
      half_group<NT>(h, w, x + c, xs);
      half_group<NT>(h + 2 * NT, w + 64, x + c + 4, xs);
      w += 128;
    }
    if (c < stop) {
      half_group<NT>(h, w, x + c, xs);
      w += 64;
      c += 4;
    }
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) {
      const float16x8_t v = vaddq_f16(h[i], h[2 * NT + i]);
      a[i].lo = vaddq_f32(a[i].lo, vcvt_f32_f16(vget_low_f16(v)));
      a[i].hi = vaddq_f32(a[i].hi, vcvt_high_f32_f16(v));
    }
  }
  return c;
}
#endif
#endif

// Narrow tiles (NT <= 3) would be bound by the FMA latency of their few accumulators, so they
// run CH independent accumulator chains over interleaved input channels (CH * NT * 2 >= 8).
template <int NT, class W>
RVCN_INLINE void accum(__m256* a, const typename W::T* w, const float* x, ptrdiff_t xs, int ic) {
  constexpr int CH = NT >= 4 ? 1 : NT >= 2 ? 2 : 4;
  int c = 0;
#if defined(RVCN_NEON_FP16)
  if (W::half16) {
    c = accum_half<NT>(a, reinterpret_cast<const uint16_t*>(w), x, xs, ic);
    w += size_t(c) * 16;
  } else
#endif
#if defined(RVCN_NEON)
  if (W::lane) {
    c = accum_lane<NT, W>(a, w, x, xs, ic);
    w += size_t(c) * 16;
  } else
#endif
  if (CH > 1 && ic >= CH) {
    __m256 e[CH - 1 > 0 ? (CH - 1) * 2 * NT : 1];
#pragma GCC unroll 16
    for (int i = 0; i < (CH - 1) * 2 * NT; ++i) e[i] = _mm256_setzero_ps();
    for (; c + CH <= ic; c += CH) {
#pragma GCC unroll 4
      for (int u = 0; u < CH; ++u) {
        __m256* acc = u == 0 ? a : e + (u - 1) * 2 * NT;
        const __m256 w0 = W::ld(w + 16 * u), w1 = W::ld(w + 16 * u + 8);
#pragma GCC unroll 4
        for (int j = 0; j < NT; ++j) {
          const __m256 b = _mm256_broadcast_ss(x + j * xs + c + u);
          acc[2 * j] = _mm256_fmadd_ps(b, w0, acc[2 * j]);
          acc[2 * j + 1] = _mm256_fmadd_ps(b, w1, acc[2 * j + 1]);
        }
      }
      w += 16 * CH;
    }
#pragma GCC unroll 4
    for (int u = 1; u < CH; ++u)
#pragma GCC unroll 8
      for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_add_ps(a[i], e[(u - 1) * 2 * NT + i]);
  }
  for (; c < ic; ++c) {
    const __m256 w0 = W::ld(w), w1 = W::ld(w + 8);
    w += 16;
#pragma GCC unroll 8
    for (int j = 0; j < NT; ++j) {
      const __m256 b = _mm256_broadcast_ss(x + j * xs + c);
      a[2 * j] = _mm256_fmadd_ps(b, w0, a[2 * j]);
      a[2 * j + 1] = _mm256_fmadd_ps(b, w1, a[2 * j + 1]);
    }
  }
}

struct Job {
  const PackedConv* pc;
  ConvIO io;
  Exec* ex;
  int tb, nsplit;
  bool tap_outer;
};

// One tile of NT time steps for output block `ob`, taps [k0,k1).
//   init : true -> start from zero, false -> load partial sums from tmp
//   fin  : true -> finalize (scale, bias, residual, activation) and store to dst,
//          false -> store partial sums to tmp
template <int NT, class W>
RVCN_INLINE void tile(const Job& j, const PackedConv::Sub& s, int ob, int t, int k0, int k1, int c0, int c1,
                      bool init, bool fin, float* tmp, const typename W::T* wo) {
  const PackedConv& pc = *j.pc;
  const ConvIO& io = j.io;
  __m256 a[2 * NT];
  if (init) {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_setzero_ps();
  } else {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_load_ps(tmp + 8 * i);
  }
  const int ic = pc.ic;
  const ptrdiff_t xs = ptrdiff_t(s.x_t) * io.src_C;
  const typename W::T* w =
      wo ? wo : static_cast<const typename W::T*>(s.w) + ((size_t(ob) * s.K + k0) * size_t(ic) + size_t(c0)) * 16;
  const float* xb = io.src + ptrdiff_t(s.x_0 + t * s.x_t) * io.src_C + s.c_off;
  for (int k = k0; k < k1; ++k) {
    const ptrdiff_t ko = s.koff ? s.koff[k] : k * s.x_k;
    accum<NT, W>(a, w, xb + ko * io.src_C + c0, xs, c1 - c0);
    w += size_t(ic) * 16;
  }
  if (!fin) {
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) _mm256_store_ps(tmp + 8 * i, a[i]);
    return;
  }
  ob += s.ob_off;
  const __m256 b0 = _mm256_load_ps(pc.bias + ob * 16), b1 = _mm256_load_ps(pc.bias + ob * 16 + 8);
  if (pc.scale) {
    const __m256 s0 = _mm256_load_ps(pc.scale + ob * 16), s1 = _mm256_load_ps(pc.scale + ob * 16 + 8);
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_fmadd_ps(a[2 * i], s0, b0);
      a[2 * i + 1] = _mm256_fmadd_ps(a[2 * i + 1], s1, b1);
    }
  } else {
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], b0);
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], b1);
    }
  }
  const ptrdiff_t ds = ptrdiff_t(s.d_t) * io.dst_C;
  const ptrdiff_t d0 = ptrdiff_t(s.d_0 + t * s.d_t) * io.dst_C + ob * 16;
  if (io.add && !io.post_first) {
    const float* r = io.add + d0;
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_load_ps(r + i * ds));
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_load_ps(r + i * ds + 8));
    }
  }
  if (io.post == Post::LRelu) {
    const __m256 sl = _mm256_set1_ps(io.slope);
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = simd::lrelu(a[i], sl);
  } else if (io.post == Post::Relu) {
    const __m256 z = _mm256_setzero_ps();
#pragma GCC unroll 16
    for (int i = 0; i < 2 * NT; ++i) a[i] = _mm256_max_ps(a[i], z);
  }
  if (io.add && io.post_first) {
    const float* r = io.add + d0;
#pragma GCC unroll 8
    for (int i = 0; i < NT; ++i) {
      a[2 * i] = _mm256_add_ps(a[2 * i], _mm256_load_ps(r + i * ds));
      a[2 * i + 1] = _mm256_add_ps(a[2 * i + 1], _mm256_load_ps(r + i * ds + 8));
    }
  }
  float* d = io.dst + d0;
#pragma GCC unroll 8
  for (int i = 0; i < NT; ++i) {
    _mm256_store_ps(d + i * ds, a[2 * i]);
    _mm256_store_ps(d + i * ds + 8, a[2 * i + 1]);
  }
}

// Prefetch plan: `bytes` of weights starting at `p` are requested while a range of tiles is
// computed (spread evenly over the tiles), so that the DRAM stream of the *next* weight
// slice overlaps with the arithmetic on the current one.
struct Pf {
  const char* p = nullptr;
  size_t bytes = 0;
};

template <int NT, class W>
RVCN_NOINLINE void tiles(const Job& j, const PackedConv::Sub& s, int ob, int ta, int tb, int k0, int k1, int c0,
                         int c1, bool init, bool fin, float* tmp, Pf pf, const typename W::T* wo) {
  int t = ta;
  const size_t n = size_t((tb - ta + NT - 1) / NT);
  size_t q = 0, done = 0;
  for (; t + NT <= tb; t += NT) {
    if (pf.p) {
      const size_t upto = pf.bytes * ++q / n;
      for (; done < upto; done += 64) _mm_prefetch(pf.p + done, _MM_HINT_T0);
    }
    tile<NT, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tmp + (t - ta) * 16, wo);
  }
  // remainder (< NT rows) in one narrower tile instead of single rows
  float* tm = tmp + (t - ta) * 16;
  switch (tb - t) {
    case 5: if (NT > 5) tile<5, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 4: if (NT > 4) tile<4, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 3: if (NT > 3) tile<3, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 2: if (NT > 2) tile<2, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    case 1: tile<1, W>(j, s, ob, t, k0, k1, c0, c1, init, fin, tm, wo); break;
    default: break;
  }
}

template <class W>
inline void range(const Job& j, const PackedConv::Sub& s, int ob, int ta, int tb, int k0, int k1, int c0, int c1,
                  bool init, bool fin, float* tmp, Pf pf, const typename W::T* wo = nullptr) {
#if defined(RVCN_NEON_FP16)
  if (j.ex->half16 && sizeof(typename W::T) == 2) {
    using H = Half<W>;
    switch (j.ex->nt) {
      case 6:  // capped at 5 (register budget of the two-chain form)
      case 5: tiles<5, H>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 4: tiles<4, H>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 3: tiles<3, H>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 2: tiles<2, H>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      default: tiles<1, H>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    }
    return;
  }
#endif
#if defined(RVCN_NEON)
  if (j.ex->lane) {
    using L = Lane<W>;
    switch (j.ex->nt) {
      case 6:  // 6 would need 34 registers
      case 5: tiles<5, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 4: tiles<4, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 3: tiles<3, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      case 2: tiles<2, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
      default: tiles<1, L>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    }
    return;
  }
#endif
  switch (j.ex->nt) {
    case 6: tiles<6, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 5: tiles<5, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 4: tiles<4, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 3: tiles<3, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    case 2: tiles<2, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
    default: tiles<1, W>(j, s, ob, ta, tb, k0, k1, c0, c1, init, fin, tmp, pf, wo); break;
  }
}

template <class W>
inline void task(const Job& j, int task, int tid) {
  const PackedConv& pc = *j.pc;
  const int per_sub = pc.nob * j.nsplit;
  const PackedConv::Sub& s = pc.sub[task / per_sub];
  const int r = task % per_sub;
  const int ob = r / j.nsplit, sp = r % j.nsplit;
  const int Ta = int(int64_t(j.io.T) * sp / j.nsplit / 6 * 6);
  const int Tb = sp + 1 == j.nsplit ? j.io.T : int(int64_t(j.io.T) * (sp + 1) / j.nsplit / 6 * 6);
  float* tmp = j.ex->scratch[tid];
  const size_t unit = size_t(pc.ic) * 16 * sizeof(typename W::T);  // bytes of one tap slice
  const char* wb = static_cast<const char*>(s.w);
  const bool pfon = j.ex->prefetch;
  const int ob_next = ob + j.ex->pool->threads();  // block this thread is likely to take next
  const char* next_ob = pfon && ob_next < pc.nob ? wb + size_t(ob_next) * s.K * unit : nullptr;
  for (int ta = Ta; ta < Tb; ta += j.tb) {
    const int tb = ta + j.tb < Tb ? ta + j.tb : Tb;
    const bool first = ta == Ta && pfon;
    const int cc = j.ex->ic_chunk > 0 ? j.ex->ic_chunk : pc.ic;
    // fp16 weights reused by several tiles are converted to fp32 once into an L1 scratch
#if defined(RVCN_NEON_FP16)
    const bool dec = sizeof(typename W::T) == 2 && j.ex->decode && tb - ta > j.ex->nt && !j.ex->half16;
#else
    const bool dec = sizeof(typename W::T) == 2 && j.ex->decode && tb - ta > j.ex->nt;
#endif
    float* wdec = tmp + size_t(kMaxTB) * 16;
    const typename W::T* wsub = static_cast<const typename W::T*>(s.w);
    if (!j.tap_outer || (s.K == 1 && pc.ic <= cc)) {
      const Pf pf = first ? Pf{next_ob, s.K * unit} : Pf{};
      const size_t nf = size_t(s.K) * size_t(pc.ic) * 16;
      if (dec && nf <= size_t(kWDec)) {
        simd::half_to_float(reinterpret_cast<const uint16_t*>(wsub + size_t(ob) * nf), wdec, nf);
        range<WF>(j, s, ob, ta, tb, 0, s.K, 0, pc.ic, true, true, tmp, pf, wdec);
      } else {
        range<W>(j, s, ob, ta, tb, 0, s.K, 0, pc.ic, true, true, tmp, pf);
      }
    } else {
      for (int k = 0; k < s.K; ++k)
        for (int c0 = 0; c0 < pc.ic; c0 += cc) {
          const int c1 = c0 + cc < pc.ic ? c0 + cc : pc.ic;
          const size_t nf = size_t(c1 - c0) * 16;
          const typename W::T* ws = wsub + ((size_t(ob) * s.K + k) * size_t(pc.ic) + size_t(c0)) * 16;
          Pf pf;
          if (first) {  // next slice in memory order (weights are [ob][k][ic][16])
            pf.p = (k + 1 < s.K || c1 < pc.ic) ? reinterpret_cast<const char*>(ws + nf) : next_ob;
            pf.bytes = nf * sizeof(typename W::T);
          }
          const bool init = k == 0 && c0 == 0, fin = k == s.K - 1 && c1 == pc.ic;
          if (dec && nf <= size_t(kWDec)) {
            simd::half_to_float(reinterpret_cast<const uint16_t*>(ws), wdec, nf);
            range<WF>(j, s, ob, ta, tb, k, k + 1, c0, c1, init, fin, tmp, pf, wdec);
          } else {
            range<W>(j, s, ob, ta, tb, k, k + 1, c0, c1, init, fin, tmp, pf);
          }
        }
    }
  }
}

inline void entry_f(void* c, int t, int tid) { task<WF>(*static_cast<const Job*>(c), t, tid); }
inline void entry_h(void* c, int t, int tid) { task<WH>(*static_cast<const Job*>(c), t, tid); }

}  // namespace detail

inline void conv_run(Exec& ex, const PackedConv& pc, const ConvIO& io) {
  detail::Job j;
  j.pc = &pc;
  j.io = io;
  j.ex = &ex;
  const size_t esz = pc.half ? 2 : 4;
  int maxK = 0;
  for (int i = 0; i < pc.nsub; ++i) maxK = pc.sub[i].K > maxK ? pc.sub[i].K : maxK;
  const size_t wbytes = size_t(maxK) * size_t(pc.ic) * 16 * esz;
  j.tap_outer = ex.order == Order::TapOuter || (ex.order == Order::Auto && wbytes > ex.tap_outer_bytes);
  // cache block (rows) inside a task
  const int icb = j.tap_outer && ex.ic_chunk > 0 && pc.ic > ex.ic_chunk ? ex.ic_chunk : pc.ic;
  int tb = (ex.tb_bytes / (icb * 4) + 5) / 6 * 6;
  if (tb < 6) tb = 6;
  if (tb > kMaxTB) tb = kMaxTB;
  j.tb = tb;
  // coarse time split: only as much as needed to feed the threads, so that one block of
  // 16 output channels (= one contiguous weight range) is touched by as few cores as possible
  const int threads = ex.pool->threads();
  int nsplit = 1;
  if (threads > 1) {
    const int per = pc.nsub * pc.nob;
    nsplit = (ex.tasks_per_thread * threads + per - 1) / per;
    const int max_split = (io.T + 11) / 12;
    if (nsplit > max_split) nsplit = max_split;
    if (nsplit < 1) nsplit = 1;
  }
  j.nsplit = nsplit;
  ex.pool->run(pc.half ? detail::entry_h : detail::entry_f, &j, pc.nsub * pc.nob * nsplit);
}

// ---------------------------------------------------------------------------
// Packing (construction time; allocates from the arena)
// ---------------------------------------------------------------------------

// w: torch Conv1d layout [oc][ic][k].  scale: optional per-output-channel factor that is
// applied after accumulation (used to keep weight-norm `v` bit-exact in fp16 storage).
inline PackedConv pack_conv(Arena& ar, const float* w, const float* bias, const float* scale, int oc, int ic,
                            int k, int stride, int dil, int pad, bool half) {
  if (oc % 16 != 0) throw std::runtime_error("pack_conv: oc must be a multiple of 16");
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = 1;
  pc.half = half;
  const size_t n = size_t(oc) * ic * k;
  float* f = nullptr;
  uint16_t* h = nullptr;
  if (half)
    h = static_cast<uint16_t*>(ar.raw(n * 2));
  else
    f = ar.floats(n);
  for (int o = 0; o < oc; ++o)
    for (int c = 0; c < ic; ++c)
      for (int kk = 0; kk < k; ++kk) {
        const float v = w[(size_t(o) * ic + c) * k + kk];
        const size_t idx = ((size_t(o / 16) * k + kk) * ic + c) * 16 + (o % 16);
        if (half)
          simd::float_to_half(&v, h + idx, 1);
        else
          f[idx] = v;
      }
  pc.sub[0].w = half ? static_cast<const void*>(h) : static_cast<const void*>(f);
  pc.sub[0].K = k;
  pc.sub[0].x_t = stride;
  pc.sub[0].x_k = dil;
  pc.sub[0].x_0 = -pad;
  float* b = ar.floats(size_t(oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  if (scale) {
    float* s = ar.floats(size_t(oc));
    std::memcpy(s, scale, sizeof(float) * size_t(oc));
    pc.scale = s;
  }
  pc.macs_per_t = uint64_t(oc) * ic * k;
  return pc;
}

// Generic packer: weight(o, c, k) accessor, any tap count; oc is padded up to a multiple of 16
// with zero weights.  Geometry fields of sub[0] are left at defaults for the caller to set.
template <class F>
inline PackedConv pack_generic(Arena& ar, F&& weight, const float* bias, const float* scale, int oc, int ic, int K,
                               bool half) {
  const int ocp = (oc + 15) / 16 * 16;
  PackedConv pc;
  pc.ic = ic;
  pc.oc = ocp;
  pc.nob = ocp / 16;
  pc.nsub = 1;
  pc.half = half;
  const size_t n = size_t(ocp) * ic * K;
  float* f = half ? nullptr : ar.floats(n);
  uint16_t* h = half ? static_cast<uint16_t*>(ar.raw(n * 2)) : nullptr;
  for (int o = 0; o < oc; ++o)
    for (int k = 0; k < K; ++k)
      for (int c = 0; c < ic; ++c) {
        const float v = weight(o, c, k);
        const size_t idx = ((size_t(o / 16) * K + k) * ic + c) * 16 + (o % 16);
        if (half) simd::float_to_half(&v, h + idx, 1);
        else f[idx] = v;
      }
  pc.sub[0].w = half ? static_cast<const void*>(h) : static_cast<const void*>(f);
  pc.sub[0].K = K;
  float* b = ar.floats(size_t(ocp));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  if (scale) {
    float* sc = ar.floats(size_t(ocp));
    std::memcpy(sc, scale, sizeof(float) * size_t(oc));
    pc.scale = sc;
  }
  pc.macs_per_t = uint64_t(oc) * ic * K;
  return pc;
}

// w: torch ConvTranspose1d layout [ic][oc][k]; output length = T_in * stride
// (requires k - stride == 2 * pad).  ConvIO::T is the INPUT length.
inline PackedConv pack_conv_transpose(Arena& ar, const float* w, const float* bias, int ic, int oc, int k,
                                      int stride, int pad) {
  if (oc % 16 != 0) throw std::runtime_error("pack_conv_transpose: oc must be a multiple of 16");
  if (stride > 16 || k - stride != 2 * pad) throw std::runtime_error("pack_conv_transpose: unsupported geometry");
  PackedConv pc;
  pc.ic = ic;
  pc.oc = oc;
  pc.nob = oc / 16;
  pc.nsub = stride;
  for (int r = 0; r < stride; ++r) {
    const int taps = (k - r + stride - 1) / stride;  // kk = r + m*stride < k
    float* f = ar.floats(size_t(oc) * ic * taps);
    for (int o = 0; o < oc; ++o)
      for (int c = 0; c < ic; ++c)
        for (int m = 0; m < taps; ++m)
          f[((size_t(o / 16) * taps + m) * ic + c) * 16 + (o % 16)] = w[(size_t(c) * oc + o) * k + r + m * stride];
    auto& s = pc.sub[r];
    const int q0 = r < pad ? 1 : 0;
    s.w = f;
    s.K = taps;
    s.x_t = 1;
    s.x_k = -1;
    s.x_0 = q0;
    s.d_t = stride;
    s.d_0 = q0 * stride + r - pad;
    pc.macs_per_t += uint64_t(oc) * ic * taps;
  }
  float* b = ar.floats(size_t(oc));
  if (bias) std::memcpy(b, bias, sizeof(float) * size_t(oc));
  pc.bias = b;
  return pc;
}

}  // namespace rvcn
