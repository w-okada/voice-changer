// rvc-native: small shared building blocks (tensor access, GELU, LayerNorm, parallel ranges).
// Clean-room implementation. No third-party code.
#pragma once
#include <cmath>
#include "conv.hpp"
#include "core.hpp"
#include "pth.hpp"

namespace rvcn {

// State-dict view: tensors by name, converted to fp32.
struct Weights {
  const pth::Checkpoint* ck = nullptr;
  int dict = -1;
  // Optional translation of the names the model code asks for into the names stored in the file
  // (the same weights saved by another library).
  std::string (*rename)(const std::string&) = nullptr;

  int find(const std::string& name) const { return ck->get(dict, rename ? rename(name) : name); }
  bool has(const std::string& name) const { return find(name) >= 0; }
  const pth::Tensor& tensor(const std::string& name) const {
    const int h = find(name);
    if (h < 0 || ck->at(h).kind != pth::Kind::Tensor) throw std::runtime_error("missing tensor: " + name);
    return ck->at(h).tensor;
  }
  std::vector<float> get(const std::string& name, std::vector<int64_t> shape = {}) const {
    const pth::Tensor& t = tensor(name);
    if (!shape.empty() && t.shape != shape) throw std::runtime_error("unexpected shape: " + name);
    std::vector<float> v(t.numel);
    if (t.dtype == pth::DType::F16)
      simd::half_to_float(reinterpret_cast<const uint16_t*>(t.data), v.data(), t.numel);
    else if (t.dtype == pth::DType::F32)
      std::memcpy(v.data(), t.data, t.numel * 4);
    else
      throw std::runtime_error("unsupported dtype: " + name);
    return v;
  }
};

// Copy of a small vector into the arena, zero padded to a multiple of 16 floats.
inline float* arena_copy(Arena& ar, const std::vector<float>& v) {
  float* p = ar.floats((v.size() + 15) / 16 * 16);
  std::memcpy(p, v.data(), v.size() * sizeof(float));
  return p;
}

template <class F>
inline void par_range(ThreadPool& pool, int n, int grain, F&& f) {
  int nt = (n + grain - 1) / grain;
  const int lim = pool.threads() * 2;
  if (nt > lim) nt = lim;
  if (nt <= 1) {
    f(0, n);
    return;
  }
  pool.parallel(nt, [&](int task, int) { f(int(int64_t(n) * task / nt), int(int64_t(n) * (task + 1) / nt)); });
}

namespace simd {

// GELU(x) = x * Phi(x), Phi(x) = 0.5 * erfc(-x / sqrt 2).
// erfc(a) = t * P(t) * exp(-a^2), t = 1 / (1 + a/2), a >= 0; P is a degree-10 least-squares
// (Chebyshev node) fit computed for this project (max abs error of erf about 3e-7 in fp32).
RVCN_INLINE __m256 gelu(__m256 x) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  const __m256 ax = _mm256_andnot_ps(sign, x);
  const __m256 a = _mm256_mul_ps(ax, _mm256_set1_ps(0.70710678118654752f));
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(a, _mm256_set1_ps(0.5f), one));
  __m256 p = _mm256_set1_ps(0.017560210078954697f);
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.07899648696184158f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.07775567471981049f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.18714654445648193f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.5013992190361023f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.35768821835517883f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.09158584475517273f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.22997961938381195f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.23660314083099365f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.28320592641830444f));
  p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.2820422053337097f));
  // h = 0.5 * erfc(a) = Phi(-|x|)
  const __m256 e = exp(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(a, a)));
  const __m256 h = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), t), _mm256_mul_ps(p, e));
  const __m256 phi = _mm256_blendv_ps(_mm256_sub_ps(one, h), h, x);  // sign bit set -> h
  return _mm256_mul_ps(x, phi);
}

}  // namespace simd

// In-place GELU over n floats (n multiple of 8, 32-byte aligned).
inline void gelu_inplace(ThreadPool& pool, float* p, size_t n) {
  par_range(pool, int(n / 8), 2048, [&](int a, int b) {
    for (int i = a; i < b; ++i) _mm256_store_ps(p + 8 * i, simd::gelu(_mm256_load_ps(p + 8 * i)));
  });
}

// LayerNorm over the channel axis of rows [t0, t1) (C multiple of 8; rows 32-byte aligned).
// Statistics are accumulated in double precision.
inline void layer_norm_rows(float* base, int C, int t0, int t1, const float* gamma, const float* beta, float eps) {
  for (int t = t0; t < t1; ++t) {
    float* r = base + ptrdiff_t(t) * C;
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    for (int c = 0; c < C; c += 8) {
      s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm_load_ps(r + c)));
      s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm_load_ps(r + c + 4)));
    }
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, _mm256_add_pd(s0, s1));
    const double mean = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) / C;
    const __m256d md = _mm256_set1_pd(mean);
    s0 = _mm256_setzero_pd();
    s1 = _mm256_setzero_pd();
    for (int c = 0; c < C; c += 8) {
      const __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_load_ps(r + c)), md);
      const __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_load_ps(r + c + 4)), md);
      s0 = _mm256_fmadd_pd(d0, d0, s0);
      s1 = _mm256_fmadd_pd(d1, d1, s1);
    }
    _mm256_store_pd(tmp, _mm256_add_pd(s0, s1));
    const double var = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) / C;
    const __m256 inv = _mm256_set1_ps(float(1.0 / std::sqrt(var + double(eps))));
    const __m256 mf = _mm256_set1_ps(float(mean));
    for (int c = 0; c < C; c += 8) {
      const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(r + c), mf), inv);
      _mm256_store_ps(r + c, _mm256_fmadd_ps(d, _mm256_loadu_ps(gamma + c), _mm256_loadu_ps(beta + c)));
    }
  }
}
inline void layer_norm(ThreadPool& pool, const Seq& x, const float* gamma, const float* beta, float eps = 1e-5f) {
  par_range(pool, x.T, 16, [&](int a, int b) { layer_norm_rows(x.p, x.C, a, b, gamma, beta, eps); });
}

RVCN_INLINE float dot16(const float* a, const float* b, int n) {  // n multiple of 16
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  return simd::hsum(_mm256_add_ps(s0, s1));
}

}  // namespace rvcn
