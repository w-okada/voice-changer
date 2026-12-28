// rvc-native: AstraF0 pitch estimator (KdaiP/AstraF0 0.1.0, MIT), an alternative to RMVPE.
// Implementation of the inference path from the published definition (mel.py, network.py, model.py): log-mel front end,
// 2-D convolutional stem, four LynxNet2 blocks at a quarter of the frame rate, three at the full rate, 360 pitch bins.
// The optional period refinement (period_weight, off by default there and in the official RVC) is not implemented.
//
// Activations are channels-last [frames][160].  Shapes are fixed at construction; infer() allocates nothing.
#pragma once
#include <algorithm>
#include "logmel.hpp"

namespace rvcn {

class AstraF0 {
 public:
  static constexpr int kMel = 128, kHop = 160, kBins = 360, kDim = 160, kKer = 31;
  static constexpr float kThreshold = 0.06f;  // official default
  // The estimator reaches down to 32.7 Hz and follows mains hum (50 / 60 Hz) in the pauses of the speech; an estimate
  // below this counts as unvoiced.
  static constexpr double kFloorHz = 65.0;
  int samples = 0, frames = 0;  // frames = samples / 160 + 1

  // true: the checkpoint holds an AstraF0 network (an RMVPE file has other names)
  static bool matches(const pth::Checkpoint& ck) {
    if (ck.at(ck.root).kind != pth::Kind::Dict) return false;
    const Weights w{&ck, ck.root};
    return w.has("stem.conv.weight") && w.has("encoder.0.depthwise_conv.weight");
  }

  AstraF0(const pth::Checkpoint& ck, int n_samples, ThreadPool& pool) : samples(n_samples) {
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    if (samples <= LogMel::kFft / 2) throw std::runtime_error("astraf0: input too short");
    if (!matches(ck)) throw std::runtime_error("astraf0: not an AstraF0 checkpoint");
    const Weights w{&ck, ck.root};
    frames = samples / kHop + 1;
    low_ = (frames + 3) / 4;
    LogMel::Config mc;
    mc.fmin = 20.0;
    mc.slaney_scale = true;
    mc.power_eps = 1e-6;
    lm_.build(ar_, samples, mc);
    mel_ = Seq::make(ar_, frames, kMel, 1);  // zero rows around it: the time padding of the stem

    // stem: 5 (frequency, stride 2) x 3 (time) convolution to 8 channels, stored as [frame][64 bands][8]
    stem_w_ = arena_copy(ar_, reorder_stem(w.get("stem.conv.weight", {8, 1, 5, 3})));
    stem_b_ = arena_copy(ar_, w.get("stem.conv.bias", {8}));
    const auto pw = w.get("stem.proj.weight", {kDim, 512, 1});
    const auto pb = w.get("stem.proj.bias", {kDim});
    proj_ = pack_generic(ar_, [&](int o, int c, int) { return pw[size_t(o) * 512 + size_t(c % 8) * 64 + size_t(c / 8)]; }, pb.data(),
                         nullptr, kDim, 512, 1, false);
    stem_g_ = arena_copy(ar_, w.get("stem.norm.weight", {kDim}));
    stem_s_ = arena_copy(ar_, w.get("stem.norm.bias", {kDim}));
    for (int i = 0; i < 4; ++i) blk_[i] = load_block(w, "encoder." + std::to_string(i));
    for (int i = 0; i < 3; ++i) blk_[4 + i] = load_block(w, "full." + std::to_string(i));
    const auto uw = w.get("up.weight", {kDim, 1, 4});
    up_w_ = ar_.floats(4 * kDim);
    for (int c = 0; c < kDim; ++c)
      for (int k = 0; k < 4; ++k) up_w_[k * kDim + c] = uw[size_t(c) * 4 + size_t(k)];
    up_b_ = arena_copy(ar_, w.get("up.bias", {kDim}));
    out_g_ = arena_copy(ar_, w.get("full.3.weight", {kDim}));
    out_s_ = arena_copy(ar_, w.get("full.3.bias", {kDim}));
    out_ = linear(w, "output", kDim, kBins);

    ST_ = Seq::make(ar_, frames, 512, 0);
    X_ = Seq::make(ar_, frames, kDim, 0);
    L_ = Seq::make(ar_, low_, kDim, 0);
    N_ = Seq::make(ar_, frames, kDim, kKer / 2);
    H_ = Seq::make(ar_, frames, kDim, 0);
    W_ = Seq::make(ar_, frames, 2 * kDim, 0);
    P_ = Seq::make(ar_, frames, (kBins + 15) / 16 * 16, 0);
    // centres of the bins in cents above 10 Hz
    const double c0 = 1200.0 * std::log2(32.7 / 10.0), c1 = 1200.0 * std::log2(1975.5 / 10.0);
    for (int i = 0; i < kBins; ++i) cents_[i] = c0 + (c1 - c0) * i / (kBins - 1);
    ar_.prefault();
  }

  size_t arena_bytes() const { return ar_.bytes(); }
  const float* mel() const { return mel_.p; }                       // [frames][128] of the last call
  const float* probability(int t) const { return P_.row(t); }       // [360] of frame t
  float confidence(int t) const { return *std::max_element(P_.row(t), P_.row(t) + kBins); }

  // wave: `samples` floats at 16 kHz.  f0: `frames` values in Hz (0 = unvoiced).
  void infer(const float* wave, double* f0, float threshold = kThreshold, double floor_hz = kFloorHz) {
    ScopedDenormalsOff dz;
    ThreadPool& pool = *ex_.pool;
    lm_.run(pool, wave, frames, mel_.p);
    stem();
    // the quarter-rate branch: mean of 4 frames, the last frame repeated up to a multiple of 4
    for (int t = 0; t < low_; ++t) {
      float* d = L_.row(t);
      const float* r[4];
      for (int k = 0; k < 4; ++k) r[k] = X_.row(std::min(4 * t + k, frames - 1));
      const __m256 q = _mm256_set1_ps(0.25f);
      for (int c = 0; c < kDim; c += 8)
        _mm256_store_ps(d + c, _mm256_mul_ps(q, _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(r[0] + c), _mm256_load_ps(r[1] + c)),
                                                              _mm256_add_ps(_mm256_load_ps(r[2] + c), _mm256_load_ps(r[3] + c)))));
    }
    for (int i = 0; i < 4; ++i) block(blk_[i], L_.p, low_);
    for (int t = 0; t < frames; ++t) {  // transposed depth-wise convolution, kernel = stride = 4
      float* d = X_.row(t);
      const float *l = L_.row(t / 4), *uw = up_w_ + (t % 4) * kDim;
      for (int c = 0; c < kDim; c += 8)
        _mm256_store_ps(d + c, _mm256_add_ps(_mm256_load_ps(d + c),
                                             _mm256_fmadd_ps(_mm256_load_ps(l + c), _mm256_load_ps(uw + c), _mm256_load_ps(up_b_ + c))));
    }
    for (int i = 4; i < 7; ++i) block(blk_[i], X_.p, frames);
    layer_norm(pool, X_, out_g_, out_s_);
    dense(out_, X_, P_, frames);
    par_range(pool, frames, 16, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        float* p = P_.row(t);
        for (int i = 0; i < kBins; i += 8) _mm256_store_ps(p + i, simd::sigmoid(_mm256_load_ps(p + i)));
        const double hz = decode(p, threshold);
        f0[t] = hz < floor_hz ? 0.0 : hz;
      }
    });
  }

 private:
  struct Block {
    float *norm = nullptr, *dw = nullptr, *db = nullptr;  // dw: [31][160]
    PackedConv f0, f2, f4;
  };

  // [8][5][3] -> [5][3][8]
  static std::vector<float> reorder_stem(const std::vector<float>& w) {
    std::vector<float> r(w.size());
    for (int c = 0; c < 8; ++c)
      for (int k = 0; k < 15; ++k) r[size_t(k) * 8 + size_t(c)] = w[size_t(c) * 15 + size_t(k)];
    return r;
  }
  PackedConv linear(const Weights& w, const std::string& n, int ic, int oc) {
    const auto m = w.get(n + ".weight", {oc, ic});
    const auto b = w.get(n + ".bias", {oc});
    return pack_generic(ar_, [&](int o, int c, int) { return m[size_t(o) * size_t(ic) + size_t(c)]; }, b.data(), nullptr, oc, ic, 1, false);
  }
  Block load_block(const Weights& w, const std::string& n) {
    Block b;
    b.norm = arena_copy(ar_, w.get(n + ".norm.weight", {kDim}));
    const auto d = w.get(n + ".depthwise_conv.weight", {kDim, 1, kKer});
    b.dw = ar_.floats(size_t(kKer) * kDim);
    for (int c = 0; c < kDim; ++c)
      for (int k = 0; k < kKer; ++k) b.dw[k * kDim + c] = d[size_t(c) * kKer + size_t(k)];
    b.db = arena_copy(ar_, w.get(n + ".depthwise_conv.bias", {kDim}));
    b.f0 = linear(w, n + ".ffn.0", kDim, 2 * kDim);
    b.f2 = linear(w, n + ".ffn.2", kDim, 2 * kDim);
    b.f4 = linear(w, n + ".ffn.4", kDim, kDim);
    return b;
  }

  static RVCN_INLINE __m256 silu(__m256 x) { return _mm256_mul_ps(x, simd::sigmoid(x)); }

  void dense(const PackedConv& pc, const Seq& src, const Seq& dst, int T, const float* add = nullptr) {
    ConvIO io;
    io.src = src.p, io.src_C = src.C, io.dst = dst.p, io.dst_C = dst.C, io.add = add, io.T = T;
    conv_run(ex_, pc, io);
  }

  void stem() {
    par_range(*ex_.pool, frames, 8, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        float* d = ST_.row(t);
        for (int f = 0; f < 64; ++f) {
          __m256 s = _mm256_load_ps(stem_b_);
          for (int i = 0; i < 5; ++i) {
            const int m = 2 * f + i - 2;
            if (m < 0 || m >= kMel) continue;
            for (int j = 0; j < 3; ++j)
              s = _mm256_fmadd_ps(_mm256_set1_ps(mel_.row(t + j - 1)[m]), _mm256_load_ps(stem_w_ + (i * 3 + j) * 8), s);
          }
          _mm256_store_ps(d + f * 8, silu(s));
        }
      }
    });
    dense(proj_, ST_, X_, frames);
    layer_norm(*ex_.pool, X_, stem_g_, stem_s_);
  }

  // value * silu(gate): [T][320] -> [T][160]
  void swiglu(int T) {
    par_range(*ex_.pool, T, 32, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const float* s = W_.row(t);
        float* d = H_.row(t);
        for (int c = 0; c < kDim; c += 8)
          _mm256_store_ps(d + c, _mm256_mul_ps(_mm256_load_ps(s + c), silu(_mm256_load_ps(s + kDim + c))));
      }
    });
  }

  // x += ffn(depthwise(rms_norm(x))), x: [T][160]
  void block(const Block& b, float* x, int T) {
    ThreadPool& pool = *ex_.pool;
    par_range(pool, T, 32, [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const float* s = x + size_t(t) * kDim;
        float* d = N_.row(t);
        __m256 e = _mm256_setzero_ps();
        for (int c = 0; c < kDim; c += 8) e = _mm256_fmadd_ps(_mm256_load_ps(s + c), _mm256_load_ps(s + c), e);
        const __m256 k = _mm256_set1_ps(1.f / std::sqrt(simd::hsum(e) / float(kDim) + 1.1920929e-07f));  // eps: that of fp32
        for (int c = 0; c < kDim; c += 8)
          _mm256_store_ps(d + c, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(s + c), k), _mm256_load_ps(b.norm + c)));
      }
    });
    // zero padding of the convolution (rows after T hold the previous, longer sequence)
    std::memset(N_.row(T), 0, sizeof(float) * size_t(kKer / 2) * kDim);
    par_range(pool, T, 8, [&](int t0, int t1) {
      for (int t = t0; t < t1; ++t) {
        const float* s = N_.row(t - kKer / 2);
        float* d = H_.row(t);
        for (int c = 0; c < kDim; c += 32) {
          __m256 a0 = _mm256_load_ps(b.db + c), a1 = _mm256_load_ps(b.db + c + 8), a2 = _mm256_load_ps(b.db + c + 16),
                 a3 = _mm256_load_ps(b.db + c + 24);
          for (int k = 0; k < kKer; ++k) {
            const float *p = s + k * kDim + c, *w = b.dw + k * kDim + c;
            a0 = _mm256_fmadd_ps(_mm256_load_ps(p), _mm256_load_ps(w), a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(p + 8), _mm256_load_ps(w + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(p + 16), _mm256_load_ps(w + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(p + 24), _mm256_load_ps(w + 24), a3);
          }
          _mm256_store_ps(d + c, a0);
          _mm256_store_ps(d + c + 8, a1);
          _mm256_store_ps(d + c + 16, a2);
          _mm256_store_ps(d + c + 24, a3);
        }
      }
    });
    dense(b.f0, H_, W_, T);
    swiglu(T);
    dense(b.f2, H_, W_, T);
    swiglu(T);
    Seq d;
    d.p = x, d.T = T, d.C = kDim;
    dense(b.f4, H_, d, T, x);
  }

  // probability-weighted mean of the bins within 4 of the highest one
  double decode(const float* p, float threshold) const {
    const int k = int(std::max_element(p, p + kBins) - p);
    if (!(p[k] > threshold)) return 0.0;
    double ps = 0, ws = 0;
    for (int i = std::max(k - 4, 0); i <= std::min(k + 4, kBins - 1); ++i) ps += double(p[i]) * cents_[i], ws += double(p[i]);
    return 10.0 * std::exp2(ps / ws / 1200.0);
  }

  Arena ar_{size_t(64) << 20, false};
  Exec ex_;
  std::vector<float*> scratch_;
  LogMel lm_;
  int low_ = 0;  // frames of the quarter-rate branch
  float *stem_w_ = nullptr, *stem_b_ = nullptr, *stem_g_ = nullptr, *stem_s_ = nullptr, *up_w_ = nullptr, *up_b_ = nullptr,
        *out_g_ = nullptr, *out_s_ = nullptr;
  PackedConv proj_, out_;
  Block blk_[7];
  Seq mel_, ST_, X_, L_, N_, H_, W_, P_;
  double cents_[kBins] = {};
};

}  // namespace rvcn
