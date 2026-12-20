// rvc-native: RMVPE pitch estimator (log-mel front end, deep U-Net, BiGRU, 360-bin salience, F0 decode).
// Clean-room implementation of the inference path.  The mathematical definition follows
// infer/rmvpe.py of the official RVC (MIT); the mel filter bank follows the published
// definition of librosa.filters.mel(htk=True, norm="slaney").  No code was copied.
// The FFT is written for this project (no third-party FFT).
//
// 2-D activations are stored as a 1-D channels-last sequence: pixel (t, f) of an H x W image is
// row t*(W+1)+f, i.e. one shared zero column separates consecutive image rows.  A 3x3
// convolution then is a 9-tap 1-D convolution with per-tap row offsets and runs on the same
// micro-kernel as everything else; the zero column is re-cleared after each convolution.
//
// Shapes are fixed at construction (number of 16 kHz samples); `infer()` allocates nothing.
#pragma once
#include "nn.hpp"

namespace rvcn {

struct RmvpeOptions {
  int samples = 4960;  // 16 kHz input length (> 512)
  bool half = true;    // keep packed weights in fp16 (checkpoint is fp16; BatchNorm stays a separate fp32 scale)
};

class Rmvpe {
 public:
  static constexpr int kMel = 128, kFft = 1024, kHop = 160, kBins = 360, kGru = 256;
  int samples = 0, frames = 0, Tm = 0;  // frames = samples/160 + 1, Tm = frames rounded up to 32
  double prof[6] = {};  // mel, encoder, intermediate, decoder, gru+fc, decode

  Rmvpe(const pth::Checkpoint& ck, const RmvpeOptions& o, ThreadPool& pool) : samples(o.samples), half_(o.half) {
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    if (samples <= kFft / 2) throw std::runtime_error("rmvpe: input too short");
    if (ck.at(ck.root).kind != pth::Kind::Dict) throw std::runtime_error("rmvpe: checkpoint root is not a dict");
    w_ = Weights{&ck, ck.root};
    frames = samples / kHop + 1;
    Tm = (frames + 31) / 32 * 32;
    build_mel();
    build_net();
    ar_.prefault();
    w_ = Weights{};
  }

  // The mel spectrogram alone (compute_mel / mel): nothing is read from a checkpoint and the network is not built.
  struct MelOnly {};
  Rmvpe(MelOnly, int n_samples, ThreadPool& pool) : samples(n_samples) {
    ex_.pool = &pool;
    if (samples <= kFft / 2) throw std::runtime_error("rmvpe: input too short");
    frames = samples / kHop + 1;
    Tm = (frames + 31) / 32 * 32;
    build_mel();
    ar_.prefault();
  }

  Exec& exec() { return ex_; }
  size_t arena_bytes() const { return ar_.bytes(); }
  const float* mel() const { return MEL_; }                  // [frames][128] log-mel of the last call
  const float* salience(int t) const { return SAL_.row(t); }  // [360] of frame t

  // wave: `samples` floats.  f0: `frames` values in Hz (0 = unvoiced).
  // Equivalent to RMVPE.infer_from_audio(wave, thred) of the official implementation.
  // ---- partial execution (used by the GPU backends, which compute the mel spectrogram on the CPU) ----
  // compute_mel fills mel(): [Tm][128] log-mel, rows >= frames are zero.
  void compute_mel(const float* wave) {
    ScopedDenormalsOff dz;
    mel_spectrogram(wave);
  }
  // encoder input BatchNorm (applied to the mel image before the first convolution)
  float input_scale() const { return in_scale_; }
  float input_shift() const { return in_shift_; }
  // F0 in Hz of one frame from its 360-bin salience (0 = unvoiced)
  static double decode(const float* salience360, float thred = 0.03f) { return decode_frame(salience360, thred); }

  void infer(const float* wave, double* f0, float thred = 0.03f) {
    ScopedDenormalsOff dz;
    double t0 = now_ms(), t1;
    auto lap = [&](int i) { t1 = now_ms(); prof[i] += t1 - t0; t0 = t1; };
    mel_spectrogram(wave);
    lap(0);
    network(lap);
    for (int t = 0; t < frames; ++t) f0[t] = decode_frame(SAL_.row(t), thred);
    lap(5);
  }

 private:
  // ============================ mel front end ============================
  void build_mel() {
    const int n2 = kFft / 2;
    win_ = ar_.floats(kFft);
    for (int n = 0; n < kFft; ++n) win_[n] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * n / kFft));
    tw_ = static_cast<double*>(ar_.raw(sizeof(double) * size_t(n2)));      // e^{-2 pi i k / 512}, k < 256
    for (int k = 0; k < n2 / 2; ++k) {
      tw_[2 * k] = std::cos(2.0 * M_PI * k / n2);
      tw_[2 * k + 1] = -std::sin(2.0 * M_PI * k / n2);
    }
    tw2_ = static_cast<double*>(ar_.raw(sizeof(double) * size_t(kFft + 2)));  // e^{-2 pi i k / 1024}, k <= 512
    for (int k = 0; k <= n2; ++k) {
      tw2_[2 * k] = std::cos(2.0 * M_PI * k / kFft);
      tw2_[2 * k + 1] = -std::sin(2.0 * M_PI * k / kFft);
    }
    rev_ = static_cast<int*>(ar_.raw(sizeof(int) * size_t(n2)));
    for (int i = 0; i < n2; ++i) {
      int r = 0;
      for (int b = 0; b < 9; ++b) r |= ((i >> b) & 1) << (8 - b);
      rev_[i] = r;
    }
    // mel filter bank: sr 16000, n_fft 1024, 128 mels, 30..8000 Hz, HTK scale, Slaney normalisation
    const int nb = n2 + 1;
    auto hz2mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    const double m0 = hz2mel(30.0), m1 = hz2mel(8000.0);
    std::vector<double> pts(kMel + 2);
    for (int i = 0; i < kMel + 2; ++i) pts[size_t(i)] = mel2hz(m0 + (m1 - m0) * i / (kMel + 1));
    mel_lo_ = static_cast<int*>(ar_.raw(sizeof(int) * kMel));
    mel_n_ = static_cast<int*>(ar_.raw(sizeof(int) * kMel));
    mel_w_ = ar_.floats(size_t(kMel) * nb);
    for (int m = 0; m < kMel; ++m) {
      int lo = nb, hi = -1;
      for (int k = 0; k < nb; ++k) {
        const double f = 16000.0 * k / kFft;
        const double lower = (f - pts[size_t(m)]) / (pts[size_t(m) + 1] - pts[size_t(m)]);
        const double upper = (pts[size_t(m) + 2] - f) / (pts[size_t(m) + 2] - pts[size_t(m) + 1]);
        double v = lower < upper ? lower : upper;
        if (v < 0) v = 0;
        v *= 2.0 / (pts[size_t(m) + 2] - pts[size_t(m)]);
        mel_w_[size_t(m) * nb + k] = float(v);
        if (v > 0) {
          if (k < lo) lo = k;
          hi = k;
        }
      }
      mel_lo_[m] = lo <= hi ? lo : 0;
      mel_n_[m] = lo <= hi ? hi - lo + 1 : 0;
    }
    MEL_ = ar_.floats(size_t(Tm) * kMel);
  }

  // |rfft| of one windowed frame (1024 real samples) through a 512-point complex FFT.
  void frame_mag(const float* wave, int frame, double* z, float* mag) {
    const int n2 = kFft / 2;
    const int base = frame * kHop - n2;
    for (int n = 0; n < kFft; ++n) {
      int idx = base + n;
      if (idx < 0) idx = -idx;
      if (idx >= samples) idx = 2 * (samples - 1) - idx;
      const double v = double(wave[idx]) * double(win_[n]);
      const int j = rev_[n >> 1];
      z[2 * j + (n & 1)] = v;  // z[j] = x[2m] + i x[2m+1], bit-reversed
    }
    for (int len = 2; len <= n2; len <<= 1) {
      const int half = len >> 1, step = n2 / len;
      for (int i = 0; i < n2; i += len)
        for (int k = 0; k < half; ++k) {
          const double wr = tw_[2 * k * step], wi = tw_[2 * k * step + 1];
          double* a = z + 2 * (i + k);
          double* b = z + 2 * (i + k + half);
          const double tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
          b[0] = a[0] - tr;
          b[1] = a[1] - ti;
          a[0] += tr;
          a[1] += ti;
        }
    }
    // X[k] = (Z[k] + conj(Z[N/2-k]))/2 + e^{-2 pi i k/N} * (Z[k] - conj(Z[N/2-k])) / (2i)
    for (int k = 0; k <= n2; ++k) {
      const int ka = k & (n2 - 1), kb = (n2 - k) & (n2 - 1);
      const double ar = z[2 * ka], ai = z[2 * ka + 1], br = z[2 * kb], bi = -z[2 * kb + 1];
      const double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);          // even part spectrum
      const double dr = 0.5 * (ar - br), di = 0.5 * (ai - bi);          // (Z - conj Z')/2
      const double orr = di, oi = -dr;                                  // divide by i
      const double wr = tw2_[2 * k], wi = tw2_[2 * k + 1];
      const double xr = er + orr * wr - oi * wi, xi = ei + orr * wi + oi * wr;
      mag[k] = float(std::sqrt(xr * xr + xi * xi));
    }
  }

  void mel_spectrogram(const float* wave) {
    const int nb = kFft / 2 + 1;
    par_range(*ex_.pool, frames, 4, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        alignas(64) double z[kFft];
        alignas(64) float mag[kFft / 2 + 8];
        frame_mag(wave, t, z, mag);
        float* out = MEL_ + size_t(t) * kMel;
        for (int m = 0; m < kMel; ++m) {
          const float* wv = mel_w_ + size_t(m) * nb + mel_lo_[m];
          const float* mg = mag + mel_lo_[m];
          float s = 0.f;
          for (int k = 0; k < mel_n_[m]; ++k) s += wv[k] * mg[k];
          out[m] = std::log(s < 1e-5f ? 1e-5f : s);
        }
      }
    });
    for (int t = frames; t < Tm; ++t) std::memset(MEL_ + size_t(t) * kMel, 0, sizeof(float) * kMel);
  }

  // ============================ network ============================
  struct Grid {
    int H = 0, W = 0;
    int stride() const { return W + 1; }
    int rows() const { return H * (W + 1); }
    int n() const { return H * (W + 1) - 1; }
  };
  struct Block {
    PackedConv c1, c2, sc;
    bool has_sc = false;
  };
  struct Level {
    Grid g;
    int in = 0, out = 0;
    Block enc[4], dec[4];
    PackedConv up;  // decoder transposed conv producing this level's grid (input grid = next level)
    Seq PIN, B1, CAT, D, TMP;
  };

  static Seq image(Arena& ar, const Grid& g, int C) { return Seq::make(ar, g.rows(), C, g.W + 2); }

  struct Bn {
    std::vector<float> scale, shift;
  };
  Bn bn(const std::string& p, int c) const {
    const auto g = w_.get(p + ".weight", {c}), b = w_.get(p + ".bias", {c});
    const auto m = w_.get(p + ".running_mean", {c}), v = w_.get(p + ".running_var", {c});
    Bn r;
    r.scale.resize(size_t(c));
    r.shift.resize(size_t(c));
    for (int i = 0; i < c; ++i) {
      const double s = double(g[size_t(i)]) / std::sqrt(double(v[size_t(i)]) + 1e-5);
      r.scale[size_t(i)] = float(s);
      r.shift[size_t(i)] = float(double(b[size_t(i)]) - double(m[size_t(i)]) * s);
    }
    return r;
  }
  const int* koff3(const Grid& g) {
    int* k = static_cast<int*>(ar_.raw(sizeof(int) * 9));
    for (int i = 0; i < 9; ++i) k[i] = (i / 3 - 1) * g.stride() + (i % 3 - 1);
    return k;
  }
  // 3x3 conv (no bias) + folded BatchNorm
  PackedConv conv_bn(const std::string& pc, const std::string& pb, int oc, int ic, const Grid& g) {
    const auto cw = w_.get(pc + ".weight", {oc, ic, 3, 3});
    const Bn b = bn(pb, oc);
    // A one-row image (H == 1, e.g. the bottleneck of the 32-frame rolling window) only ever sees
    // zero padding through the ky = 0 and ky = 2 taps: those two thirds of the weights are dropped.
    const int K = g.H == 1 ? 3 : 9, kb = g.H == 1 ? 3 : 0;
    PackedConv c = pack_generic(
        ar_, [&](int o, int ci, int k) { return cw[(size_t(o) * ic + ci) * 9 + kb + k]; }, b.shift.data(),
        b.scale.data(), oc, ic, K, half_ && ic >= 16);
    if (K == 9) {
      c.sub[0].koff = koff3(g);
    } else {
      int* k = static_cast<int*>(ar_.raw(sizeof(int) * 3));
      k[0] = -1; k[1] = 0; k[2] = 1;
      c.sub[0].koff = k;
    }
    return c;
  }
  Block block(const std::string& p, int in, int out, const Grid& g) {
    Block b;
    b.c1 = conv_bn(p + ".conv.0", p + ".conv.1", out, in, g);
    b.c2 = conv_bn(p + ".conv.3", p + ".conv.4", out, out, g);
    if (in != out) {
      const auto sw = w_.get(p + ".shortcut.weight", {out, in, 1, 1});
      const auto sb = w_.get(p + ".shortcut.bias", {out});
      b.sc = pack_conv(ar_, sw.data(), sb.data(), nullptr, out, in, 1, 1, 1, 0, half_ && in >= 16);
      b.has_sc = true;
    }
    return b;
  }

  void build_net() {
    {
      const Bn b = bn("unet.encoder.bn", 1);
      in_scale_ = b.scale[0];
      in_shift_ = b.shift[0];
    }
    Grid g{Tm, kMel};
    int in = 1, out = 16;
    for (int i = 0; i < 5; ++i) {
      Level& L = lv_[i];
      L.g = g;
      L.in = in;
      L.out = out;
      const std::string p = "unet.encoder.layers." + std::to_string(i) + ".conv.";
      for (int b = 0; b < 4; ++b) L.enc[b] = block(p + std::to_string(b), b == 0 ? in : out, out, g);
      L.PIN = image(ar_, g, in < 16 ? 16 : in);
      L.B1 = image(ar_, g, out);
      L.CAT = image(ar_, g, 2 * out);
      L.D = image(ar_, g, out);
      in = out;
      out *= 2;
      g.H /= 2;
      g.W /= 2;
    }
    gi_ = g;  // intermediate grid
    for (int l = 0; l < 4; ++l)
      for (int b = 0; b < 4; ++b)
        mid_[l][b] = block("unet.intermediate.layers." + std::to_string(l) + ".conv." + std::to_string(b),
                           l == 0 && b == 0 ? 256 : 512, 512, g);
    MIN_ = image(ar_, g, 256);
    MX_ = image(ar_, g, 512);
    MB_ = image(ar_, g, 512);
    // decoder: layer j produces level i = 4 - j
    for (int j = 0; j < 5; ++j) {
      const int i = 4 - j;
      Level& L = lv_[i];
      const int oc = L.out, ic = 2 * oc;
      const Grid gs = i == 4 ? gi_ : lv_[i + 1].g;  // input grid
      const std::string p = "unet.decoder.layers." + std::to_string(j);
      const auto tw = w_.get(p + ".conv1.0.weight", {ic, oc, 3, 3});
      const Bn b = bn(p + ".conv1.1", oc);
      // 4 output phases (py, px); phase channels are blocks [phase*oc, (phase+1)*oc)
      PackedConv& u = L.up;
      u.ic = ic;
      u.oc = 4 * oc;
      u.nob = oc / 16;
      u.nsub = 4;
      u.half = half_;
      float* bias = ar_.floats(size_t(4) * oc);
      float* scale = ar_.floats(size_t(4) * oc);
      for (int ph = 0; ph < 4; ++ph) {
        std::memcpy(bias + size_t(ph) * oc, b.shift.data(), sizeof(float) * size_t(oc));
        std::memcpy(scale + size_t(ph) * oc, b.scale.data(), sizeof(float) * size_t(oc));
        const int py = ph >> 1, px = ph & 1;
        // y = 2*iy - 1 + ky: even y -> (ky=1, dy=0); odd y -> (ky=0, dy=+1), (ky=2, dy=0)
        int kys[2], dys[2], nky, kxs[2], dxs[2], nkx;
        if (py == 0) { nky = 1; kys[0] = 1; dys[0] = 0; }
        else if (gs.H == 1) { nky = 1; kys[0] = 2; dys[0] = 0; }  // the row below a one-row image is padding
        else { nky = 2; kys[0] = 0; dys[0] = 1; kys[1] = 2; dys[1] = 0; }
        if (px == 0) { nkx = 1; kxs[0] = 1; dxs[0] = 0; }
        else { nkx = 2; kxs[0] = 0; dxs[0] = 1; kxs[1] = 2; dxs[1] = 0; }
        const int K = nky * nkx;
        int* koff = static_cast<int*>(ar_.raw(sizeof(int) * 4));
        const size_t n = size_t(oc) * ic * K;
        float* f = half_ ? nullptr : ar_.floats(n);
        uint16_t* h = half_ ? static_cast<uint16_t*>(ar_.raw(n * 2)) : nullptr;
        for (int a = 0; a < nky; ++a)
          for (int c = 0; c < nkx; ++c) {
            const int k = a * nkx + c;
            koff[k] = dys[a] * gs.stride() + dxs[c];
            for (int o2 = 0; o2 < oc; ++o2)
              for (int ci = 0; ci < ic; ++ci) {
                const float v = tw[((size_t(ci) * oc + o2) * 3 + kys[a]) * 3 + kxs[c]];
                const size_t idx = ((size_t(o2 / 16) * K + k) * ic + ci) * 16 + (o2 % 16);
                if (half_) simd::float_to_half(&v, h + idx, 1);
                else f[idx] = v;
              }
          }
        auto& s = u.sub[ph];
        s.w = half_ ? static_cast<const void*>(h) : static_cast<const void*>(f);
        s.K = K;
        s.koff = koff;
        s.ob_off = ph * (oc / 16);
      }
      u.bias = bias;
      u.scale = scale;
      L.TMP = image(ar_, gs, 4 * oc);
      for (int bb = 0; bb < 4; ++bb)
        L.dec[bb] = block(p + ".conv2." + std::to_string(bb), bb == 0 ? 2 * oc : oc, oc, L.g);
    }
    {
      const auto cw = w_.get("cnn.weight", {3, 16, 3, 3});
      const auto cb = w_.get("cnn.bias", {3});
      cnn_ = pack_generic(
          ar_, [&](int o, int ci, int k) { return cw[(size_t(o) * 16 + ci) * 9 + k]; }, cb.data(), nullptr, 3, 16, 9,
          false);
      cnn_.sub[0].koff = koff3(lv_[0].g);
      OUT_ = image(ar_, lv_[0].g, 16);
    }
    // BiGRU: input projections of both directions fused into one 384 -> 1536 linear layer
    {
      std::vector<float> wi, bi;
      for (const char* sfx : {"", "_reverse"}) {
        const auto a = w_.get(std::string("fc.0.gru.weight_ih_l0") + sfx, {3 * kGru, 3 * kMel});
        const auto b = w_.get(std::string("fc.0.gru.bias_ih_l0") + sfx, {3 * kGru});
        wi.insert(wi.end(), a.begin(), a.end());
        bi.insert(bi.end(), b.begin(), b.end());
      }
      gru_in_ = pack_conv(ar_, wi.data(), bi.data(), nullptr, 6 * kGru, 3 * kMel, 1, 1, 1, 0, half_);
      for (int d = 0; d < 2; ++d) {
        const char* sfx = d ? "_reverse" : "";
        whh_[d] = arena_copy(ar_, w_.get(std::string("fc.0.gru.weight_hh_l0") + sfx, {3 * kGru, kGru}));
        bhh_[d] = arena_copy(ar_, w_.get(std::string("fc.0.gru.bias_hh_l0") + sfx, {3 * kGru}));
        gh_[d] = ar_.floats(3 * kGru);
        hst_[d] = ar_.floats(kGru);
      }
      G_ = Seq::make(ar_, Tm, 3 * kMel, 0);
      GI_ = Seq::make(ar_, Tm, 6 * kGru, 0);
      H_ = Seq::make(ar_, Tm, 2 * kGru, 0);
      const auto fw = w_.get("fc.1.weight", {kBins, 2 * kGru});
      const auto fb = w_.get("fc.1.bias", {kBins});
      fc_ = pack_generic(
          ar_, [&](int o, int ci, int) { return fw[size_t(o) * 2 * kGru + ci]; }, fb.data(), nullptr, kBins,
          2 * kGru, 1, false);
      SAL_ = Seq::make(ar_, Tm, fc_.oc, 0);
    }
  }

  void zero_cols(float* p, int C, int nch, const Grid& g) {
    for (int t = 0; t + 1 < g.H; ++t)
      std::memset(p + (ptrdiff_t(t) * g.stride() + g.W) * C, 0, sizeof(float) * size_t(nch));
  }
  void run(const PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, const float* add,
           const Grid& g, Post post) {
    ConvIO io;
    io.src = src; io.src_C = src_C; io.dst = dst; io.dst_C = dst_C; io.add = add; io.T = g.n();
    io.post = post; io.post_first = true;
    conv_run(ex_, pc, io);
    zero_cols(dst, dst_C, pc.oc, g);
  }
  // x (src) -> dst; when the block keeps the channel count, src == dst (in place).
  void run_block(const Block& b, const float* src, int src_C, float* dst, int dst_C, const Seq& B1, const Grid& g) {
    run(b.c1, src, src_C, B1.p, B1.C, nullptr, g, Post::Relu);
    if (b.has_sc) run(b.sc, src, src_C, dst, dst_C, nullptr, g, Post::None);
    run(b.c2, B1.p, B1.C, dst, dst_C, dst, g, Post::Relu);
  }

  template <class Lap>
  void network(Lap&& lap) {
    ThreadPool& pool = *ex_.pool;
    // input image with the encoder BatchNorm applied
    {
      const Level& L = lv_[0];
      par_range(pool, Tm, 8, [&](int a, int b) {
        for (int t = a; t < b; ++t) {
          float* r = L.PIN.row(t * L.g.stride());
          const float* m = MEL_ + size_t(t) * kMel;
          for (int f = 0; f < kMel; ++f) r[size_t(f) * L.PIN.C] = m[f] * in_scale_ + in_shift_;
        }
      });
    }
    for (int i = 0; i < 5; ++i) {
      Level& L = lv_[i];
      float* X = L.CAT.p + L.out;  // skip tensor lives in the upper half of the concat buffer
      const int XC = 2 * L.out;
      run_block(L.enc[0], L.PIN.p, L.PIN.C, X, XC, L.B1, L.g);
      for (int b = 1; b < 4; ++b) run_block(L.enc[b], X, XC, X, XC, L.B1, L.g);
      // 2x2 average pool -> next level input
      const Grid gn{L.g.H / 2, L.g.W / 2};
      const Seq& N = i == 4 ? MIN_ : lv_[i + 1].PIN;
      const int C = L.out;
      par_range(pool, gn.H, 1, [&](int a, int b) {
        const __m256 q = _mm256_set1_ps(0.25f);
        for (int t = a; t < b; ++t)
          for (int f = 0; f < gn.W; ++f) {
            const float* s0 = X + (ptrdiff_t(2 * t) * L.g.stride() + 2 * f) * XC;
            const float* s1 = s0 + ptrdiff_t(L.g.stride()) * XC;
            float* d = N.row(t * gn.stride() + f);
            for (int c = 0; c < C; c += 8) {
              const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(s0 + XC + c)),
                                             _mm256_add_ps(_mm256_loadu_ps(s1 + c), _mm256_loadu_ps(s1 + XC + c)));
              _mm256_store_ps(d + c, _mm256_mul_ps(s, q));
            }
          }
      });
    }
    lap(1);
    run_block(mid_[0][0], MIN_.p, 256, MX_.p, 512, MB_, gi_);
    for (int l = 0; l < 4; ++l)
      for (int b = (l == 0 ? 1 : 0); b < 4; ++b) run_block(mid_[l][b], MX_.p, 512, MX_.p, 512, MB_, gi_);
    lap(2);
    const Seq* x = &MX_;
    for (int j = 0; j < 5; ++j) {
      const int i = 4 - j;
      Level& L = lv_[i];
      const Grid gs = i == 4 ? gi_ : lv_[i + 1].g;
      const int oc = L.out;
      ConvIO io;
      io.src = x->p; io.src_C = x->C; io.dst = L.TMP.p; io.dst_C = 4 * oc; io.T = gs.n();
      io.post = Post::Relu;
      conv_run(ex_, L.up, io);
      // pixel shuffle into the lower half of the concat buffer
      par_range(pool, gs.H, 1, [&](int a, int b) {
        for (int t = a; t < b; ++t)
          for (int f = 0; f < gs.W; ++f) {
            const float* s = L.TMP.row(t * gs.stride() + f);
            for (int ph = 0; ph < 4; ++ph) {
              float* d = L.CAT.row((2 * t + (ph >> 1)) * L.g.stride() + 2 * f + (ph & 1));
              std::memcpy(d, s + size_t(ph) * oc, sizeof(float) * size_t(oc));
            }
          }
      });
      run_block(L.dec[0], L.CAT.p, 2 * oc, L.D.p, oc, L.B1, L.g);
      for (int b = 1; b < 4; ++b) run_block(L.dec[b], L.D.p, oc, L.D.p, oc, L.B1, L.g);
      x = &L.D;
    }
    lap(3);
    const Grid& g0 = lv_[0].g;
    run(cnn_, lv_[0].D.p, 16, OUT_.p, 16, nullptr, g0, Post::None);
    par_range(pool, Tm, 8, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        float* gr = G_.row(t);
        for (int f = 0; f < kMel; ++f) {
          const float* s = OUT_.row(t * g0.stride() + f);
          gr[f] = s[0];
          gr[kMel + f] = s[1];
          gr[2 * kMel + f] = s[2];
        }
      }
    });
    ConvIO io;
    io.src = G_.p; io.src_C = G_.C; io.dst = GI_.p; io.dst_C = GI_.C; io.T = Tm;
    conv_run(ex_, gru_in_, io);
    pool.parallel(2, [&](int d, int) { gru_dir(d); });
    io.src = H_.p; io.src_C = H_.C; io.dst = SAL_.p; io.dst_C = SAL_.C; io.T = Tm;
    conv_run(ex_, fc_, io);
    {
      const size_t n = size_t(Tm) * SAL_.C;
      for (size_t k = 0; k < n; k += 8) _mm256_store_ps(SAL_.p + k, simd::sigmoid(_mm256_load_ps(SAL_.p + k)));
    }
    lap(4);
  }

  void gru_dir(int d) {
    float* h = hst_[d];
    float* gh = gh_[d];
    const float* W = whh_[d];
    const float* bh = bhh_[d];
    std::memset(h, 0, sizeof(float) * kGru);
    for (int s = 0; s < Tm; ++s) {
      const int t = d ? Tm - 1 - s : s;
      const float* gi = GI_.row(t) + d * 3 * kGru;
      for (int o = 0; o < 3 * kGru; o += 4) {  // 4 dot products at a time
        const float* w0 = W + size_t(o) * kGru;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int c = 0; c < kGru; c += 8) {
          const __m256 hv = _mm256_load_ps(h + c);
          a0 = _mm256_fmadd_ps(hv, _mm256_load_ps(w0 + c), a0);
          a1 = _mm256_fmadd_ps(hv, _mm256_load_ps(w0 + kGru + c), a1);
          a2 = _mm256_fmadd_ps(hv, _mm256_load_ps(w0 + 2 * kGru + c), a2);
          a3 = _mm256_fmadd_ps(hv, _mm256_load_ps(w0 + 3 * kGru + c), a3);
        }
        gh[o] = simd::hsum(a0) + bh[o];
        gh[o + 1] = simd::hsum(a1) + bh[o + 1];
        gh[o + 2] = simd::hsum(a2) + bh[o + 2];
        gh[o + 3] = simd::hsum(a3) + bh[o + 3];
      }
      float* out = H_.row(t) + d * kGru;
      const __m256 one = _mm256_set1_ps(1.0f);
      for (int c = 0; c < kGru; c += 8) {
        const __m256 r = simd::sigmoid(_mm256_add_ps(_mm256_loadu_ps(gi + c), _mm256_load_ps(gh + c)));
        const __m256 z = simd::sigmoid(_mm256_add_ps(_mm256_loadu_ps(gi + kGru + c), _mm256_load_ps(gh + kGru + c)));
        const __m256 n = simd::tanh(
            _mm256_fmadd_ps(r, _mm256_load_ps(gh + 2 * kGru + c), _mm256_loadu_ps(gi + 2 * kGru + c)));
        const __m256 hn = _mm256_fmadd_ps(z, _mm256_load_ps(h + c), _mm256_mul_ps(_mm256_sub_ps(one, z), n));
        _mm256_store_ps(out + c, hn);
      }
      std::memcpy(h, out, sizeof(float) * kGru);
    }
  }

  // official to_local_average_cents + decode for one frame
  static double decode_frame(const float* s, float thred) {
    int c = 0;
    float mx = s[0];
    for (int i = 1; i < kBins; ++i)
      if (s[i] > mx) {
        mx = s[i];
        c = i;
      }
    if (!(mx > thred)) return 0.0;
    double ps = 0, ws = 0;
    for (int i = c - 4; i <= c + 4; ++i) {
      if (i < 0 || i >= kBins) continue;
      ps += double(s[i]) * (20.0 * i + 1997.3794084376191);
      ws += double(s[i]);
    }
    const double cents = ps / ws;
    const double f = 10.0 * std::pow(2.0, cents / 1200.0);
    return f == 10.0 ? 0.0 : f;
  }

  Arena ar_{size_t(1) << 30, std::getenv("RVCN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  std::vector<float*> scratch_;
  Weights w_;
  bool half_ = false;
  // mel
  float *win_ = nullptr, *mel_w_ = nullptr, *MEL_ = nullptr;
  double *tw_ = nullptr, *tw2_ = nullptr;
  int *rev_ = nullptr, *mel_lo_ = nullptr, *mel_n_ = nullptr;
  // net
  float in_scale_ = 1.f, in_shift_ = 0.f;
  Level lv_[5];
  Grid gi_;
  Block mid_[4][4];
  Seq MIN_, MX_, MB_, OUT_, G_, GI_, H_, SAL_;
  PackedConv cnn_, gru_in_, fc_;
  const float *whh_[2] = {}, *bhh_[2] = {};
  float *gh_[2] = {}, *hst_[2] = {};
};

}  // namespace rvcn
