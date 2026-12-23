// rvc-native: causal HuBERT base, computed incrementally (lite mode 2 of the core API).
// The network is HuBERT base (hubert.hpp) restricted to the past: the self-attention of frame i sees the frames
// i - left .. i, and the positional convolution has only the taps at input offsets -64 .. 0.  Its weights are distilled
// from a regular model (ContentVec); frame i stands for frame i of that model.  File: tools/make_causal_hubert.py.
//
// Nothing a frame depends on lies in the future, so a frame is computed once, when its last input sample arrives, and
// never again: feed() computes the frames completed by the new samples and keeps what later frames need
//   - feature extractor: the input rows of each convolution that the next output still reads
//   - positional convolution: its last 64 input rows
//   - encoder layers: the keys and values of the last `left` frames
// The result is the one a single pass over the whole stream gives (up to rounding: the tiles of the convolution
// kernel depend on how many frames are computed together).
//
// Normalisation of the first convolution (GroupNorm: per channel over time).  The regular model takes the statistics
// of the whole input; here every row (5 ms hop) is normalised with the statistics of the rows up to itself within
// about the last 4 s (200 blocks of 64 rows, the current block included as far as it goes):
//   - rows whose input samples are all zero are not counted (digital silence carries no level)
//   - the variance is not taken below kFloor times its decaying peak (half-life kPeakHalfLife), per channel: after a
//     pause the level of the speech before it still holds, so faint noise is not raised to speech level and the
//     first sounds after the pause are not overdriven.
//
// Everything is allocated at construction; feed() allocates nothing.
#pragma once
#include "hubert.hpp"

namespace rvcn {

struct CausalHubertOptions {
  int block_samples = 1280;  // usual number of samples per feed() (sizes the work buffers; any count is accepted)
  int keep_frames = 64;      // the newest frames that stay readable
  bool half = true;          // keep packed weights in fp16
};

// The weights of a causal HuBERT file.
inline Weights causal_hubert_weights(const pth::Checkpoint& ck) {
  if (ck.at(ck.root).kind == pth::Kind::Dict && ck.get(ck.root, "causal.left_context") >= 0 &&
      ck.get(ck.root, "encoder.pos_conv_embed.conv.weight") >= 0)
    return Weights{&ck, ck.root, &hubert_hf_name};
  throw std::runtime_error("causal hubert: not a causal HuBERT file (see tools/make_causal_hubert.py)");
}

class CausalHubert {
 public:
  static constexpr int kC = 512, kD = 768, kF = 3072, kHeads = 12, kLayers = 12, kPosG = 16;
  static constexpr int kNormBlock = 64, kNormBlocks = 200;
  static constexpr double kFloor = 0.5, kPeakHalfLife = 30.0;  // seconds
  int left = 0;         // attention: frames of left context
  double prof[5] = {};  // conv feature extractor, projection, pos_conv, attention blocks, ffn blocks

  CausalHubert(const pth::Checkpoint& ck, const CausalHubertOptions& o, ThreadPool& pool) {
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    ex_.tap_outer_bytes = 8000;
    ex_.ic_chunk = 128;
    ex_.tb_bytes = 65536;
    const Weights w = causal_hubert_weights(ck);
    {
      const pth::Tensor& t = w.tensor("causal.left_context");
      int64_t v = 0;
      if (t.dtype != pth::DType::I64 || t.numel != 1) throw std::runtime_error("causal hubert: bad causal.left_context");
      std::memcpy(&v, t.data, sizeof v);
      if (v < 1 || v > 3000) throw std::runtime_error("causal hubert: left context out of range");
      left = int(v);
    }
    step_ = o.block_samples < 320 ? 320 : o.block_samples > 1920 ? 1920 : o.block_samples;
    max_frames_ = step_ / 320 + 2;
    keep_ = o.keep_frames < 1 ? 1 : o.keep_frames;
    // ---- conv feature extractor ----
    int hop = 1;
    for (int i = 0; i < 7; ++i) {
      const int ic = i == 0 ? 1 : kC;
      const auto cw = w.get("feature_extractor.conv_layers." + std::to_string(i) + ".0.weight", {kC, ic, kKs[i]});
      fe_[i] = pack_conv(ar_, cw.data(), nullptr, nullptr, kC, ic, kKs[i], kSt[i], 1, 0, o.half && i > 0);
      hop *= kSt[i];
      cap_[i + 1] = step_ / hop + 6;
      in_[i + 1] = Seq::make(ar_, cap_[i + 1], kC, 0);
    }
    sbuf_ = ar_.floats(size_t(step_) + 16);
    gn_g_ = arena_copy(ar_, w.get("feature_extractor.conv_layers.0.2.weight", {kC}));
    gn_b_ = arena_copy(ar_, w.get("feature_extractor.conv_layers.0.2.bias", {kC}));
    st_ = static_cast<double*>(ar_.raw(sizeof(double) * kC * 5));
    floor_ = static_cast<double*>(ar_.raw(sizeof(double) * kC));
    ring_ = static_cast<double*>(ar_.raw(sizeof(double) * 2 * kC * kNormBlocks));
    ring_n_ = static_cast<int32_t*>(ar_.raw(sizeof(int32_t) * kNormBlocks));
    row_inv_ = static_cast<double*>(ar_.raw(sizeof(double) * size_t(cap_[1])));
    row_nz_ = static_cast<uint8_t*>(ar_.raw(size_t(cap_[1])));
    norm_tmp_ = ar_.floats(size_t(2 * kC));
    ln0_g_ = arena_copy(ar_, w.get("layer_norm.weight", {kC}));
    ln0_b_ = arena_copy(ar_, w.get("layer_norm.bias", {kC}));
    {
      const auto pw = w.get("post_extract_proj.weight", {kD, kC});
      const auto pb = w.get("post_extract_proj.bias", {kD});
      proj_ = pack_conv(ar_, pw.data(), pb.data(), nullptr, kD, kC, 1, 1, 1, 0, o.half);
    }
    // ---- positional convolution (groups = 16): tap k reads the input row t - (K - 1) + k ----
    {
      const int gc = kD / kPosG;  // 48
      const pth::Tensor& pt = w.tensor("encoder.pos_conv.0.weight");
      if (pt.shape.size() != 3 || pt.shape[0] != kD || pt.shape[1] != gc || pt.shape[2] < 1 || pt.shape[2] > 128)
        throw std::runtime_error("causal hubert: unexpected shape of the positional convolution");
      const int K = int(pt.shape[2]);
      const auto v = w.get("encoder.pos_conv.0.weight");
      const auto b = w.get("encoder.pos_conv.0.bias", {kD});
      pos_hist_ = K - 1;
      pos_.ic = gc;
      pos_.oc = gc;
      pos_.nob = gc / 16;
      pos_.nsub = kPosG;
      for (int gi = 0; gi < kPosG; ++gi) {
        float* f = ar_.floats(size_t(gc) * gc * K);
        for (int o2 = 0; o2 < gc; ++o2)
          for (int k = 0; k < K; ++k)
            for (int c = 0; c < gc; ++c)
              f[((size_t(o2 / 16) * K + k) * gc + c) * 16 + (o2 % 16)] = v[(size_t(gi * gc + o2) * gc + c) * K + k];
        auto& s = pos_.sub[gi];
        s.w = f;
        s.K = K;
        s.x_0 = -(K - 1);
        s.c_off = gi * gc;
        s.ob_off = gi * (gc / 16);
      }
      pos_.bias = arena_copy(ar_, b);
      pos_.macs_per_t = uint64_t(kD) * gc * K;
    }
    enc_g_ = arena_copy(ar_, w.get("encoder.layer_norm.weight", {kD}));
    enc_b_ = arena_copy(ar_, w.get("encoder.layer_norm.bias", {kD}));
    // ---- transformer ----
    ring_rows_ = left + max_frames_;
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      Layer& L = layers_[l];
      std::vector<float> qw, qb;
      for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}) {
        const auto a = w.get(p + n + ".weight", {kD, kD});
        const auto bb = w.get(p + n + ".bias", {kD});
        qw.insert(qw.end(), a.begin(), a.end());
        qb.insert(qb.end(), bb.begin(), bb.end());
      }
      L.qkv = pack_conv(ar_, qw.data(), qb.data(), nullptr, 3 * kD, kD, 1, 1, 1, 0, o.half);
      L.out = lin(w, p + "self_attn.out_proj", kD, kD, o.half);
      L.fc1 = lin(w, p + "fc1", kF, kD, o.half);
      L.fc2 = lin(w, p + "fc2", kD, kF, o.half);
      L.g1 = arena_copy(ar_, w.get(p + "self_attn_layer_norm.weight", {kD}));
      L.b1 = arena_copy(ar_, w.get(p + "self_attn_layer_norm.bias", {kD}));
      L.g2 = arena_copy(ar_, w.get(p + "final_layer_norm.weight", {kD}));
      L.b2 = arena_copy(ar_, w.get(p + "final_layer_norm.bias", {kD}));
      L.k = ar_.floats(size_t(ring_rows_) * kD);
      L.v = ar_.floats(size_t(ring_rows_) * kD);
    }
    PH_ = Seq::make(ar_, pos_hist_ + max_frames_, kD, 0);
    X_ = Seq::make(ar_, max_frames_, kD, 0);
    POS_ = Seq::make(ar_, max_frames_, kD, 0);
    QKV_ = Seq::make(ar_, max_frames_, 3 * kD, 0);
    ATT_ = Seq::make(ar_, max_frames_, kD, 0);
    F_ = Seq::make(ar_, max_frames_, kF, 0);
    Tp_ = (left + 1 + 7) / 8 * 8;
    P_ = ar_.floats(size_t(pool.threads()) * Tp_);
    out_rows_ = keep_ + max_frames_;
    OUT_ = ar_.floats(size_t(out_rows_) * kD);
    ar_.prefault();
    reset();
  }

  size_t arena_bytes() const { return ar_.bytes(); }
  int64_t samples() const { return samples_; }  // fed since the last reset()
  int64_t frames() const { return frames_; }    // complete since the last reset(): frame i covers the samples [320 i, 320 i + 400)
  // Feature of frame i [768], 64-byte aligned; i within the newest keep_frames frames.
  const float* frame(int64_t i) const { return OUT_ + size_t(i % out_rows_) * kD; }

  // Forgets the stream: the next sample fed is sample 0.
  void reset() {
    samples_ = frames_ = rows0_ = 0;
    ns_ = 0;
    for (int i = 0; i < 8; ++i) have_[i] = 0;
    std::memset(st_, 0, sizeof(double) * kC * 5);
    std::memset(floor_, 0, sizeof(double) * kC);
    std::memset(ring_, 0, sizeof(double) * 2 * kC * kNormBlocks);
    std::memset(ring_n_, 0, sizeof(int32_t) * kNormBlocks);
    win_n_ = blk_n_ = 0;
    std::memset(PH_.p, 0, sizeof(float) * size_t(pos_hist_) * kD);
  }

  // Appends n samples (16 kHz, any alignment) and computes the frames they complete.
  void feed(const float* x, int n) {
    ScopedDenormalsOff dz;
    while (n > 0) {
      const int m = n < step_ ? n : step_;
      step(x, m);
      x += m;
      n -= m;
    }
  }

 private:
  static constexpr int kKs[7] = {10, 3, 3, 3, 3, 2, 2}, kSt[7] = {5, 2, 2, 2, 2, 2, 2};
  struct Layer {
    PackedConv qkv, out, fc1, fc2;
    const float *g1, *b1, *g2, *b2;
    float *k, *v;  // [ring_rows_][768]: frame j at row j % ring_rows_
  };

  PackedConv lin(const Weights& w, const std::string& p, int out, int in, bool half) {
    const auto a = w.get(p + ".weight", {out, in});
    const auto b = w.get(p + ".bias", {out});
    return pack_conv(ar_, a.data(), b.data(), nullptr, out, in, 1, 1, 1, 0, half);
  }

  void gelu_rows(float* p, size_t n) {
    par_range(*ex_.pool, int(n / 8), 256, [&](int a, int b) {
      for (int i = a; i < b; ++i) _mm256_store_ps(p + 8 * i, simd::gelu(_mm256_load_ps(p + 8 * i)));
    });
  }

  void step(const float* x, int m) {
    double t0 = now_ms(), t1;
    auto lap = [&](int i) { t1 = now_ms(); prof[i] += t1 - t0; t0 = t1; };
    std::memcpy(sbuf_ + ns_, x, sizeof(float) * size_t(m));
    ns_ += m;
    samples_ += m;
    ConvIO io;
    io.dst_C = kC;
    int n = ns_ >= kKs[0] ? (ns_ - kKs[0]) / kSt[0] + 1 : 0;
    if (n > 0) {
      float* y = in_[1].row(have_[1]);
      io.src = sbuf_; io.src_C = 1; io.dst = y; io.T = n;
      conv_run(ex_, fe_[0], io);
      norm_gelu(y, n);
      have_[1] += n;
      ns_ -= n * kSt[0];
      std::memmove(sbuf_, sbuf_ + n * kSt[0], sizeof(float) * size_t(ns_));
    }
    for (int i = 1; i < 7; ++i) {
      n = have_[i] >= kKs[i] ? (have_[i] - kKs[i]) / kSt[i] + 1 : 0;
      if (n == 0) continue;
      float* y = in_[i + 1].row(have_[i + 1]);
      io.src = in_[i].p; io.src_C = kC; io.dst = y; io.T = n;
      conv_run(ex_, fe_[i], io);
      gelu_rows(y, size_t(n) * kC);
      have_[i + 1] += n;
      have_[i] -= n * kSt[i];
      std::memmove(in_[i].p, in_[i].row(n * kSt[i]), sizeof(float) * size_t(have_[i]) * kC);
    }
    lap(0);
    const int T = have_[7];
    have_[7] = 0;
    if (T == 0) return;
    ThreadPool& pool = *ex_.pool;
    layer_norm_rows(in_[7].p, kC, 0, T, ln0_g_, ln0_b_, 1e-5f);
    float* ph = PH_.row(pos_hist_);  // the rows before it: the last pos_hist_ inputs (zero before the stream)
    io.src = in_[7].p; io.src_C = kC; io.dst = ph; io.dst_C = kD; io.T = T;
    conv_run(ex_, proj_, io);
    lap(1);
    io.src = ph; io.src_C = kD; io.dst = POS_.p;
    conv_run(ex_, pos_, io);
    for (size_t i = 0; i < size_t(T) * kD; i += 8)
      _mm256_store_ps(X_.p + i, _mm256_add_ps(_mm256_load_ps(ph + i), simd::gelu(_mm256_load_ps(POS_.p + i))));
    layer_norm_rows(X_.p, kD, 0, T, enc_g_, enc_b_, 1e-5f);
    std::memmove(PH_.p, PH_.row(T), sizeof(float) * size_t(pos_hist_) * kD);
    lap(2);
    for (int l = 0; l < kLayers; ++l) {
      const Layer& L = layers_[l];
      io = ConvIO{};
      io.src = X_.p; io.src_C = kD; io.dst = QKV_.p; io.dst_C = 3 * kD; io.T = T;
      conv_run(ex_, L.qkv, io);
      for (int t = 0; t < T; ++t) {
        const size_t r = size_t((frames_ + t) % ring_rows_) * kD;
        std::memcpy(L.k + r, QKV_.row(t) + kD, sizeof(float) * kD);
        std::memcpy(L.v + r, QKV_.row(t) + 2 * kD, sizeof(float) * kD);
      }
      pool.parallel(kHeads * T, [&](int task, int tid) { attention(L, task / T, task % T, P_ + size_t(tid) * Tp_); });
      io.src = ATT_.p; io.src_C = kD; io.dst = X_.p; io.dst_C = kD; io.add = X_.p;
      conv_run(ex_, L.out, io);
      layer_norm_rows(X_.p, kD, 0, T, L.g1, L.b1, 1e-5f);
      lap(3);
      io = ConvIO{};
      io.src = X_.p; io.src_C = kD; io.dst = F_.p; io.dst_C = kF; io.T = T;
      conv_run(ex_, L.fc1, io);
      gelu_rows(F_.p, size_t(T) * kF);
      io.src = F_.p; io.src_C = kF; io.dst = X_.p; io.dst_C = kD; io.add = X_.p;
      conv_run(ex_, L.fc2, io);
      layer_norm_rows(X_.p, kD, 0, T, L.g2, L.b2, 1e-5f);
      lap(4);
    }
    for (int t = 0; t < T; ++t)
      std::memcpy(OUT_ + size_t((frames_ + t) % out_rows_) * kD, X_.row(t), sizeof(float) * kD);
    frames_ += T;
  }

  // Normalisation (see the head of this file) + GELU of n new rows of the first convolution; the input samples of
  // row r are sbuf_[5 r, 5 r + 10).
  void norm_gelu(float* y, int n) {
    // which rows count, and the number of counted rows in the statistics of each row
    for (int r = 0; r < n; ++r) {
      const int64_t f = rows0_ + r;
      const int slot = int((f / kNormBlock) % kNormBlocks);
      if (f % kNormBlock == 0) win_n_ -= ring_n_[slot];  // the block that leaves the window (0 until the ring is full)
      const float* s = sbuf_ + r * kSt[0];
      bool nz = false;
      for (int k = 0; k < kKs[0]; ++k) nz |= s[k] != 0.f;
      row_nz_[r] = nz;
      win_n_ += nz;
      blk_n_ += nz;
      row_inv_[r] = win_n_ > 0 ? 1.0 / double(win_n_) : 0.0;
      if (f % kNormBlock == kNormBlock - 1) {
        ring_n_[slot] = blk_n_;
        blk_n_ = 0;
      }
    }
    const double decay = std::pow(0.5, double(kNormBlock) / 3200.0 / kPeakHalfLife);
    const int kR = 64, ntask = kC / kR;  // channels per task
    ex_.pool->parallel(ntask, [&](int task, int) {
      const int c0 = task * kR;
      double *w1 = st_ + c0, *w2 = st_ + kC + c0, *b1 = st_ + 2 * kC + c0, *b2 = st_ + 3 * kC + c0, *pk = st_ + 4 * kC + c0;
      double* fl = floor_ + c0;
      float *mean = norm_tmp_ + c0, *scale = norm_tmp_ + kC + c0;
      double var[kR];
      for (int r = 0; r < n; ++r) {
        const int64_t f = rows0_ + r;
        const int at = int(f % kNormBlock);
        double* ring = ring_ + size_t((f / kNormBlock) % kNormBlocks) * 2 * kC;
        if (at == 0)  // the block that leaves the window (zeros until the ring is full)
          for (int c = 0; c < kR; ++c) {
            w1[c] -= ring[c0 + c];
            w2[c] -= ring[kC + c0 + c];
          }
        float* row = y + size_t(r) * kC + c0;
        if (row_nz_[r])
          for (int c = 0; c < kR; ++c) {
            const double v = double(row[c]), q = v * v;
            w1[c] += v;
            w2[c] += q;
            b1[c] += v;
            b2[c] += q;
          }
        const double inv = row_inv_[r];
        for (int c = 0; c < kR; ++c) {
          const double m = w1[c] * inv;
          double v = w2[c] * inv - m * m;
          v = v > 0.0 ? v : 0.0;
          var[c] = v;
          const double u = v > fl[c] ? v : fl[c];
          mean[c] = float(m);
          scale[c] = float(double(gn_g_[c0 + c]) / std::sqrt(u + 1e-5));
        }
        for (int c = 0; c < kR; c += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_load_ps(row + c), _mm256_loadu_ps(mean + c));
          _mm256_store_ps(row + c, simd::gelu(_mm256_fmadd_ps(d, _mm256_loadu_ps(scale + c), _mm256_loadu_ps(gn_b_ + c0 + c))));
        }
        if (at != kNormBlock - 1) continue;
        // end of a block: its sums go to the ring, the peak follows the variance of the window
        for (int c = 0; c < kR; ++c) {
          ring[c0 + c] = b1[c];
          ring[kC + c0 + c] = b2[c];
          b1[c] = b2[c] = 0.0;
          const double p = pk[c] * decay;
          pk[c] = var[c] > p ? var[c] : p;
          fl[c] = kFloor * pk[c];
        }
        if ((f / kNormBlock) % kNormBlocks == kNormBlocks - 1)  // the ring is the window: sum it afresh (no drift)
          for (int c = 0; c < kR; ++c) {
            double a = 0.0, b = 0.0;
            for (int k = 0; k < kNormBlocks; ++k) {
              a += ring_[size_t(k) * 2 * kC + c0 + c];
              b += ring_[size_t(k) * 2 * kC + kC + c0 + c];
            }
            w1[c] = a;
            w2[c] = b;
          }
      }
    });
    rows0_ += n;
  }

  // One head of one new frame: softmax over the frames i - left .. i (those that exist).
  void attention(const Layer& L, int h, int t, float* p) {
    const int kc = kD / kHeads;
    const float scale = 1.0f / std::sqrt(float(kc));
    const int64_t i = frames_ + t, j0 = i > left ? i - left : 0;
    const int n = int(i - j0) + 1, np = (n + 7) / 8 * 8;
    const float* q = QKV_.row(t) + h * kc;
    float m = -INFINITY;
    for (int j = 0; j < n; ++j) {
      p[j] = dot16(q, L.k + size_t((j0 + j) % ring_rows_) * kD + h * kc, kc) * scale;
      m = p[j] > m ? p[j] : m;
    }
    for (int j = n; j < np; ++j) p[j] = -INFINITY;
    const __m256 vm = _mm256_set1_ps(m);
    for (int j = 0; j < np; j += 8) _mm256_storeu_ps(p + j, simd::exp(_mm256_sub_ps(_mm256_loadu_ps(p + j), vm)));
    float tot = 0.f;
    for (int j = 0; j < n; ++j) tot += p[j];
    const float inv = 1.0f / tot;
    float* o = ATT_.row(t) + h * kc;
    __m256 acc[8];
    for (int c = 0; c < 8; ++c) acc[c] = _mm256_setzero_ps();
    for (int j = 0; j < n; ++j) {
      const __m256 pj = _mm256_set1_ps(p[j] * inv);
      const float* v = L.v + size_t((j0 + j) % ring_rows_) * kD + h * kc;
      for (int c = 0; c < 8; ++c) acc[c] = _mm256_fmadd_ps(pj, _mm256_load_ps(v + 8 * c), acc[c]);
    }
    for (int c = 0; c < 8; ++c) _mm256_store_ps(o + 8 * c, acc[c]);
  }

  Arena ar_{size_t(1) << 30, std::getenv("RVCN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  std::vector<float*> scratch_;
  PackedConv fe_[7], proj_, pos_;
  Seq in_[8];  // in_[i]: input rows of conv layer i (i >= 1) not yet consumed; in_[7]: new feature rows
  int cap_[8] = {}, have_[8] = {};
  Seq PH_, X_, POS_, QKV_, ATT_, F_;
  Layer layers_[kLayers];
  const float *gn_g_ = nullptr, *gn_b_ = nullptr, *ln0_g_ = nullptr, *ln0_b_ = nullptr, *enc_g_ = nullptr,
              *enc_b_ = nullptr;
  float *sbuf_ = nullptr, *norm_tmp_ = nullptr, *P_ = nullptr, *OUT_ = nullptr;
  // normalisation state: st_ = per channel [window sum, window sum of squares, the same two of the current block,
  // peak of the window variance]; ring_ = the two sums of each closed block; ring_n_ = its counted rows
  double *st_ = nullptr, *floor_ = nullptr, *ring_ = nullptr, *row_inv_ = nullptr;
  int32_t* ring_n_ = nullptr;
  uint8_t* row_nz_ = nullptr;
  int64_t samples_ = 0, frames_ = 0, rows0_ = 0, win_n_ = 0, blk_n_ = 0;
  int step_ = 0, max_frames_ = 0, keep_ = 0, ns_ = 0, pos_hist_ = 0, ring_rows_ = 0, out_rows_ = 0, Tp_ = 0;
};

}  // namespace rvcn
