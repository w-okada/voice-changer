// rvc-native: HuBERT base / ContentVec feature extractor (RVC v2: output of the 12th layer, 768-D).
// Clean-room implementation of the inference path.  The mathematical definition follows the
// HuBERT model as used by the official RVC (infer/hubert.py -> transformers HubertModel,
// post-norm encoder, "group" feature-extractor norm); no code was copied.
// Weights are read directly from the file, in either of the two layouts in circulation:
//  - a fairseq checkpoint (hubert_base.pt): the state dict under "model";
//  - a transformers HubertModel state dict (pytorch_model.bin): the same tensors under other names.
// The network is the same HuBERT base in both, so ContentVec and the HuBERT base models trained on other
// languages differ only in the values.
//
// Shapes are fixed at construction (number of 16 kHz input samples); `infer()` allocates nothing.
#pragma once
#include "nn.hpp"

namespace rvcn {

struct HubertOptions {
  int samples = 8640;  // 16 kHz input length
  bool half = true;    // keep packed weights in fp16 (the checkpoint is fp16, so this is lossless)
};

// fairseq name -> transformers HubertModel name.
inline std::string hubert_hf_name(const std::string& n) {
  auto starts = [&](const char* p) { return n.rfind(p, 0) == 0; };
  auto swap = [](std::string s, const std::string& a, const std::string& b) {
    const size_t i = s.find(a);
    return i == std::string::npos ? s : s.replace(i, a.size(), b);
  };
  if (starts("feature_extractor.conv_layers.")) {
    if (n.find(".0.2.") != std::string::npos) return swap(n, ".0.2.", ".0.layer_norm.");
    return swap(n, ".0.weight", ".conv.weight");
  }
  if (starts("layer_norm.")) return "feature_projection." + n;
  if (starts("post_extract_proj.")) return swap(n, "post_extract_proj.", "feature_projection.projection.");
  if (starts("encoder.pos_conv.0.")) return swap(n, "encoder.pos_conv.0.", "encoder.pos_conv_embed.conv.");
  if (starts("encoder.layers.")) {
    if (n.find(".self_attn_layer_norm.") != std::string::npos) return swap(n, ".self_attn_layer_norm.", ".layer_norm.");
    if (n.find(".self_attn.") != std::string::npos) return swap(n, ".self_attn.", ".attention.");
    if (n.find(".fc1.") != std::string::npos) return swap(n, ".fc1.", ".feed_forward.intermediate_dense.");
    if (n.find(".fc2.") != std::string::npos) return swap(n, ".fc2.", ".feed_forward.output_dense.");
  }
  return n;
}

// The same, for files saved by a newer PyTorch, where the weight norm of the positional convolution is stored as
// parametrizations.weight.original0 (g) / original1 (v).
inline std::string hubert_hf_name_param(const std::string& n) {
  if (n == "encoder.pos_conv.0.weight_g") return "encoder.pos_conv_embed.conv.parametrizations.weight.original0";
  if (n == "encoder.pos_conv.0.weight_v") return "encoder.pos_conv_embed.conv.parametrizations.weight.original1";
  return hubert_hf_name(n);
}

// The weights of a HuBERT base file, whichever of the two layouts it uses.
inline Weights hubert_weights(const pth::Checkpoint& ck) {
  if (ck.at(ck.root).kind != pth::Kind::Dict) throw std::runtime_error("hubert: checkpoint root is not a dict");
  const int m = ck.get(ck.root, "model");
  if (m >= 0 && ck.at(m).kind == pth::Kind::Dict) return Weights{&ck, m};
  if (ck.get(ck.root, "causal.left_context") >= 0)
    throw std::runtime_error("hubert: this is a causal HuBERT file (lite mode 2), not a regular HuBERT base file");
  if (ck.get(ck.root, "encoder.layers.0.attention.q_proj.weight") >= 0) {
    const bool param = ck.get(ck.root, "encoder.pos_conv_embed.conv.parametrizations.weight.original0") >= 0;
    return Weights{&ck, ck.root, param ? &hubert_hf_name_param : &hubert_hf_name};
  }
  throw std::runtime_error("hubert: not a HuBERT base file (neither a fairseq checkpoint nor a transformers state dict)");
}

class Hubert {
 public:
  static constexpr int kC = 512, kD = 768, kF = 3072, kHeads = 12, kLayers = 12, kPosK = 128, kPosG = 16;
  int samples = 0;
  int len[8] = {};  // len[0] = samples, len[i+1] = frames after conv layer i
  int T = 0;        // output frames
  double prof[5] = {};  // conv feature extractor, projection, pos_conv, attention blocks, ffn blocks

  Hubert(const pth::Checkpoint& ck, const HubertOptions& o, ThreadPool& pool) : samples(o.samples) {
    ex_.pool = &pool;
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    // linear layers: keep one weight slice (128 inputs x 16 outputs) and all rows in L1
    ex_.tap_outer_bytes = 8000;
    ex_.ic_chunk = 128;
    ex_.tb_bytes = 65536;
    const Weights w = hubert_weights(ck);
    static const int ks[7] = {10, 3, 3, 3, 3, 2, 2}, st[7] = {5, 2, 2, 2, 2, 2, 2};
    len[0] = samples;
    for (int i = 0; i < 7; ++i) {
      len[i + 1] = (len[i] - ks[i]) / st[i] + 1;
      if (len[i] < ks[i]) throw std::runtime_error("hubert: input too short");
    }
    T = len[7];
    // ---- conv feature extractor ----
    for (int i = 0; i < 7; ++i) {
      const int ic = i == 0 ? 1 : kC;
      const auto cw = w.get("feature_extractor.conv_layers." + std::to_string(i) + ".0.weight", {kC, ic, ks[i]});
      fe_[i] = pack_conv(ar_, cw.data(), nullptr, nullptr, kC, ic, ks[i], st[i], 1, 0, o.half && i > 0);
      A_[i] = Seq::make(ar_, len[i + 1], kC, 0);
    }
    gn_g_ = arena_copy(ar_, w.get("feature_extractor.conv_layers.0.2.weight", {kC}));
    gn_b_ = arena_copy(ar_, w.get("feature_extractor.conv_layers.0.2.bias", {kC}));
    gn_sum_ = static_cast<double*>(ar_.raw(sizeof(double) * kC * 2 * size_t(pool.threads()) * 2));
    gn_mean_ = ar_.floats(kC);
    gn_scale_ = ar_.floats(kC);
    ln0_g_ = arena_copy(ar_, w.get("layer_norm.weight", {kC}));
    ln0_b_ = arena_copy(ar_, w.get("layer_norm.bias", {kC}));
    {
      const auto pw = w.get("post_extract_proj.weight", {kD, kC});
      const auto pb = w.get("post_extract_proj.bias", {kD});
      proj_ = pack_conv(ar_, pw.data(), pb.data(), nullptr, kD, kC, 1, 1, 1, 0, o.half);
    }
    // ---- positional convolution (weight_norm over dim 2, groups = 16), folded at load ----
    {
      const int gc = kD / kPosG;  // 48
      auto v = w.get("encoder.pos_conv.0.weight_v", {kD, gc, kPosK});
      const auto g = w.get("encoder.pos_conv.0.weight_g", {1, 1, kPosK});
      const auto b = w.get("encoder.pos_conv.0.bias", {kD});
      for (int k = 0; k < kPosK; ++k) {
        double n = 0;
        for (size_t i = 0; i < size_t(kD) * gc; ++i) n += double(v[i * kPosK + k]) * v[i * kPosK + k];
        const double s = double(g[size_t(k)]) / std::sqrt(n);
        for (size_t i = 0; i < size_t(kD) * gc; ++i) v[i * kPosK + k] = float(v[i * kPosK + k] * s);
      }
      // output t reads input rows t-64+k; only taps that can reach a valid row are kept
      int k0 = 64 - (T - 1), k1 = 64 + T - 1;
      if (k0 < 0) k0 = 0;
      if (k1 > kPosK - 1) k1 = kPosK - 1;
      const int K = k1 - k0 + 1;
      pos_.ic = gc;
      pos_.oc = gc;
      pos_.nob = gc / 16;
      pos_.nsub = kPosG;
      for (int gi = 0; gi < kPosG; ++gi) {
        float* f = ar_.floats(size_t(gc) * gc * K);
        for (int o2 = 0; o2 < gc; ++o2)
          for (int k = 0; k < K; ++k)
            for (int c = 0; c < gc; ++c)
              f[((size_t(o2 / 16) * K + k) * gc + c) * 16 + (o2 % 16)] =
                  v[(size_t(gi * gc + o2) * gc + c) * kPosK + k0 + k];
        auto& s = pos_.sub[gi];
        s.w = f;
        s.K = K;
        s.x_0 = -64 + k0;
        s.c_off = gi * gc;
        s.ob_off = gi * (gc / 16);
      }
      pos_.bias = arena_copy(ar_, b);
      pos_.macs_per_t = uint64_t(kD) * gc * K;
    }
    enc_g_ = arena_copy(ar_, w.get("encoder.layer_norm.weight", {kD}));
    enc_b_ = arena_copy(ar_, w.get("encoder.layer_norm.bias", {kD}));
    // ---- transformer ----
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
    }
    X_ = Seq::make(ar_, T, kD, 64);
    POS_ = Seq::make(ar_, T, kD, 0);
    QKV_ = Seq::make(ar_, T, 3 * kD, 0);
    ATT_ = Seq::make(ar_, T, kD, 0);
    F_ = Seq::make(ar_, T, kF, 0);
    Tp_ = (T + 7) / 8 * 8;
    P_ = ar_.floats(size_t(pool.threads()) * Tp_);
    ar_.prefault();
  }

  Exec& exec() { return ex_; }
  size_t arena_bytes() const { return ar_.bytes(); }
  // Output of the last call: [T][768], rows 64-byte aligned.
  const float* output() const { return X_.p; }

  // wave: `samples` floats at 16 kHz (any alignment).  Equivalent to the official
  // extract_hubert_features(model, wave, "v2") without padding mask.
  void infer(const float* wave) {
    ScopedDenormalsOff dz;
    ThreadPool& pool = *ex_.pool;
    double t0 = now_ms(), t1;
    auto lap = [&](int i) { t1 = now_ms(); prof[i] += t1 - t0; t0 = t1; };
    ConvIO io;
    io.src = wave; io.src_C = 1; io.dst = A_[0].p; io.dst_C = kC; io.T = len[1];
    conv_run(ex_, fe_[0], io);
    group_norm_gelu(A_[0]);
    for (int i = 1; i < 7; ++i) {
      io.src = A_[i - 1].p; io.src_C = kC; io.dst = A_[i].p; io.T = len[i + 1];
      conv_run(ex_, fe_[i], io);
      gelu_inplace(pool, A_[i].p, size_t(len[i + 1]) * kC);
    }
    lap(0);
    layer_norm(pool, A_[6], ln0_g_, ln0_b_);
    io.src = A_[6].p; io.src_C = kC; io.dst = X_.p; io.dst_C = kD; io.T = T;
    conv_run(ex_, proj_, io);
    lap(1);
    io.src = X_.p; io.src_C = kD; io.dst = POS_.p; io.dst_C = kD; io.T = T;
    conv_run(ex_, pos_, io);
    par_range(pool, T, 8, [&](int a, int b) {
      float* x = X_.row(a);
      const float* p = POS_.row(a);
      const size_t n = size_t(b - a) * kD;
      for (size_t i = 0; i < n; i += 8)
        _mm256_store_ps(x + i, _mm256_add_ps(_mm256_load_ps(x + i), simd::gelu(_mm256_load_ps(p + i))));
      layer_norm_rows(X_.p, kD, a, b, enc_g_, enc_b_, 1e-5f);
    });
    lap(2);
    for (int l = 0; l < kLayers; ++l) {
      const Layer& L = layers_[l];
      io = ConvIO{};
      io.src = X_.p; io.src_C = kD; io.dst = QKV_.p; io.dst_C = 3 * kD; io.T = T;
      conv_run(ex_, L.qkv, io);
      const int chunk = T > 16 ? (T + 3) / 4 : T, nch = (T + chunk - 1) / chunk;
      pool.parallel(kHeads * nch, [&](int task, int tid) {
        const int h = task / nch, c = task % nch;
        attention_rows(h, c * chunk, (c + 1) * chunk < T ? (c + 1) * chunk : T, P_ + size_t(tid) * Tp_);
      });
      io.src = ATT_.p; io.src_C = kD; io.dst = X_.p; io.dst_C = kD; io.add = X_.p;
      conv_run(ex_, L.out, io);
      layer_norm(pool, X_, L.g1, L.b1);
      lap(3);
      io = ConvIO{};
      io.src = X_.p; io.src_C = kD; io.dst = F_.p; io.dst_C = kF; io.T = T;
      conv_run(ex_, L.fc1, io);
      gelu_inplace(pool, F_.p, size_t(T) * kF);
      io.src = F_.p; io.src_C = kF; io.dst = X_.p; io.dst_C = kD; io.add = X_.p;
      conv_run(ex_, L.fc2, io);
      layer_norm(pool, X_, L.g2, L.b2);
      lap(4);
    }
  }

 private:
  struct Layer {
    PackedConv qkv, out, fc1, fc2;
    const float *g1, *b1, *g2, *b2;
  };

  PackedConv lin(const Weights& w, const std::string& p, int out, int in, bool half) {
    const auto a = w.get(p + ".weight", {out, in});
    const auto b = w.get(p + ".bias", {out});
    return pack_conv(ar_, a.data(), b.data(), nullptr, out, in, 1, 1, 1, 0, half);
  }

  // GroupNorm(512 groups, 512 channels) == per-channel normalisation over time, then GELU.
  void group_norm_gelu(const Seq& x) {
    ThreadPool& pool = *ex_.pool;
    const int n = x.T, nth = pool.threads() * 2;
    double* acc = gn_sum_;
    std::memset(acc, 0, sizeof(double) * kC * 2 * size_t(nth));
    int ntask = 0;
    auto stat = [&](int a, int b, int slot) {
      double* s = acc + size_t(slot) * 2 * kC;
      for (int t = a; t < b; ++t) {
        const float* r = x.row(t);
        for (int c = 0; c < kC; c += 4) {
          const __m256d v = _mm256_cvtps_pd(_mm_load_ps(r + c));
          _mm256_storeu_pd(s + c, _mm256_add_pd(_mm256_loadu_pd(s + c), v));
          _mm256_storeu_pd(s + kC + c, _mm256_fmadd_pd(v, v, _mm256_loadu_pd(s + kC + c)));
        }
      }
    };
    ntask = (n + 255) / 256;
    if (ntask > nth) ntask = nth;
    if (ntask <= 1) {
      ntask = 1;
      stat(0, n, 0);
    } else {
      const int nt2 = ntask;
      pool.parallel(nt2, [&](int task, int) {
        stat(int(int64_t(n) * task / nt2), int(int64_t(n) * (task + 1) / nt2), task);
      });
    }
    for (int c = 0; c < kC; ++c) {
      double s = 0, q = 0;
      for (int k = 0; k < ntask; ++k) {
        s += acc[size_t(k) * 2 * kC + c];
        q += acc[size_t(k) * 2 * kC + kC + c];
      }
      const double mean = s / n;
      double var = q / n - mean * mean;
      if (var < 0) var = 0;
      const double inv = 1.0 / std::sqrt(var + 1e-5);
      gn_mean_[c] = float(mean);
      gn_scale_[c] = float(inv * gn_g_[c]);
    }
    par_range(pool, n, 64, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        float* r = x.row(t);
        for (int c = 0; c < kC; c += 8) {
          const __m256 d = _mm256_sub_ps(_mm256_load_ps(r + c), _mm256_load_ps(gn_mean_ + c));
          _mm256_store_ps(r + c, simd::gelu(_mm256_fmadd_ps(d, _mm256_load_ps(gn_scale_ + c), _mm256_load_ps(gn_b_ + c))));
        }
      }
    });
  }

  void attention_rows(int h, int ia, int ib, float* p) {
    const int kc = kD / kHeads;
    const float scale = 1.0f / std::sqrt(float(kc));
    for (int i = ia; i < ib; ++i) {
      const float* q = QKV_.row(i) + h * kc;
      float m = -INFINITY;
      for (int j = 0; j < T; ++j) {
        p[j] = dot16(q, QKV_.row(j) + kD + h * kc, kc) * scale;
        m = p[j] > m ? p[j] : m;
      }
      for (int j = T; j < Tp_; ++j) p[j] = -INFINITY;
      const __m256 vm = _mm256_set1_ps(m);
      __m256 sum = _mm256_setzero_ps();
      for (int j = 0; j < Tp_; j += 8) {
        const __m256 e = simd::exp(_mm256_sub_ps(_mm256_loadu_ps(p + j), vm));  // exp(-inf) clamps to ~1e-38
        _mm256_storeu_ps(p + j, e);
        sum = _mm256_add_ps(sum, e);
      }
      for (int j = T; j < Tp_; ++j) p[j] = 0.f;
      float tot = 0.f;
      (void)sum;
      for (int j = 0; j < T; ++j) tot += p[j];
      const float inv = 1.0f / tot;
      float* o = ATT_.row(i) + h * kc;
      __m256 acc[8];
      for (int c = 0; c < 8; ++c) acc[c] = _mm256_setzero_ps();
      for (int j = 0; j < T; ++j) {
        const __m256 pj = _mm256_set1_ps(p[j] * inv);
        const float* v = QKV_.row(j) + 2 * kD + h * kc;
        for (int c = 0; c < 8; ++c) acc[c] = _mm256_fmadd_ps(pj, _mm256_load_ps(v + 8 * c), acc[c]);
      }
      for (int c = 0; c < 8; ++c) _mm256_store_ps(o + 8 * c, acc[c]);
    }
  }

  Arena ar_{size_t(1) << 30, std::getenv("RVCN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  std::vector<float*> scratch_;
  PackedConv fe_[7], proj_, pos_;
  Seq A_[7], X_, POS_, QKV_, ATT_, F_;
  Layer layers_[kLayers];
  const float *gn_g_ = nullptr, *gn_b_ = nullptr, *ln0_g_ = nullptr, *ln0_b_ = nullptr, *enc_g_ = nullptr,
              *enc_b_ = nullptr;
  double* gn_sum_ = nullptr;
  float *gn_mean_ = nullptr, *gn_scale_ = nullptr, *P_ = nullptr;
  int Tp_ = 0;
};

}  // namespace rvcn
