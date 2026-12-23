// rvc-native: RVC v2 synthesizer (TextEncoder + reverse Flow + NSF-HiFiGAN generator).
// Clean-room implementation of the inference path of the official RVC model definition
// (RVC-Project/Retrieval-based-Voice-Conversion-WebUI, MIT; infer/module/models.py).
// Only the mathematical definition was taken from there; no code was copied.
//
// Supported checkpoints: version "v2"; "f0" 1 (SynthesizerTrnMs768NSFsid: pitch embedding + NSF generator with a sine
// source) or 0 (SynthesizerTrnMs768NSFsid_nono: no pitch embedding, plain HiFi-GAN generator without source input);
// 32 / 40 / 48 kHz with the official v2 layouts (4 upsampling stages; rates and kernels are read from the file:
// 32k [10,8,2,2] / [20,16,4,4], 40k [10,10,2,2] / [16,16,4,4], 48k [12,10,2,2] / [24,20,4,4]).  One feature frame
// (10 ms) yields `upp` = sr / 100 output samples.  v1 checkpoints are rejected.
//
// Applio's RefineGAN decoder ("vocoder": "RefineGAN" in the checkpoint; 24 / 32 kHz) is supported as a second
// generator behind the same TextEncoder and Flow: see the RefineGAN section below (definition taken from
// IAHispano/Applio, MIT; rvc/lib/algorithm/generators/refinegan.py).  It needs F0.
//
// Shapes are fixed at construction (frames, skip_head); all buffers are allocated once.
// `infer()` performs no dynamic allocation.
#pragma once
#include <algorithm>
#include <cmath>
#include "conv.hpp"
#include "core.hpp"
#include "pth.hpp"

namespace rvcn {

struct SynthOptions {
  int frames = 54;         // feature frames at 100 Hz (T)
  int skip_head = 0;       // official `skip_head`; decoder produces frames [skip_head, T)
  int speaker = 0;
  // keep packed conv weights in fp16 (computation stays fp32), per module
  bool half_enc = false, half_flow = false, half_dec = false;
  // false: official `skip_head` semantics (decoder sees z[skip_head:] with zero padding at the cut).
  // true : the decoder additionally computes exactly the left context that the tail depends on
  //        (shrinking per layer), so the tail equals the tail of a full-length decode.
  bool exact_tail = false;
  // Frames at the end that serve as right context only: the audio is frames [skip_head, T - skip_tail).  The
  // HiFi-GAN decoder then computes each layer only as far as those samples depend on it, and the samples are
  // bit-identical to the same samples of a decode with skip_tail = 0.  RefineGAN computes everything.
  int skip_tail = 0;
};

enum Prof {
  P_ENC, P_FLOW, P_SRC, P_PRE,
  P_UP0, P_RB0_0, P_RB0_1, P_RB0_2, P_MIX0,
  P_UP1, P_RB1_0, P_RB1_1, P_RB1_2, P_MIX1,
  P_UP2, P_RB2_0, P_RB2_1, P_RB2_2, P_MIX2,
  P_UP3, P_RB3_0, P_RB3_1, P_RB3_2, P_MIX3,
  P_POST, P_COUNT
};
inline const char* prof_name(int i) {
  static const char* const n[] = {"enc_p", "flow", "dec.source", "dec.conv_pre",
      "dec.up0+noise", "dec.rb0.k0", "dec.rb0.k1", "dec.rb0.k2", "dec.mix0",
      "dec.up1+noise", "dec.rb1.k0", "dec.rb1.k1", "dec.rb1.k2", "dec.mix1",
      "dec.up2+noise", "dec.rb2.k0", "dec.rb2.k1", "dec.rb2.k2", "dec.mix2",
      "dec.up3+noise", "dec.rb3.k0", "dec.rb3.k1", "dec.rb3.k2", "dec.mix3", "dec.conv_post"};
  return n[i];
}

class Synth {
 public:
  // ---- configuration read from the checkpoint ----
  int inter = 0, hidden = 0, filter = 0, n_heads = 0, n_layers = 0, ffn_k = 0;
  int feat_dim = 0, n_speakers = 0, gin = 0, sr = 0, up_init = 0, upp = 1;
  // has_f0: true = SynthesizerTrnMs768NSFsid (pitch embedding + NSF generator),
  //         false = SynthesizerTrnMs768NSFsid_nono (no pitch embedding, plain HiFi-GAN generator).
  bool has_f0 = true;
  bool refine = false;   // decoder: false = NSF-HiFiGAN, true = RefineGAN (Applio)
  std::string embedder;  // "embedder_model" of the checkpoint ("" when the file does not say: ContentVec)
  std::vector<int> rb_k, up_rates, up_k;
  std::vector<std::vector<int>> rb_d;
  int flow_layers = 3, flow_k = 5, n_flows = 4;

  // ---- fixed shape ----
  // T: feature frames, head: first output frame, dstart: first frame the decoder touches
  // (== head with official semantics), flow_head = max(dstart-24, 0), Tf = T - flow_head,
  // Td = T - dstart (decoder buffer frames), dec_head = dstart - flow_head.
  int T = 0, head = 0, dstart = 0, flow_head = 0, dec_head = 0, Tf = 0, Td = 0;
  SynthOptions opt;

  double prof[P_COUNT] = {};
  double prof_enc[7] = {};  // emb, qkv, attention, conv_o+norm, ffn1, ffn2+norm, proj+z_p
  uint64_t macs[P_COUNT] = {};

  // Reads and validates the configuration only (sr, has_f0, n_speakers, ...); nothing is built.  For model listings.
  struct ProbeOnly {};
  Synth(const pth::Checkpoint& ck, ProbeOnly) { read_config(ck); }

  Synth(const pth::Checkpoint& ck, const SynthOptions& o, ThreadPool& pool) : opt(o) {
    ex_.pool = &pool;
    read_config(ck);
    T = o.frames;
    head = o.skip_head;
    if (T < 1 || head < 0 || head >= T) throw std::runtime_error("invalid frames / skip_head");
    if (o.skip_tail < 0 || o.skip_tail >= T - head) throw std::runtime_error("invalid skip_tail");
    if (refine) opt.exact_tail = false;  // RefineGAN: official semantics only
    dstart = head;
    if (opt.exact_tail && head > 0) {
      int m = 0;
      while (head - m > 0 && !plan(head - m)) ++m;
      dstart = head - m;
    }
    plan(dstart);
    flow_head = dstart > 24 ? dstart - 24 : 0;
    dec_head = dstart - flow_head;
    Tf = T - flow_head;
    Td = T - dstart;
    plan_end();
    scratch_.resize(size_t(pool.threads()));
    for (auto& s : scratch_) s = ar_.floats(kScratchFloats);
    ex_.scratch = scratch_.data();
    half_ = o.half_enc;
    build_encoder(ck);
    half_ = o.half_flow;
    build_flow(ck);
    half_ = o.half_dec;
    if (refine) build_refinegan(ck);
    else build_decoder(ck);
    set_speaker(o.speaker);
    ar_.prefault();
  }

  Exec& exec() { return ex_; }
  size_t arena_bytes() const { return ar_.bytes(); }
  int out_samples() const { return (T - head - opt.skip_tail) * upp; }
  // Standard-normal values one call consumes after the flow noise.  HiFi-GAN: the additive noise of the sine
  // source.  RefineGAN: the source noise followed by the noise of every AdaIN (see rg_decoder for the order).
  int noise_samples() const { return refine ? rg_noise_ : has_f0 ? Td * upp : 0; }
  // true: the decoder draws its own noise when `nsf_noise` is null (RefineGAN needs millions of values per
  // call, so it has a fast generator of its own); false: the caller must supply it.
  bool self_noise() const { return refine; }
  int rnd_frames() const { return Tf; }

  void set_speaker(int sid) {
    if (sid < 0 || sid >= n_speakers) throw std::runtime_error("speaker id out of range");
    const float* g = emb_g_.data() + size_t(sid) * gin;
    for (int f = 0; f < n_flows; ++f) {
      const int n = 2 * hidden * flow_layers;
      for (int o = 0; o < n; ++o) {
        const float* w = flow_[f].cond_w.data() + size_t(o) * gin;
        float s = 0.f;
        for (int c = 0; c < gin; ++c) s += w[c] * g[c];
        s += flow_[f].cond_b[size_t(o)];
        const int l = o / (2 * hidden), ch = o % (2 * hidden);
        flow_[f].in_bias[l][ch] = flow_[f].in_bias0[l][size_t(ch)] + s;
      }
    }
    for (int o = 0; o < pre_ch_; ++o) {
      const float* w = dec_cond_w_.data() + size_t(o) * gin;
      float s = 0.f;
      for (int c = 0; c < gin; ++c) s += w[c] * g[c];
      pre_bias_[o] = pre_bias0_[size_t(o)] + s + dec_cond_b_[size_t(o)];
    }
  }

  // phone  : [T][feat_dim]  (channels-last, any alignment)
  // pitch  : [T]            coarse pitch 0..255        (ignored / may be null when !has_f0)
  // pitchf : [T]            f0 in Hz                   (ignored / may be null when !has_f0)
  // rnd    : [Tf][inter]    flow input noise (channels-last), Tf = T - max(skip_head-24, 0)
  // nsf_noise : [noise_samples()]  decoder noise (standard normal); HiFi-GAN: NSF additive noise for frames
  //             [dstart, T) (unused when !has_f0).  RefineGAN: may be null (the decoder then draws its own).
  // audio  : [(T-skip_head-skip_tail)*upp]
  // dbg_stats / dbg_z : optional dumps of [Tf][2*inter] (m_p, logs_p) and [Tf][inter] (z after flow)
  void infer(const float* phone, const int32_t* pitch, const float* pitchf, const float* rnd,
             const float* nsf_noise, float* audio, float* dbg_stats = nullptr, float* dbg_z = nullptr) {
    ScopedDenormalsOff dz;
    double t0 = now_ms(), t1;
    encoder(phone, pitch, rnd);
    if (dbg_stats) std::memcpy(dbg_stats, STATS_.p, sizeof(float) * size_t(Tf) * 2 * inter);
    t1 = now_ms(); prof[P_ENC] += t1 - t0; t0 = t1;
    flow();
    if (dbg_z) std::memcpy(dbg_z, Z_.p, sizeof(float) * size_t(Tf) * inter);
    t1 = now_ms(); prof[P_FLOW] += t1 - t0;
    decoder(pitchf, nsf_noise, audio);
  }

  // ---- partial execution (used by the DirectML backend, include/rvcn/dml) ----
  // run_encoder leaves z_p in z(); run_flow turns it into z; run_source fills har().
  void run_encoder(const float* phone, const int32_t* pitch, const float* rnd) {
    ScopedDenormalsOff dz;
    encoder(phone, pitch, rnd);
  }
  void run_flow() {
    ScopedDenormalsOff dz;
    flow();
  }
  void run_source(const float* pitchf, const float* nsf_noise) {
    ScopedDenormalsOff dz;
    if (!has_f0) return;
    if (refine) rg_source(pitchf, nsf_noise, nullptr);
    else source(pitchf, nsf_noise);
  }
  // ---- RefineGAN: what the GPU graph (dml/synth_dml.hpp) shares with this class ----
  // Decoder noise of one call = source noise [Td * upp], then the AdaIN noise of every (stage, block, before /
  // after the ResBlock) site in execution order.  This class reads a site as [T][C]; the graph reads it as [C][T].
  int rg_source_noise() const { return Td * upp; }
  // n standard-normal values from the fast generator (a new sequence on every call)
  void fill_noise(float* p, size_t n) {
    const float* tab = normal_table();
    rg_seed_ += 0xA0761D6478BD642Full;
    const uint64_t seed = rg_seed_;
    par_range(int((n + 4095) / 4096), 16, [&](int a, int b) {
      FastRng rng(seed ^ (uint64_t(a) * 0xD1B54A32D192ED03ull));
      for (int q = a; q < b; ++q) {
        const size_t i0 = size_t(q) * 4096, i1 = i0 + 4096 < n ? i0 + 4096 : n;
        size_t i = i0;
        for (; i + 4 <= i1; i += 4) rng.normal(p + i, 4, tab);
        if (i < i1) {
          float t[4];
          rng.normal(t, 4, tab);
          for (size_t k = 0; i + k < i1; ++k) p[i + k] = t[k];
        }
      }
    });
  }
  // AdaIN part of the noise (after the source noise): [T][C] per site -> [C][T] per site
  void rg_noise_to_nchw(const float* src, float* dst) const {
    for (int i = 0; i < 4; ++i) {
      const int Tn = rg_[i].T, C = rg_[i].C;
      for (int site = 0; site < 6; ++site) {
        for (int t = 0; t < Tn; ++t)
          for (int c = 0; c < C; ++c) dst[size_t(c) * Tn + t] = src[size_t(t) * C + c];
        src += size_t(Tn) * C;
        dst += size_t(Tn) * C;
      }
    }
  }
  // torchaudio.functional.resample(orig = r, new = 1, sinc_interp_kaiser) as used by the generator:
  // kernel[k] for k in [0, 2*width + r), output t reads input rows t*r - width + k.
  static std::vector<float> rg_kernel(int r, int& width) {
    const double lpw = 64.0, rolloff = 0.9475937167399596, beta = 14.769656459379492;
    width = int(std::ceil(lpw * r / rolloff));
    auto i0 = [](double x) {  // modified Bessel function of the first kind, order 0
      double sum = 1.0, term = 1.0;
      const double q = x * x / 4.0;
      for (int k = 1; k < 500; ++k) {
        term *= q / (double(k) * k);
        sum += term;
        if (term < sum * 1e-17) break;
      }
      return sum;
    };
    const double i0b = i0(beta);
    std::vector<float> h(size_t(2 * width + r));
    for (int k = 0; k < 2 * width + r; ++k) {
      double t = double(k - width) / r * rolloff;
      t = t < -lpw ? -lpw : t > lpw ? lpw : t;
      const double win = i0(beta * std::sqrt(1.0 - (t / lpw) * (t / lpw))) / i0b;
      t *= M_PI;
      const double sinc = t == 0.0 ? 1.0 : std::sin(t) / t;
      h[size_t(k)] = float(sinc * win * (rolloff / r));
    }
    return h;
  }
  // nn.Upsample(scale_factor = u, mode = "linear") as the kernel of a transposed convolution with stride u:
  // w[k] = tri((k - u/2 + 0.5) / u - 0.5), k in [0, 2u), on an input padded by one replicated row at each end
  // (output padding 3u/2 at each end).  u must be even.
  static std::vector<float> rg_linear_kernel(int u) {
    std::vector<float> w(size_t(2 * u));
    for (int k = 0; k < 2 * u; ++k) {
      const double d = std::fabs((k - u / 2 + 0.5) / u - 0.5);
      w[size_t(k)] = float(d < 1.0 ? 1.0 - d : 0.0);
    }
    return w;
  }

  const float* z() const { return Z_.p; }      // [Tf][inter], channels-last
  const float* har() const { return HAR_.p; }  // [Td*upp]; null when !has_f0

 private:
  // ======================= weights access =======================
  static std::vector<float> get(const pth::Checkpoint& ck, int wd, const std::string& name,
                                std::vector<int64_t> shape = {}) {
    const int h = ck.get(wd, name);
    if (h < 0 || ck.at(h).kind != pth::Kind::Tensor) throw std::runtime_error("missing tensor: " + name);
    const pth::Tensor& t = ck.at(h).tensor;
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
  static bool has(const pth::Checkpoint& ck, int wd, const std::string& name) { return ck.get(wd, name) >= 0; }

  struct RawConv {
    std::vector<float> w, b, scale;  // w = folded weight, or v with per-dim0 scale when keep_v
    int d0 = 0, d1 = 0, k = 0;
  };
  // Loads `<p>.weight` or folds `<p>.weight_g/_v` (weight_norm, dim=0).
  // keep_v: do not fold; return v and scale = g/||v|| (exact fp16 storage of v stays possible).
  RawConv raw_conv(const pth::Checkpoint& ck, const std::string& p, int d0, int d1, int k, bool bias = true,
                   bool keep_v = false) {
    RawConv r;
    r.d0 = d0; r.d1 = d1; r.k = k;
    const std::vector<int64_t> shp = {d0, d1, k};
    if (has(ck, wd_, p + ".weight")) {
      r.w = get(ck, wd_, p + ".weight", shp);
    } else {
      r.w = get(ck, wd_, p + ".weight_v", shp);
      const auto g = get(ck, wd_, p + ".weight_g", {d0, 1, 1});
      const size_t per = size_t(d1) * k;
      r.scale.resize(size_t(d0));
      for (int i = 0; i < d0; ++i) {
        double n = 0;
        for (size_t j = 0; j < per; ++j) n += double(r.w[i * per + j]) * r.w[i * per + j];
        r.scale[size_t(i)] = float(double(g[size_t(i)]) / std::sqrt(n));
      }
      if (!keep_v) {
        for (int i = 0; i < d0; ++i)
          for (size_t j = 0; j < per; ++j) r.w[i * per + j] *= r.scale[size_t(i)];
        r.scale.clear();
      }
    }
    if (bias) r.b = get(ck, wd_, p + ".bias");
    else r.b.assign(size_t(d0), 0.f);
    return r;
  }
  PackedConv conv(const pth::Checkpoint& ck, const std::string& p, int oc, int ic, int k, int dil = 1,
                  int pad = 0, bool bias = true) {
    const bool half = half_;
    RawConv r = raw_conv(ck, p, oc, ic, k, bias, half);
    return pack_conv(ar_, r.w.data(), r.b.data(), r.scale.empty() ? nullptr : r.scale.data(), oc, ic, k, 1, dil,
                     pad, half);
  }

  static int as_int(const pth::Checkpoint& ck, int h) {
    if (h < 0 || (ck.at(h).kind != pth::Kind::Int && ck.at(h).kind != pth::Kind::Bool))
      throw std::runtime_error("config: expected int");
    return int(ck.at(h).i);
  }
  static std::vector<int> as_ints(const pth::Checkpoint& ck, int h) {
    if (h < 0 || (ck.at(h).kind != pth::Kind::List && ck.at(h).kind != pth::Kind::Tuple))
      throw std::runtime_error("config: expected list");
    std::vector<int> v;
    for (int e : ck.at(h).items) v.push_back(as_int(ck, e));
    return v;
  }

  void read_config(const pth::Checkpoint& ck) {
    const int root = ck.root;
    if (ck.at(root).kind != pth::Kind::Dict) throw std::runtime_error("checkpoint root is not a dict");
    wd_ = ck.get(root, "weight");
    const int cfg = ck.get(root, "config");
    if (wd_ < 0 || cfg < 0 || ck.at(cfg).kind != pth::Kind::List || ck.at(cfg).items.size() != 18)
      throw std::runtime_error("not an RVC inference checkpoint (weight/config missing)");
    const int ver = ck.get(root, "version");
    if (ver < 0 || ck.at(ver).kind != pth::Kind::Str || ck.at(ver).s != "v2")
      throw std::runtime_error("only RVC v2 models are supported (v1 is not)");
    // Applio writes the decoder and the feature model the voice was trained with.  Files without the keys (the
    // official RVC and most other trainers) are HiFi-GAN + ContentVec.
    // The decoder is decided by the weights in the file; the label is only checked for names this library does
    // not know (a file may carry no label, or a label that was edited).
    const int voc = ck.get(root, "vocoder");
    if (voc >= 0 && ck.at(voc).kind == pth::Kind::Str) {
      const std::string& v = ck.at(voc).s;
      if (v != "RefineGAN" && v != "HiFi-GAN")
        throw std::runtime_error("unsupported vocoder '" + v + "' (supported: HiFi-GAN, RefineGAN)");
    }
    refine = has(ck, wd_, "dec.pre_conv.bias") && has(ck, wd_, "dec.mel_conv.bias");
    const int emb = ck.get(root, "embedder_model");
    if (emb >= 0 && ck.at(emb).kind == pth::Kind::Str) embedder = ck.at(emb).s;
    const int f0 = ck.get(root, "f0");  // official loader: cpt.get("f0", 1)
    const int f0v = f0 < 0 ? 1 : as_int(ck, f0);
    if (f0v != 0 && f0v != 1) throw std::runtime_error("unsupported 'f0' flag (expected 0 or 1)");
    has_f0 = f0v == 1;
    if (refine && !has_f0) throw std::runtime_error("RefineGAN models without F0 do not exist (unsupported)");
    const auto& c = ck.at(cfg).items;
    inter = as_int(ck, c[2]);
    hidden = as_int(ck, c[3]);
    filter = as_int(ck, c[4]);
    n_heads = as_int(ck, c[5]);
    n_layers = as_int(ck, c[6]);
    ffn_k = as_int(ck, c[7]);
    if (ck.at(c[9]).kind != pth::Kind::Str || ck.at(c[9]).s != "1") throw std::runtime_error("only resblock '1' is supported");
    rb_k = as_ints(ck, c[10]);
    for (int e : ck.at(c[11]).items) rb_d.push_back(as_ints(ck, e));
    up_rates = as_ints(ck, c[12]);
    up_init = as_int(ck, c[13]);
    up_k = as_ints(ck, c[14]);
    gin = as_int(ck, c[16]);
    const int srh = c[17];
    // config[17] is the sampling rate in Hz (official extract_small_model); some exporters store "32k" style text
    if (ck.at(srh).kind == pth::Kind::Int) {
      sr = int(ck.at(srh).i);
    } else if (ck.at(srh).kind == pth::Kind::Str) {
      const std::string& t = ck.at(srh).s;
      sr = t == "24k" ? 24000 : t == "32k" ? 32000 : t == "40k" ? 40000 : t == "48k" ? 48000 : 0;
    }
    // 24 kHz exists only as a RefineGAN layout
    if (sr != 32000 && sr != 40000 && sr != 48000 && !(refine && sr == 24000))
      throw std::runtime_error(refine ? "unsupported sampling rate (expected 24000, 32000, 40000 or 48000)"
                                      : "unsupported sampling rate (expected 32000, 40000 or 48000)");
    feat_dim = 768;
    const int eg = ck.get(wd_, "emb_g.weight");
    if (eg < 0) throw std::runtime_error("emb_g.weight missing");
    n_speakers = int(ck.at(eg).tensor.shape.at(0));
    if (rb_k.size() != 3 || rb_d.size() != 3 || up_rates.size() != 4 || up_k.size() != 4 || hidden != inter ||
        hidden % (16 * n_heads) != 0 || filter % 16 != 0 || up_init % 256 != 0 || n_heads > 8 || n_layers > 16)
      throw std::runtime_error("unsupported model configuration (supported: RVC v2 with 4 upsampling stages and 3 "
                               "resblock kernels, i.e. the official v2 32k / 40k / 48k layouts)");
    for (auto& d : rb_d)
      if (d.size() != 3) throw std::runtime_error("unsupported resblock dilations");
    for (int u : up_rates) upp *= u;
    if (upp % 8 != 0) throw std::runtime_error("total upsampling must be a multiple of 8");
    // one feature frame is 10 ms: the v2 configurations (32k: 10*8*2*2, 40k: 10*10*2*2, 48k: 12*10*2*2) satisfy this;
    // the v1-style 5-stage layouts are rejected by the 4-stage check above.
    if (upp * 100 != sr) throw std::runtime_error("upsampling product does not match the sampling rate (sr / 100)");
    // RefineGAN: the F0 branch starts from 16 channels and doubles four times, which fixes the width at 512
    if (refine && up_init != 512) throw std::runtime_error("unsupported RefineGAN configuration (upsample_initial_channel must be 512)");
    for (int u : up_rates)
      if (refine && u % 2 != 0) throw std::runtime_error("unsupported RefineGAN configuration (odd upsampling rate)");

    pre_ch_ = refine ? up_init / 2 : up_init;
  }

  // ======================= exact-tail planning =======================
  // First row (relative to frame `dstart`) that each decoder op has to compute so that every
  // value it produces is exact.  All zero when the decoder starts at frame 0 or with the
  // official semantics.  Returns true when the first exact output sample is <= the first
  // requested one.
  int s_pre_ = 0, s_up_[4] = {}, s_x_[4] = {}, s_c1_[4][3][3] = {}, s_c2_[4][3][3] = {}, s_post_ = 0;
  bool plan(int z0) {
    const bool ctx = opt.exact_tail && z0 > 0;
    int v = ctx ? 3 : 0;  // conv_pre, k=7
    s_pre_ = v;
    for (int i = 0; i < 4; ++i) {
      const int u = up_rates[size_t(i)];
      const int taps = (up_k[size_t(i)] + u - 1) / u;
      s_up_[i] = ctx ? v + taps - 1 : 0;
      v = s_up_[i] * u;
      s_x_[i] = v;
      int vmax = v;
      for (int j = 0; j < 3; ++j) {
        int w = v;
        for (int m = 0; m < 3; ++m) {
          const int k = rb_k[size_t(j)], d = rb_d[size_t(j)][size_t(m)];
          w += ctx ? (k * d - d) / 2 : 0;
          s_c1_[i][j][m] = w;
          w += ctx ? (k - 1) / 2 : 0;
          s_c2_[i][j][m] = w;
        }
        vmax = w > vmax ? w : vmax;
      }
      v = vmax;
    }
    const int need = (head - z0) * upp;
    s_post_ = need;
    return v + (ctx ? 3 : 0) <= need;
  }
  // ======================= right-end planning (skip_tail) =======================
  // One past the last row (relative to frame `dstart`) that each decoder op has to compute so that every requested
  // sample is exact: the requested range plus the right receptive field of everything downstream.  These are the
  // buffer lengths when skip_tail is 0.  Ends are rounded up to whole micro-kernel tiles (6 rows from the start
  // row), so every computed row goes through the same arithmetic as in a full-length decode.
  int e_pre_ = 0, e_up_[4] = {}, e_x_[4] = {}, e_in_[4][3][3] = {}, e_c1_[4][3][3] = {}, e_c2_[4][3][3] = {};
  int e_mix_[4] = {}, e_post_ = 0;
  static int tile_end(int start, int end, int len) {
    const int e = start + (end - start + 5) / 6 * 6;
    return e < len ? e : len;
  }
  void plan_end() {
    int len[4], n = Td;
    for (int i = 0; i < 4; ++i) len[i] = n *= up_rates[size_t(i)];
    e_post_ = (Td - opt.skip_tail) * upp;
    int need = std::min(len[3], e_post_ + post_k_ / 2);  // conv_post
    for (int i = 3; i >= 0; --i) {
      const int L = len[i], u = up_rates[size_t(i)];
      e_mix_[i] = need;
      int x = 0;
      for (int j = 0; j < 3; ++j) {
        int e = need;
        for (int m = 2; m >= 0; --m) {
          const int k = rb_k[size_t(j)], d = rb_d[size_t(j)][size_t(m)];
          e_c2_[i][j][m] = tile_end(s_c2_[i][j][m], e, L);
          e_c1_[i][j][m] = tile_end(s_c1_[i][j][m], std::min(L, e_c2_[i][j][m] + (k - 1) / 2), L);
          e = std::min(L, e_c1_[i][j][m] + (k * d - d) / 2);
          e_in_[i][j][m] = e;
        }
        x = e > x ? e : x;
      }
      e_x_[i] = tile_end(s_x_[i], x, L);
      // n input rows of the transposed convolution give n * u output rows and read one input row further
      e_up_[i] = tile_end(s_up_[i], (e_x_[i] + u - 1) / u, L / u);
      need = std::min(L / u, e_up_[i] + 1);
    }
    e_pre_ = tile_end(s_pre_, need, Td);
  }
  // convolution restricted to output rows [start, T)
  void crun(const PackedConv& pc, const float* src, int src_C, float* dst, int dst_C, const float* add, int start,
            int T_, Post post = Post::None, float slope = 0.f) {
    const auto& sb = pc.sub[0];
    ConvIO io;
    io.src = src + ptrdiff_t(start) * sb.x_t * src_C;
    io.src_C = src_C;
    io.dst = dst + ptrdiff_t(start) * sb.d_t * dst_C;
    io.dst_C = dst_C;
    io.add = add ? add + ptrdiff_t(start) * sb.d_t * dst_C : nullptr;
    io.T = T_ - start;
    io.post = post;
    io.slope = slope;
    conv_run(ex_, pc, io);
  }

  // ======================= element-wise helpers =======================
  template <class F>
  void par_range(int n, int grain, F&& f) {
    int nt = (n + grain - 1) / grain;
    const int lim = ex_.pool->threads() * 2;
    if (nt > lim) nt = lim;
    if (nt <= 1) { f(0, n); return; }
    ex_.pool->parallel(nt, [&](int task, int) {
      f(int(int64_t(n) * task / nt), int(int64_t(n) * (task + 1) / nt));
    });
  }
  // dst = lrelu(src * mul, slope); n floats multiple of 8, both 32-byte aligned
  void lrelu_copy(float* dst, const float* src, size_t n, float slope) {
    par_range(int(n / 8), 4096, [&](int a, int b) {
      const __m256 sl = _mm256_set1_ps(slope);
      for (int i = a; i < b; ++i) _mm256_store_ps(dst + 8 * i, simd::lrelu(_mm256_load_ps(src + 8 * i), sl));
    });
  }

  // ======================= TextEncoder =======================
  struct EncLayer {
    PackedConv qkv, o, ffn1, ffn2;
    std::vector<float> rel_k, rel_v, g1, b1, g2, b2;
  };
  PackedConv emb_phone_, proj_;
  std::vector<float> emb_pitch_;
  std::vector<EncLayer> enc_;
  Seq X_, QKV_, ATT_, F_, STATS_, Z_;
  float* P_ = nullptr;  // [heads][T][Tp]
  int Tp_ = 0, win_ = 10;

  void build_encoder(const pth::Checkpoint& ck) {
    auto ep = raw_conv_linear(ck, "enc_p.emb_phone", hidden, feat_dim);
    emb_phone_ = pack_conv(ar_, ep.w.data(), ep.b.data(), nullptr, hidden, feat_dim, 1, 1, 1, 0, half_);
    if (has_f0) emb_pitch_ = get(ck, wd_, "enc_p.emb_pitch.weight", {256, hidden});
    const int kc = hidden / n_heads;
    enc_.resize(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      const std::string a = "enc_p.encoder.attn_layers." + std::to_string(l);
      const std::string f = "enc_p.encoder.ffn_layers." + std::to_string(l);
      EncLayer& L = enc_[size_t(l)];
      // q, k, v fused into one 1x1 convolution with 3*hidden outputs
      std::vector<float> w, b;
      for (const char* n : {".conv_q", ".conv_k", ".conv_v"}) {
        auto r = raw_conv(ck, a + n, hidden, hidden, 1);
        w.insert(w.end(), r.w.begin(), r.w.end());
        b.insert(b.end(), r.b.begin(), r.b.end());
      }
      L.qkv = pack_conv(ar_, w.data(), b.data(), nullptr, 3 * hidden, hidden, 1, 1, 1, 0, half_);
      L.o = conv(ck, a + ".conv_o", hidden, hidden, 1);
      L.rel_k = get(ck, wd_, a + ".emb_rel_k", {1, 2 * win_ + 1, kc});
      L.rel_v = get(ck, wd_, a + ".emb_rel_v", {1, 2 * win_ + 1, kc});
      L.ffn1 = conv(ck, f + ".conv_1", filter, hidden, ffn_k, 1, (ffn_k - 1) / 2);
      L.ffn2 = conv(ck, f + ".conv_2", hidden, filter, ffn_k, 1, (ffn_k - 1) / 2);
      L.g1 = get(ck, wd_, "enc_p.encoder.norm_layers_1." + std::to_string(l) + ".gamma", {hidden});
      L.b1 = get(ck, wd_, "enc_p.encoder.norm_layers_1." + std::to_string(l) + ".beta", {hidden});
      L.g2 = get(ck, wd_, "enc_p.encoder.norm_layers_2." + std::to_string(l) + ".gamma", {hidden});
      L.b2 = get(ck, wd_, "enc_p.encoder.norm_layers_2." + std::to_string(l) + ".beta", {hidden});
    }
    proj_ = conv(ck, "enc_p.proj", 2 * inter, hidden, 1);
    const int pad = ffn_k;  // >= k/2
    X_ = Seq::make(ar_, T, hidden, pad);
    QKV_ = Seq::make(ar_, T, 3 * hidden, 0);
    ATT_ = Seq::make(ar_, T, hidden, 0);
    F_ = Seq::make(ar_, T, filter, pad);
    STATS_ = Seq::make(ar_, Tf, 2 * inter, 0);
    Z_ = Seq::make(ar_, Tf, inter, 0);
    Tp_ = (T + 7) / 8 * 8;
    P_ = ar_.floats(size_t(n_heads) * T * Tp_);
  }
  RawConv raw_conv_linear(const pth::Checkpoint& ck, const std::string& p, int out, int in) {
    RawConv r;
    r.w = get(ck, wd_, p + ".weight", {out, in});
    r.b = get(ck, wd_, p + ".bias", {out});
    return r;
  }

  static RVCN_INLINE float dot(const float* a, const float* b, int n) {  // n multiple of 16
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 16) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    return simd::hsum(_mm256_add_ps(s0, s1));
  }

  void attention_rows(const EncLayer& L, int h, int ia, int ib) {
    const int kc = hidden / n_heads;
    const float scale = 1.0f / std::sqrt(float(kc));
    for (int i = ia; i < ib; ++i) {
      float* p = P_ + (size_t(h) * T + i) * Tp_;
      const float* q = QKV_.row(i) + h * kc;
      for (int j = 0; j < T; ++j) p[j] = dot(q, QKV_.row(j) + hidden + h * kc, kc);
      const int r0 = i - win_ < 0 ? 0 : i - win_, r1 = i + win_ >= T ? T - 1 : i + win_;
      for (int j = r0; j <= r1; ++j) p[j] += dot(q, L.rel_k.data() + size_t(j - i + win_) * kc, kc);
      float m = -INFINITY;
      for (int j = 0; j < T; ++j) {
        p[j] *= scale;
        m = p[j] > m ? p[j] : m;
      }
      for (int j = T; j < Tp_; ++j) p[j] = -INFINITY;
      const __m256 vm = _mm256_set1_ps(m);
      __m256 sum = _mm256_setzero_ps();
      for (int j = 0; j < Tp_; j += 8) {
        __m256 e = simd::exp(_mm256_sub_ps(_mm256_loadu_ps(p + j), vm));
        if (j + 8 > T) {
          alignas(32) float tmp[8];
          _mm256_store_ps(tmp, e);
          for (int u = T - j; u < 8; ++u) tmp[u] = 0.f;
          e = _mm256_load_ps(tmp);
        }
        _mm256_storeu_ps(p + j, e);
        sum = _mm256_add_ps(sum, e);
      }
      const __m256 inv = _mm256_set1_ps(1.0f / simd::hsum(sum));
      for (int j = 0; j < Tp_; j += 8) _mm256_storeu_ps(p + j, _mm256_mul_ps(_mm256_loadu_ps(p + j), inv));
      // output = sum_j p_ij v_j + sum_r p_i,i+r E_v[r]
      float* o = ATT_.row(i) + h * kc;
      for (int c = 0; c < kc; c += 8) _mm256_storeu_ps(o + c, _mm256_setzero_ps());
      for (int j = 0; j < T; ++j) {
        const __m256 pj = _mm256_set1_ps(p[j]);
        const float* v = QKV_.row(j) + 2 * hidden + h * kc;
        for (int c = 0; c < kc; c += 8)
          _mm256_storeu_ps(o + c, _mm256_fmadd_ps(pj, _mm256_loadu_ps(v + c), _mm256_loadu_ps(o + c)));
      }
      for (int j = r0; j <= r1; ++j) {
        const __m256 pj = _mm256_set1_ps(p[j]);
        const float* v = L.rel_v.data() + size_t(j - i + win_) * kc;
        for (int c = 0; c < kc; c += 8)
          _mm256_storeu_ps(o + c, _mm256_fmadd_ps(pj, _mm256_loadu_ps(v + c), _mm256_loadu_ps(o + c)));
      }
    }
  }

  void layer_norm(Seq& x, const std::vector<float>& gamma, const std::vector<float>& beta) {
    const int C = x.C;
    const float invc = 1.0f / float(C);
    for (int t = 0; t < x.T; ++t) {
      float* r = x.row(t);
      __m256 s = _mm256_setzero_ps();
      for (int c = 0; c < C; c += 8) s = _mm256_add_ps(s, _mm256_load_ps(r + c));
      const __m256 mean = _mm256_set1_ps(simd::hsum(s) * invc);
      __m256 v = _mm256_setzero_ps();
      for (int c = 0; c < C; c += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_load_ps(r + c), mean);
        v = _mm256_fmadd_ps(d, d, v);
      }
      const __m256 inv = _mm256_set1_ps(1.0f / std::sqrt(simd::hsum(v) * invc + 1e-5f));
      for (int c = 0; c < C; c += 8) {
        const __m256 d = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(r + c), mean), inv);
        _mm256_store_ps(r + c, _mm256_fmadd_ps(d, _mm256_loadu_ps(gamma.data() + c), _mm256_loadu_ps(beta.data() + c)));
      }
    }
  }

  void encoder(const float* phone, const int32_t* pitch, const float* rnd) {
    double e0 = now_ms(), e1;
    auto lap = [&](int i) { e1 = now_ms(); prof_enc[i] += e1 - e0; e0 = e1; };
    ConvIO io;
    io.src = phone; io.src_C = feat_dim; io.dst = X_.p; io.dst_C = hidden; io.T = T;
    conv_run(ex_, emb_phone_, io);
    {
      const __m256 sc = _mm256_set1_ps(std::sqrt(float(hidden))), sl = _mm256_set1_ps(0.1f);
      for (int t = 0; t < T; ++t) {
        float* r = X_.row(t);
        if (!has_f0) {  // no pitch embedding: x = lrelu(emb_phone(phone) * sqrt(hidden))
          for (int c = 0; c < hidden; c += 8)
            _mm256_store_ps(r + c, simd::lrelu(_mm256_mul_ps(_mm256_load_ps(r + c), sc), sl));
          continue;
        }
        int pi = pitch[t];
        pi = pi < 0 ? 0 : pi > 255 ? 255 : pi;
        const float* e = emb_pitch_.data() + size_t(pi) * hidden;
        for (int c = 0; c < hidden; c += 8) {
          __m256 v = _mm256_mul_ps(_mm256_add_ps(_mm256_load_ps(r + c), _mm256_loadu_ps(e + c)), sc);
          _mm256_store_ps(r + c, simd::lrelu(v, sl));
        }
      }
    }
    lap(0);
    for (EncLayer& L : enc_) {
      io = ConvIO();
      io.src = X_.p; io.src_C = hidden; io.dst = QKV_.p; io.dst_C = 3 * hidden; io.T = T;
      conv_run(ex_, L.qkv, io);
      lap(1);
      const int chunk = 8, nch = (T + chunk - 1) / chunk;
      ex_.pool->parallel(n_heads * nch, [&](int task, int) {
        const int h = task / nch, a = (task % nch) * chunk;
        attention_rows(L, h, a, a + chunk < T ? a + chunk : T);
      });
      io = ConvIO();
      io.src = ATT_.p; io.src_C = hidden; io.dst = X_.p; io.dst_C = hidden; io.add = X_.p; io.T = T;
      lap(2);
      conv_run(ex_, L.o, io);
      layer_norm(X_, L.g1, L.b1);
      lap(3);
      io = ConvIO();
      io.src = X_.p; io.src_C = hidden; io.dst = F_.p; io.dst_C = filter; io.T = T; io.post = Post::Relu;
      conv_run(ex_, L.ffn1, io);
      lap(4);
      io = ConvIO();
      io.src = F_.p; io.src_C = filter; io.dst = X_.p; io.dst_C = hidden; io.add = X_.p; io.T = T;
      conv_run(ex_, L.ffn2, io);
      layer_norm(X_, L.g2, L.b2);
      lap(5);
    }
    io = ConvIO();
    io.src = X_.row(flow_head); io.src_C = hidden; io.dst = STATS_.p; io.dst_C = 2 * inter; io.T = Tf;
    conv_run(ex_, proj_, io);
    const __m256 k = _mm256_set1_ps(0.66666f);
    for (int t = 0; t < Tf; ++t) {
      const float* s = STATS_.row(t);
      const float* n = rnd + size_t(t) * inter;
      float* z = Z_.row(t);
      for (int c = 0; c < inter; c += 8) {
        const __m256 e = simd::exp(_mm256_load_ps(s + inter + c));
        const __m256 v = _mm256_mul_ps(_mm256_mul_ps(e, _mm256_loadu_ps(n + c)), k);
        _mm256_store_ps(z + c, _mm256_add_ps(_mm256_load_ps(s + c), v));
      }
    }
    lap(6);
  }

  // ======================= Flow (reverse) =======================
  struct FlowLayer {
    PackedConv pre, post_neg;
    PackedConv in[4], res[4], skip[4];
    std::vector<float> cond_w, cond_b;  // [2*hidden*layers][gin]
    std::vector<float> in_bias0[4];
    float* in_bias[4] = {};
  };
  std::vector<FlowLayer> flow_;
  Seq H_, XIN_, ACT_, OUT_;

  void build_flow(const pth::Checkpoint& ck) {
    if (flow_layers > 4) throw std::runtime_error("flow layers");
    const int half_c = inter / 2;
    if (half_c % 16 != 0) throw std::runtime_error("inter/2 must be a multiple of 16");
    flow_.resize(size_t(n_flows));
    for (int f = 0; f < n_flows; ++f) {
      const std::string p = "flow.flows." + std::to_string(2 * f);
      FlowLayer& L = flow_[size_t(f)];
      L.pre = conv(ck, p + ".pre", hidden, half_c, 1);
      {
        auto r = raw_conv(ck, p + ".post", half_c, hidden, 1);
        for (auto& v : r.w) v = -v;
        for (auto& v : r.b) v = -v;
        L.post_neg = pack_conv(ar_, r.w.data(), r.b.data(), nullptr, half_c, hidden, 1, 1, 1, 0, half_);
      }
      auto cr = raw_conv(ck, p + ".enc.cond_layer", 2 * hidden * flow_layers, gin, 1);
      L.cond_w = cr.w;
      L.cond_b = cr.b;
      for (int i = 0; i < flow_layers; ++i) {
        const std::string s = std::to_string(i);
        // dilation_rate = 1 -> dilation 1, padding (k-1)/2
        L.in[i] = conv(ck, p + ".enc.in_layers." + s, 2 * hidden, hidden, flow_k, 1, (flow_k - 1) / 2);
        L.in_bias0[i].assign(L.in[i].bias, L.in[i].bias + 2 * hidden);
        L.in_bias[i] = const_cast<float*>(L.in[i].bias);
        const bool last = i == flow_layers - 1;
        const int rs = last ? hidden : 2 * hidden;
        const bool half = half_;
        auto r = raw_conv(ck, p + ".enc.res_skip_layers." + s, rs, hidden, 1, true, half);
        const float* sc = r.scale.empty() ? nullptr : r.scale.data();
        if (!last) {
          L.res[i] = pack_conv(ar_, r.w.data(), r.b.data(), sc, hidden, hidden, 1, 1, 1, 0, half);
          L.skip[i] = pack_conv(ar_, r.w.data() + size_t(hidden) * hidden, r.b.data() + hidden,
                                sc ? sc + hidden : nullptr, hidden, hidden, 1, 1, 1, 0, half);
        } else {
          L.skip[i] = pack_conv(ar_, r.w.data(), r.b.data(), sc, hidden, hidden, 1, 1, 1, 0, half);
        }
      }
    }
    H_ = Seq::make(ar_, Tf, hidden, flow_k);
    XIN_ = Seq::make(ar_, Tf, 2 * hidden, 0);
    ACT_ = Seq::make(ar_, Tf, hidden, 0);
    OUT_ = Seq::make(ar_, Tf, hidden, 0);
  }

  void flow() {
    const int half_c = inter / 2;
    for (int f = n_flows - 1; f >= 0; --f) {
      FlowLayer& L = flow_[size_t(f)];
      // Flip (channel reversal)
      for (int t = 0; t < Tf; ++t) {
        float* r = Z_.row(t);
        const __m256i idx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
        for (int c = 0; c < half_c; c += 8) {
          const __m256 a = _mm256_permutevar8x32_ps(_mm256_load_ps(r + c), idx);
          const __m256 b = _mm256_permutevar8x32_ps(_mm256_load_ps(r + inter - 8 - c), idx);
          _mm256_store_ps(r + c, b);
          _mm256_store_ps(r + inter - 8 - c, a);
        }
      }
      ConvIO io;
      io.src = Z_.p; io.src_C = inter; io.dst = H_.p; io.dst_C = hidden; io.T = Tf;
      conv_run(ex_, L.pre, io);
      for (int i = 0; i < flow_layers; ++i) {
        io = ConvIO();
        io.src = H_.p; io.src_C = hidden; io.dst = XIN_.p; io.dst_C = 2 * hidden; io.T = Tf;
        conv_run(ex_, L.in[i], io);
        par_range(Tf, 8, [&](int a, int b) {
          for (int t = a; t < b; ++t) {
            const float* x = XIN_.row(t);
            float* y = ACT_.row(t);
            for (int c = 0; c < hidden; c += 8)
              _mm256_store_ps(y + c, _mm256_mul_ps(simd::tanh(_mm256_load_ps(x + c)),
                                                   simd::sigmoid(_mm256_load_ps(x + hidden + c))));
          }
        });
        if (i < flow_layers - 1) {
          io = ConvIO();
          io.src = ACT_.p; io.src_C = hidden; io.dst = H_.p; io.dst_C = hidden; io.add = H_.p; io.T = Tf;
          conv_run(ex_, L.res[i], io);
        }
        io = ConvIO();
        io.src = ACT_.p; io.src_C = hidden; io.dst = OUT_.p; io.dst_C = hidden; io.T = Tf;
        io.add = i == 0 ? nullptr : OUT_.p;
        conv_run(ex_, L.skip[i], io);
      }
      io = ConvIO();
      io.src = OUT_.p; io.src_C = hidden; io.dst = Z_.p + half_c; io.dst_C = inter; io.add = Z_.p + half_c;
      io.T = Tf;
      conv_run(ex_, L.post_neg, io);
    }
  }

  // ======================= NSF-HiFiGAN generator =======================
  struct Stage {
    int C = 0, T = 0;
    PackedConv up, noise;
    PackedConv c1[3][3], c2[3][3];
    Seq U, X, A0, A, B, R, S;
  };
  PackedConv conv_pre_;
  std::vector<float> pre_bias0_, dec_cond_w_, dec_cond_b_, emb_g_, post_w_;
  float* pre_bias_ = nullptr;
  int pre_ch_ = 0;  // channels the speaker embedding is added to (HiFi-GAN: conv_pre, RefineGAN: mel_conv)
  float lin_w_ = 1.f, lin_b_ = 0.f;
  Stage st_[4];
  Seq ZD_, HAR_, PST_;
  int post_k_ = 7;
  std::vector<float*> scratch_;

  void build_decoder(const pth::Checkpoint& ck) {
    emb_g_ = get(ck, wd_, "emb_g.weight", {n_speakers, gin});
    conv_pre_ = conv(ck, "dec.conv_pre", up_init, inter, 7, 1, 3);
    pre_bias0_.assign(conv_pre_.bias, conv_pre_.bias + up_init);
    pre_bias_ = const_cast<float*>(conv_pre_.bias);
    auto cr = raw_conv(ck, "dec.cond", up_init, gin, 1);
    dec_cond_w_ = cr.w;
    dec_cond_b_ = cr.b;
    if (has_f0) {
      lin_w_ = get(ck, wd_, "dec.m_source.l_linear.weight", {1, 1})[0];
      lin_b_ = get(ck, wd_, "dec.m_source.l_linear.bias", {1})[0];
    }
    ZD_ = Seq::make(ar_, Td, inter, 4);
    if (has_f0) HAR_ = Seq::make(ar_, Td * upp, 1, 128);
    int Tcur = Td, Cin = up_init;
    for (int i = 0; i < 4; ++i) {
      Stage& s = st_[i];
      const int u = up_rates[size_t(i)], k = up_k[size_t(i)];
      s.C = Cin / 2;
      s.T = Tcur * u;
      if (s.C % 16 != 0 || (k - u) % 2 != 0) throw std::runtime_error("unsupported upsample geometry");
      {
        // weight_norm on ConvTranspose1d: dim 0 is the INPUT channel
        RawConv r = raw_conv(ck, "dec.ups." + std::to_string(i), Cin, s.C, k, false);
        auto b = get(ck, wd_, "dec.ups." + std::to_string(i) + ".bias", {s.C});
        s.up = pack_conv_transpose(ar_, r.w.data(), b.data(), Cin, s.C, k, u, (k - u) / 2);
      }
      if (has_f0) {
        int stride = 1;
        for (int m = i + 1; m < 4; ++m) stride *= up_rates[size_t(m)];
        const int nk = i + 1 < 4 ? stride * 2 : 1, npad = i + 1 < 4 ? stride / 2 : 0;
        if (npad > HAR_.pad) throw std::runtime_error("noise conv padding too large");
        RawConv r = raw_conv(ck, "dec.noise_convs." + std::to_string(i), s.C, 1, nk);
        s.noise = pack_conv(ar_, r.w.data(), r.b.data(), nullptr, s.C, 1, nk, stride, 1, npad, false);
      }
      int maxpad = 1;
      for (int j = 0; j < 3; ++j) {
        const std::string p = "dec.resblocks." + std::to_string(i * 3 + j);
        const int kk = rb_k[size_t(j)];
        for (int m = 0; m < 3; ++m) {
          const int d = rb_d[size_t(j)][size_t(m)];
          const int pad = (kk * d - d) / 2;
          maxpad = pad > maxpad ? pad : maxpad;
          s.c1[j][m] = conv(ck, p + ".convs1." + std::to_string(m), s.C, s.C, kk, d, pad);
          s.c2[j][m] = conv(ck, p + ".convs2." + std::to_string(m), s.C, s.C, kk, 1, (kk - 1) / 2);
        }
      }
      s.U = Seq::make(ar_, Tcur, Cin, 2);
      s.X = Seq::make(ar_, s.T, s.C, 0);
      s.A0 = Seq::make(ar_, s.T, s.C, maxpad);
      s.A = Seq::make(ar_, s.T, s.C, maxpad);
      s.B = Seq::make(ar_, s.T, s.C, maxpad);
      s.R = Seq::make(ar_, s.T, s.C, 0);
      s.S = Seq::make(ar_, s.T, s.C, 0);
      Tcur = s.T;
      Cin = s.C;
    }
    post_w_ = get(ck, wd_, "dec.conv_post.weight", {1, Cin, post_k_});  // -> [k][c]
    {
      std::vector<float> w(size_t(post_k_) * Cin);
      for (int c = 0; c < Cin; ++c)
        for (int k = 0; k < post_k_; ++k) w[size_t(k) * Cin + c] = post_w_[size_t(c) * post_k_ + k];
      post_w_ = w;
    }
    if (has(ck, wd_, "dec.conv_post.bias")) throw std::runtime_error("conv_post with bias is not supported");
    PST_ = Seq::make(ar_, Tcur, Cin, post_k_);
    for (int i = 0; i < 4; ++i) {
      const Stage& s = st_[i];
      macs[P_UP0 + 5 * i] = s.up.macs_per_t * uint64_t(e_up_[i] - s_up_[i]) +
                            (has_f0 ? s.noise.macs_per_t * uint64_t(e_x_[i] - s_x_[i]) : 0);
      for (int j = 0; j < 3; ++j)
        for (int m = 0; m < 3; ++m)
          macs[P_RB0_0 + 5 * i + j] += s.c1[j][m].macs_per_t * uint64_t(e_c1_[i][j][m] - s_c1_[i][j][m]) +
                                       s.c2[j][m].macs_per_t * uint64_t(e_c2_[i][j][m] - s_c2_[i][j][m]);
    }
    macs[P_PRE] = conv_pre_.macs_per_t * uint64_t(e_pre_ - s_pre_);
    macs[P_POST] = uint64_t(post_k_) * Cin * uint64_t(e_post_ - s_post_);
  }

  void source(const float* f0, const float* noise) {
    // SineGen (harmonic_num = 0) + l_linear + tanh, replicating the float32 evaluation order
    // of the reference (cumsum accumulates in double like torch's CPU kernel).
    float* har = HAR_.p;
    const float two_pi = float(2.0 * M_PI);
    const float na_v = 0.003f, na_u = float(0.1 / 3.0);
    double cum = 0.0;
    float prev = 0.f;
    alignas(32) float ramp[8];
    // official semantics: the phase starts at the first decoded frame; exact tail: at frame 0
    const int first = opt.exact_tail ? 0 : dstart;
    for (int fr = first; fr < T; ++fr) {
      const int i = fr - dstart;
      const float f = f0[fr];
      const float base = f / float(sr);
      if (i < 0) {
        cum += double(std::fmod(base * float(upp) + 0.5f, 1.0f) - 0.5f);
        prev = std::fmod(float(cum), 1.0f);
        continue;
      }
      const float uv = f > 0.f ? 1.f : 0.f;
      const __m256 vb = _mm256_set1_ps(base), vp = _mm256_set1_ps(prev), v2pi = _mm256_set1_ps(two_pi);
      const __m256 vuv = _mm256_set1_ps(uv), vna = _mm256_set1_ps(uv * na_v + (1.f - uv) * na_u);
      const __m256 amp = _mm256_set1_ps(0.1f), lw = _mm256_set1_ps(lin_w_), lb = _mm256_set1_ps(lin_b_);
      float* o = har + size_t(i) * upp;
      const float* nz = noise + size_t(i) * upp;
      for (int n = 0; n < upp; n += 8) {
        for (int u = 0; u < 8; ++u) ramp[u] = float(n + u + 1);
        const __m256 rad = _mm256_add_ps(_mm256_mul_ps(vb, _mm256_load_ps(ramp)), vp);
        __m256 s = _mm256_mul_ps(simd::sin(_mm256_mul_ps(v2pi, rad)), amp);
        s = _mm256_add_ps(_mm256_mul_ps(s, vuv), _mm256_mul_ps(vna, _mm256_loadu_ps(nz + n)));
        s = simd::tanh(_mm256_add_ps(_mm256_mul_ps(s, lw), lb));
        _mm256_storeu_ps(o + n, s);
      }
      const float last = base * float(upp);
      const float rad2 = std::fmod(last + 0.5f, 1.0f) - 0.5f;
      cum += double(rad2);
      prev = std::fmod(float(cum), 1.0f);
    }
  }

  void resblocks(Stage& s, int i, double& t0) {
    // every op stops at its planned end (the whole buffer unless skip_tail is set)
    lrelu_copy(s.A0.p, s.X.p, size_t(e_x_[i]) * s.C, 0.1f);
    for (int j = 0; j < 3; ++j) {
      Seq& R = j == 0 ? s.S : s.R;
      for (int m = 0; m < 3; ++m) {
        crun(s.c1[j][m], m == 0 ? s.A0.p : s.A.p, s.C, s.B.p, s.C, nullptr, s_c1_[i][j][m], e_c1_[i][j][m], Post::LRelu,
             0.1f);
        crun(s.c2[j][m], s.B.p, s.C, R.p, s.C, m == 0 ? s.X.p : R.p, s_c2_[i][j][m], e_c2_[i][j][m]);
        if (m < 2) lrelu_copy(s.A.p, R.p, size_t(e_in_[i][j][m + 1]) * s.C, 0.1f);
      }
      if (j == 1) {  // S = r0 + r1 (r2 is added in the mix pass)
        float* S = s.S.p;
        const float* Rp = s.R.p;
        par_range(e_mix_[i] * s.C / 8, 4096, [&](int lo, int hi) {
          for (int q = lo; q < hi; ++q)
            _mm256_store_ps(S + 8 * q, _mm256_add_ps(_mm256_load_ps(S + 8 * q), _mm256_load_ps(Rp + 8 * q)));
        });
      }
      const double t1 = now_ms();
      prof[P_RB0_0 + 5 * i + j] += t1 - t0;
      t0 = t1;
    }
  }

  void decoder(const float* f0, const float* noise, float* audio) {
    if (refine) return rg_decoder(f0, noise, audio);
    double t0 = now_ms(), t1;
    if (has_f0) source(f0, noise);
    t1 = now_ms(); prof[P_SRC] += t1 - t0; t0 = t1;
    for (int t = 0; t < Td; ++t) std::memcpy(ZD_.row(t), Z_.row(dec_head + t), sizeof(float) * size_t(inter));
    crun(conv_pre_, ZD_.p, inter, st_[0].U.p, up_init, nullptr, s_pre_, e_pre_, Post::LRelu, 0.1f);
    t1 = now_ms(); prof[P_PRE] += t1 - t0; t0 = t1;
    for (int i = 0; i < 4; ++i) {
      Stage& s = st_[i];
      {
        const int qs = s_up_[i], u = up_rates[size_t(i)];
        ConvIO io;
        io.src = s.U.row(qs); io.src_C = s.U.C; io.dst = s.X.row(qs * u); io.dst_C = s.C; io.T = e_up_[i] - qs;
        conv_run(ex_, s.up, io);
      }
      if (has_f0) crun(s.noise, HAR_.p, 1, s.X.p, s.C, s.X.p, s_x_[i], e_x_[i]);
      t1 = now_ms(); prof[P_UP0 + 5 * i] += t1 - t0; t0 = t1;
      resblocks(s, i, t0);
      // x = (r0 + r1 + r2) / 3 ; then leaky_relu for the next stage (0.1) or conv_post (0.01)
      float* dst = i < 3 ? st_[i + 1].U.p : PST_.p;
      const float slope = i < 3 ? 0.1f : 0.01f;
      const float* a = s.S.p;
      const float* b = s.R.p;
      par_range(e_mix_[i] * s.C / 8, 4096, [&](int lo, int hi) {
        const __m256 three = _mm256_set1_ps(3.0f), sl = _mm256_set1_ps(slope);
        for (int q = lo; q < hi; ++q) {
          const __m256 v = _mm256_div_ps(_mm256_add_ps(_mm256_load_ps(a + 8 * q), _mm256_load_ps(b + 8 * q)), three);
          _mm256_store_ps(dst + 8 * q, simd::lrelu(v, sl));
        }
      });
      t1 = now_ms(); prof[P_MIX0 + 5 * i] += t1 - t0; t0 = t1;
    }
    // conv_post (C -> 1, k=7, no bias) + tanh: a dot product over k*C contiguous floats
    const int C = PST_.C, n = post_k_ * C;
    const float* w = post_w_.data();
    const int off = s_post_;  // first requested output sample (relative to frame dstart)
    par_range((e_post_ - off) / 8, 256, [&](int lo, int hi) {
      alignas(32) float tmp[8];
      for (int q = lo; q < hi; ++q) {
        for (int u = 0; u < 8; ++u) tmp[u] = dot(PST_.row(off + q * 8 + u - post_k_ / 2), w, n);
        _mm256_storeu_ps(audio + 8 * q, simd::tanh(_mm256_load_ps(tmp)));
      }
    });
    t1 = now_ms(); prof[P_POST] += t1 - t0;
  }


  // ======================= RefineGAN generator (Applio) =======================
  // Applio's RefineGANGenerator, inference path:
  //   source : F0 linearly interpolated to the output rate -> sine (fundamental only) + noise -> merge (1x1, tanh)
  //   F0 branch (U-Net encoder): pre_conv (1 -> 16, k7); then four times [leaky_relu, keep as skip, low-pass
  //            resample down by the upsampling rate of the matching stage (windowed sinc, Kaiser), conv k7 that
  //            doubles the channels]  -> 256 channels at the frame rate
  //   mel    : mel_conv (inter -> 256, k7) + speaker; concatenated with the F0 branch -> 512 channels
  //   stage i: leaky_relu, linear upsampling by rate[i], concatenation with the skip of the same rate,
  //            input_conv (k7, halves the channels), then three blocks in parallel (kernel 3 / 7 / 11):
  //            [x + noise * w -> leaky_relu] -> ResBlock (dilations 1, 3, 5) -> [x + noise * w -> leaky_relu];
  //            the stage output is the mean of the three
  //   out    : leaky_relu, conv_post (k7, no bias), tanh
  // All leaky_relu slopes are 0.2.  The decoder sees frames [dstart, T) only (official skip_head semantics).
  struct RStage {
    int Cin = 0, C = 0, Cd = 0, T = 0, u = 1;
    PackedConv in, c1[3][3], c2[3][3];
    std::vector<float> w_pre[3], w_post[3];  // AdaIN noise weights per channel
    Seq V;                // [T][Cin + Cd]: upsampled input | skip of the F0 branch
    Seq X, X0, A, B, R, S;
  };
  static constexpr int kRgK[3] = {3, 7, 11}, kRgD[3] = {1, 3, 5};
  RStage rg_[4];
  PackedConv rg_pre_, rg_down_[4], rg_mel_;
  Seq rg_rs_[4];                   // resampled F0 branch: input of rg_down_[j]
  std::vector<float> rg_fir_[4];   // low-pass kernels of the four down-samplings
  int rg_width_[4] = {}, rg_rate_[4] = {};
  Seq rg_u0_;                      // [Td][up_init]: mel_conv | F0 branch
  float* rg_f0_ = nullptr;         // [Td * upp] interpolated F0
  int rg_noise_ = 0;
  uint64_t rg_seed_ = 0x243F6A8885A308D3ull;

  // Standard-normal table: the inverse CDF at 65536 equally probable points.  One draw is a table read with 16
  // random bits, so the millions of values a call needs cost about as much as copying them.
  static const float* normal_table() {
    static const std::vector<float> tab = [] {
      std::vector<float> t(65536);
      for (int i = 0; i < 65536; ++i) t[size_t(i)] = float(inv_normal_cdf((i + 0.5) / 65536.0));
      return t;
    }();
    return tab.data();
  }
  // Inverse of the standard normal CDF (rational approximation by P. J. Acklam, relative error < 1.2e-9).
  static double inv_normal_cdf(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                               1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                               6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                               3.754408661907416e+00};
    const double lo = 0.02425;
    if (p < lo) {
      const double q = std::sqrt(-2 * std::log(p));
      return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (p > 1 - lo) return -inv_normal_cdf(1 - p);
    const double q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  struct FastRng {  // xoshiro256++
    uint64_t s[4];
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    explicit FastRng(uint64_t seed) {
      for (auto& v : s) {  // splitmix64
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        v = z ^ (z >> 31);
      }
    }
    RVCN_INLINE uint64_t next() {
      const uint64_t r = rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
      s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
      s[3] = rotl(s[3], 45);
      return r;
    }
    // n standard-normal values (n multiple of 4)
    RVCN_INLINE void normal(float* p, int n, const float* tab) {
      for (int i = 0; i < n; i += 4) {
        const uint64_t v = next();
        p[i] = tab[v & 0xffff];
        p[i + 1] = tab[(v >> 16) & 0xffff];
        p[i + 2] = tab[(v >> 32) & 0xffff];
        p[i + 3] = tab[v >> 48];
      }
    }
  };

  void build_refinegan(const pth::Checkpoint& ck) {
    emb_g_ = get(ck, wd_, "emb_g.weight", {n_speakers, gin});
    const int L = Td * upp;
    lin_w_ = get(ck, wd_, "dec.m_source.merge.0.weight", {1, 1})[0];
    lin_b_ = 0.f;
    HAR_ = Seq::make(ar_, L, 1, 8);
    rg_f0_ = ar_.floats(size_t(L) + 8);
    ZD_ = Seq::make(ar_, Td, inter, 4);
    // ---- stages (channels and lengths) ----
    int Tcur = Td, Cin = up_init;
    rg_noise_ = L;
    for (int i = 0; i < 4; ++i) {
      RStage& s = rg_[i];
      s.u = up_rates[size_t(i)];
      s.Cin = Cin;
      s.C = Cin / 2;
      s.Cd = Cin / 4;
      s.T = Tcur * s.u;
      const std::string p = "dec.upsample_conv_blocks." + std::to_string(i);
      {
        RawConv r = raw_conv(ck, p + ".input_conv", s.C, s.Cin + s.Cd, 7);
        s.in = pack_conv(ar_, r.w.data(), r.b.data(), nullptr, s.C, s.Cin + s.Cd, 7, 1, 1, 3, half_);
      }
      int maxpad = 1;
      for (int j = 0; j < 3; ++j) {
        const std::string b = p + ".blocks." + std::to_string(j);
        s.w_pre[j] = get(ck, wd_, b + ".0.weight", {s.C});
        s.w_post[j] = get(ck, wd_, b + ".2.weight", {s.C});
        const int kk = kRgK[j];
        for (int m = 0; m < 3; ++m) {
          const int d = kRgD[m], pad = (kk * d - d) / 2;
          maxpad = pad > maxpad ? pad : maxpad;
          s.c1[j][m] = conv(ck, b + ".1.convs1." + std::to_string(m), s.C, s.C, kk, d, pad);
          s.c2[j][m] = conv(ck, b + ".1.convs2." + std::to_string(m), s.C, s.C, kk, 1, (kk - 1) / 2);
        }
      }
      s.V = Seq::make(ar_, s.T, s.Cin + s.Cd, 3);
      s.X = Seq::make(ar_, s.T, s.C, 0);
      s.X0 = Seq::make(ar_, s.T, s.C, 0);
      s.A = Seq::make(ar_, s.T, s.C, maxpad);
      s.B = Seq::make(ar_, s.T, s.C, maxpad);
      s.R = Seq::make(ar_, s.T, s.C, 0);
      s.S = Seq::make(ar_, s.T, s.C, 0);
      rg_noise_ += 6 * s.T * s.C;
      macs[P_UP0 + 5 * i] = s.in.macs_per_t * uint64_t(s.T);
      for (int j = 0; j < 3; ++j)
        for (int m = 0; m < 3; ++m)
          macs[P_RB0_0 + 5 * i + j] += (s.c1[j][m].macs_per_t + s.c2[j][m].macs_per_t) * uint64_t(s.T);
      Tcur = s.T;
      Cin = s.C;
    }
    // ---- F0 branch: pre_conv, then down-sampling j = 0..3 by the rate of stage 3 - j ----
    {
      RawConv r = raw_conv(ck, "dec.pre_conv", 16, 1, 7);
      rg_pre_ = pack_conv(ar_, r.w.data(), r.b.data(), nullptr, 16, 1, 7, 1, 1, 3, false);
      macs[P_SRC] = rg_pre_.macs_per_t * uint64_t(L);
    }
    int Tb = L, Cb = 16;
    for (int j = 0; j < 4; ++j) {
      const int r = up_rates[size_t(3 - j)];
      rg_rate_[j] = r;
      rg_fir_[j] = rg_kernel(r, rg_width_[j]);
      Tb /= r;
      rg_rs_[j] = Seq::make(ar_, Tb, Cb, 3);
      rg_down_[j] = conv(ck, "dec.downsample_blocks." + std::to_string(j), 2 * Cb, Cb, 7, 1, 3);
      macs[P_SRC] += rg_down_[j].macs_per_t * uint64_t(Tb) + uint64_t(Tb) * Cb * rg_fir_[j].size();
      Cb *= 2;
    }
    if (Tb != Td || Cb != up_init / 2) throw std::runtime_error("internal error (RefineGAN F0 branch)");
    // ---- mel_conv + speaker ----
    rg_mel_ = conv(ck, "dec.mel_conv", pre_ch_, inter, 7, 1, 3);
    pre_bias0_.assign(rg_mel_.bias, rg_mel_.bias + pre_ch_);
    pre_bias_ = const_cast<float*>(rg_mel_.bias);
    auto cr = raw_conv(ck, "dec.cond", pre_ch_, gin, 1);
    dec_cond_w_ = cr.w;
    dec_cond_b_ = cr.b;
    macs[P_PRE] = rg_mel_.macs_per_t * uint64_t(Td);
    rg_u0_ = Seq::make(ar_, Td, up_init, 0);
    // ---- conv_post (weight-normed, no bias) ----
    {
      if (has(ck, wd_, "dec.conv_post.bias")) throw std::runtime_error("conv_post with bias is not supported");
      RawConv r = raw_conv(ck, "dec.conv_post", 1, Cin, post_k_, false);
      post_w_.assign(size_t(post_k_) * Cin, 0.f);
      for (int c = 0; c < Cin; ++c)
        for (int k = 0; k < post_k_; ++k) post_w_[size_t(k) * Cin + c] = r.w[size_t(c) * post_k_ + k];
    }
    PST_ = Seq::make(ar_, Tcur, Cin, post_k_);
    macs[P_POST] = uint64_t(post_k_) * Cin * uint64_t(Tcur);
    normal_table();
  }

  // F0 (frames [dstart, T)) -> HAR_: interpolated to the output rate, sine + noise, merge.
  // `noise`: [Td * upp] standard normal, or null to draw from `rng`.
  void rg_source(const float* f0, const float* noise, FastRng* rng) {
    const int L = Td * upp;
    const float* fr = f0 + dstart;
    // F.interpolate(mode = "linear", align_corners = False)
    const float scale = float(Td) / float(L);
    for (int i = 0; i < L; ++i) {
      float pos = scale * (float(i) + 0.5f) - 0.5f;
      if (pos < 0.f) pos = 0.f;
      const int i0 = int(pos), i1 = i0 + 1 < Td ? i0 + 1 : Td - 1;
      const float l1 = pos - float(i0), l0 = 1.f - l1;
      rg_f0_[i] = l0 * fr[i0] + l1 * fr[i1];
    }
    // SineGenerator (no overtones): the phase is the running sum of f0 / sr, wrapped by subtracting 1 at each
    // crossing (the sums accumulate in double, like torch's CPU cumsum of a float tensor)
    const float* tab = normal_table();
    FastRng local(rg_seed_ ^ 0x5851F42D4C957F2Dull);
    if (!rng) rng = &local;
    float* har = HAR_.p;
    double c1 = 0.0, c2 = 0.0;
    float prev = 0.f;
    alignas(32) float nz[8];
    for (int i = 0; i < L; ++i) {
      const float f = rg_f0_[i];
      const float rad = std::fmod(f / float(sr), 1.0f);
      c1 += double(rad);
      const float wrapped = std::fmod(float(c1), 1.0f);
      const float shift = (i > 0 && wrapped - prev < 0.f) ? -1.f : 0.f;
      prev = wrapped;
      c2 += double(rad + shift);
      const float sine = std::sin(float(c2) * 2.f * float(M_PI)) * 0.1f;
      const float uv = f > 0.f ? 1.f : 0.f;
      float n;
      if (noise) {
        n = noise[i];
      } else {
        if ((i & 3) == 0) rng->normal(nz, 4, tab);
        n = nz[i & 3];
      }
      const float amp = uv * 0.003f + (1.f - uv) * 0.1f / 3.f;
      har[i] = std::tanh(lin_w_ * (sine * uv + amp * n));
    }
  }

  // dst[t] = sum_k h[k] * src[t*r - width + k]   (per channel; rows outside the input are zero)
  void rg_resample(const float* src, int src_C, int C, int Tin, int r, const std::vector<float>& h, int width,
                   Seq& dst) {
    const int K = int(h.size()), Tout = dst.T;
    const float* hp = h.data();
    par_range(Tout, 8, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const int base = t * r - width;
        const int k0 = base < 0 ? -base : 0, k1 = base + K > Tin ? Tin - base : K;
        float* o = dst.row(t);
        for (int c = 0; c < C; c += 16) {
          __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
          const float* x = src + ptrdiff_t(base + k0) * src_C + c;
          for (int k = k0; k < k1; ++k, x += src_C) {
            const __m256 w = _mm256_set1_ps(hp[k]);
            s0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x), s0);
            s1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + 8), s1);
          }
          _mm256_store_ps(o + c, s0);
          _mm256_store_ps(o + c + 8, s1);
        }
      }
    });
  }

  // nn.Upsample(scale_factor = u, mode = "linear"): dst[i] (first C floats of a row of dst_C) from src [Tin][C]
  void rg_upsample(const Seq& src, int u, float* dst, int dst_C) {
    const int C = src.C, Tin = src.T;
    const float scale = 1.0f / float(u);
    par_range(Tin * u, 64, [&](int a, int b) {
      for (int i = a; i < b; ++i) {
        float pos = scale * (float(i) + 0.5f) - 0.5f;
        if (pos < 0.f) pos = 0.f;
        const int i0 = int(pos), i1 = i0 + 1 < Tin ? i0 + 1 : Tin - 1;
        const float l1 = pos - float(i0);
        const __m256 v1 = _mm256_set1_ps(l1), v0 = _mm256_set1_ps(1.f - l1);
        const float* x0 = src.row(i0);
        const float* x1 = src.row(i1);
        float* o = dst + ptrdiff_t(i) * dst_C;
        for (int c = 0; c < C; c += 8)
          _mm256_store_ps(o + c, _mm256_add_ps(_mm256_mul_ps(v0, _mm256_load_ps(x0 + c)),
                                               _mm256_mul_ps(v1, _mm256_load_ps(x1 + c))));
      }
    });
  }

  // AdaIN: dst = leaky_relu(src + noise * w, 0.2); `also` (optional) = leaky_relu(dst, 0.2).
  // noise: [T][C] standard normal (channels-last), or null to draw (stream `id` of this call).
  void rg_adain(const Seq& src, const std::vector<float>& w, const float* noise, uint64_t id, float* dst,
                float* also) {
    const int C = src.C;
    const float* tab = normal_table();
    const float* wp = w.data();
    const uint64_t seed = rg_seed_ + id * 0x9E3779B97F4A7C15ull;
    par_range(src.T, 16, [&](int a, int b) {
      FastRng rng(seed ^ (uint64_t(a) * 0xD1B54A32D192ED03ull));
      alignas(32) float nz[512];
      const __m256 sl = _mm256_set1_ps(0.2f);
      for (int t = a; t < b; ++t) {
        const float* n = noise ? noise + size_t(t) * C : nz;
        if (!noise) rng.normal(nz, C, tab);
        const float* x = src.row(t);
        float* o = dst + size_t(t) * C;
        for (int c = 0; c < C; c += 8) {
          const __m256 v = simd::lrelu(_mm256_fmadd_ps(_mm256_loadu_ps(n + c), _mm256_loadu_ps(wp + c), _mm256_load_ps(x + c)), sl);
          _mm256_store_ps(o + c, v);
          if (also) _mm256_store_ps(also + size_t(t) * C + c, simd::lrelu(v, sl));
        }
      }
    });
  }

  void rg_decoder(const float* f0, const float* noise, float* audio) {
    double t0 = now_ms(), t1;
    auto lap = [&](int i) { t1 = now_ms(); prof[i] += t1 - t0; t0 = t1; };
    const int L = Td * upp;
    rg_seed_ += 0xA0761D6478BD642Full;  // a new noise sequence for every call
    rg_source(f0, noise, nullptr);
    const float* nz = noise ? noise + L : nullptr;
    // ---- F0 branch.  The skip of stage i lives in the tail channels of rg_[i].V ----
    {
      RStage& s3 = rg_[3];
      crun(rg_pre_, HAR_.p, 1, s3.V.p + s3.Cin, s3.V.C, nullptr, 0, L, Post::LRelu, 0.2f);
      const float* skip = s3.V.p + s3.Cin;
      int skip_C = s3.V.C, Tin = L, Cb = 16;
      for (int j = 0; j < 4; ++j) {
        rg_resample(skip, skip_C, Cb, Tin, rg_rate_[j], rg_fir_[j], rg_width_[j], rg_rs_[j]);
        Tin = rg_rs_[j].T;
        if (j < 3) {
          RStage& s = rg_[2 - j];
          crun(rg_down_[j], rg_rs_[j].p, Cb, s.V.p + s.Cin, s.V.C, nullptr, 0, Tin, Post::LRelu, 0.2f);
          skip = s.V.p + s.Cin;
          skip_C = s.V.C;
        } else {
          crun(rg_down_[j], rg_rs_[j].p, Cb, rg_u0_.p + pre_ch_, up_init, nullptr, 0, Tin);
        }
        Cb *= 2;
      }
    }
    lap(P_SRC);
    // ---- mel_conv (+ speaker, folded into the bias) ----
    for (int t = 0; t < Td; ++t) std::memcpy(ZD_.row(t), Z_.row(dec_head + t), sizeof(float) * size_t(inter));
    crun(rg_mel_, ZD_.p, inter, rg_u0_.p, up_init, nullptr, 0, Td);
    lrelu_copy(rg_u0_.p, rg_u0_.p, size_t(Td) * up_init, 0.2f);
    lap(P_PRE);
    const Seq* prev = &rg_u0_;
    uint64_t id = 1;
    for (int i = 0; i < 4; ++i) {
      RStage& s = rg_[i];
      rg_upsample(*prev, s.u, s.V.p, s.V.C);
      crun(s.in, s.V.p, s.V.C, s.X.p, s.C, nullptr, 0, s.T);
      lap(P_UP0 + 5 * i);
      const size_t n = size_t(s.T) * s.C;
      for (int j = 0; j < 3; ++j) {
        // x0 = AdaIN(X); A = leaky_relu(x0)
        rg_adain(s.X, s.w_pre[j], nz, id++, s.X0.p, s.A.p);
        if (nz) nz += n;
        for (int m = 0; m < 3; ++m) {
          crun(s.c1[j][m], s.A.p, s.C, s.B.p, s.C, nullptr, 0, s.T, Post::LRelu, 0.2f);
          crun(s.c2[j][m], s.B.p, s.C, s.R.p, s.C, m == 0 ? s.X0.p : s.R.p, 0, s.T);
          if (m < 2) lrelu_copy(s.A.p, s.R.p, n, 0.2f);
        }
        // out_j = AdaIN(R), accumulated into S
        rg_adain(s.R, s.w_post[j], nz, id++, s.X0.p, nullptr);
        if (nz) nz += n;
        float* S = s.S.p;
        const float* o = s.X0.p;
        par_range(int(n / 8), 4096, [&](int lo, int hi) {
          for (int q = lo; q < hi; ++q)
            _mm256_store_ps(S + 8 * q, j == 0 ? _mm256_load_ps(o + 8 * q)
                                              : _mm256_add_ps(_mm256_load_ps(S + 8 * q), _mm256_load_ps(o + 8 * q)));
        });
        lap(P_RB0_0 + 5 * i + j);
      }
      // mean of the three blocks, then leaky_relu (input of the next stage / of conv_post)
      float* dst = i < 3 ? s.X.p : PST_.p;
      const float* S = s.S.p;
      par_range(int(n / 8), 4096, [&](int lo, int hi) {
        const __m256 three = _mm256_set1_ps(3.0f), sl = _mm256_set1_ps(0.2f);
        for (int q = lo; q < hi; ++q)
          _mm256_store_ps(dst + 8 * q, simd::lrelu(_mm256_div_ps(_mm256_load_ps(S + 8 * q), three), sl));
      });
      prev = &s.X;
      lap(P_MIX0 + 5 * i);
    }
    const int C = PST_.C, nw = post_k_ * C, N = PST_.T - opt.skip_tail * upp;  // skip_tail: computed, not written
    const float* w = post_w_.data();
    par_range(N / 8, 256, [&](int lo, int hi) {
      alignas(32) float tmp[8];
      for (int q = lo; q < hi; ++q) {
        for (int u = 0; u < 8; ++u) tmp[u] = dot(PST_.row(q * 8 + u - post_k_ / 2), w, nw);
        _mm256_storeu_ps(audio + 8 * q, simd::tanh(_mm256_load_ps(tmp)));
      }
    });
    lap(P_POST);
  }

  Arena ar_{size_t(1) << 30, std::getenv("RVCN_NO_HUGEPAGE") == nullptr};
  Exec ex_;
  int wd_ = -1;
  bool half_ = false;
};

}  // namespace rvcn
