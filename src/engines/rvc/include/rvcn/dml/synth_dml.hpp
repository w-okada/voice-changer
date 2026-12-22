// rvc-native: RVC v2 synthesizer as a dml::Graph (ir.hpp) for the GPU backends.
// Same mathematical definition as model.hpp (official RVC infer/module/models.py, MIT); the weights
// come from the same .pth through pth.hpp.  Nothing is taken from ONNX exporters.
//
// Models without F0 ("f0": 0) have no pitch embedding and no sine source: the pemb / har inputs do not exist.
// The upsampling rates / kernels (32k: [10,8,2,2] / [20,16,4,4], 40k: [10,10,2,2] / [16,16,4,4],
// 48k: [12,10,2,2] / [24,20,4,4]) are taken from the checkpoint configuration.
// Which part runs on the GPU is chosen at build time:
//   Part::Dec      NSF-HiFiGAN generator only          inputs: z[dec frames], har
//   Part::DecFlow  reverse flow + generator            inputs: z_p, har
//   Part::All      TextEncoder + flow + generator      inputs: phone, pitch embedding, rnd, har
// RefineGAN models (Applio; Synth::refine): the generator is decoder_refine below, and the graph has one more
// input, the noise of its AdaIN sites (IN_ANOISE: [1, 1, 1, n], site after site, each as [C][T]).
// Always on the CPU: the sine source (har, from f0 and noise), the random numbers, and the lookup of
// the 256-entry pitch embedding table.  The speaker is fixed when the graph is built (its
// conditioning is folded into biases, as model.hpp does in set_speaker).
#pragma once
#include <cmath>
#include "../model.hpp"
#include "f0_dml.hpp"
#include "ir.hpp"

namespace rvcn::dml {

enum class Part { Dec = 1, DecFlow = 2, All = 3 };

class SynthGraph {
 public:
  Part part;
  int T, Tf, Td, flow_head, dec_head, inter, hidden, upp, feat_dim;
  std::vector<float> emb_pitch;  // [256][hidden]
  enum In { IN_Z, IN_ZP, IN_PHONE, IN_PEMB, IN_RND, IN_HAR, IN_ANOISE };
  std::vector<In> in_kinds;      // runtime inputs in binding order
  X audio;                       // [1, 1, 1, out_samples]
  // node index marks inside the graph: [.., mark_enc) TextEncoder (Part::All), [mark_enc, mark_flow) reverse flow,
  // [mark_flow, ..) generator.  For backends that choose a precision per node.
  int mark_enc = 0, mark_flow = 0;
  static inline bool no_output = false;  // set while building a composite graph that declares its own output

  // syn: CPU model built for the same frames / skip_head (official semantics, exact_tail off); only its
  // configuration is used here.
  // phone_src (Part::All only): take the phone features [1, feat_dim, 1, T] from another part of the same
  // graph (e.g. HuBERT) instead of a runtime input.
  // pemb_src / har_src (Part::All only): pitch embedding [1, hidden, 1, T] and sine source [1, 1, 1, Td*upp] from
  // another part of the same graph (f0_dml.hpp).
  SynthGraph(Graph& g, const pth::Checkpoint& ck, const Synth& syn, Part p, int speaker, const X* phone_src = nullptr,
             const X* pemb_src = nullptr, const X* har_src = nullptr)
      : part(p), g_(g), ck_(ck), s_(syn), phone_src_(phone_src), pemb_src_(pemb_src), har_src_(har_src) {
    if (syn.opt.exact_tail) throw std::runtime_error("exact_tail is not supported by the DirectML graph");
    T = syn.T; Tf = syn.Tf; Td = syn.Td; flow_head = syn.flow_head; dec_head = syn.dec_head;
    inter = syn.inter; hidden = syn.hidden; upp = syn.upp; feat_dim = syn.feat_dim;
    wd_ = ck.get(ck.root, "weight");
    const auto eg = get("emb_g.weight");
    if (speaker < 0 || speaker >= syn.n_speakers) throw std::runtime_error("speaker id out of range");
    spk_.assign(eg.begin() + ptrdiff_t(speaker) * syn.gin, eg.begin() + ptrdiff_t(speaker + 1) * syn.gin);

    X zdec;
    mark_enc = mark_flow = int(g.nodes.size());
    if (p == Part::Dec) {
      zdec = g.input({1, U(inter), 1, U(Td)});
      in_kinds.push_back(IN_Z);
      mark_enc = mark_flow = int(g.nodes.size());
    } else {
      X zp;
      if (p == Part::DecFlow) {
        zp = g.input({1, U(inter), 1, U(Tf)});
        in_kinds.push_back(IN_ZP);
      } else {
        zp = encoder();
      }
      mark_enc = int(g.nodes.size());
      X z = flow(zp);
      mark_flow = int(g.nodes.size());
      zdec = (dec_head == 0 && Td == Tf) ? z : g.slice(z, 3, U(dec_head), U(Td));
    }
    X har;  // unused for models without F0 (plain HiFi-GAN generator: no source input, no noise convs)
    if (!syn.has_f0) {
    } else if (har_src_) {
      har = *har_src_;
    } else {
      har = g.input({1, 1, 1, U(Td * upp)});
      in_kinds.push_back(IN_HAR);
    }
    if (syn.refine) {
      X an = g.input({1, 1, 1, U(syn.noise_samples() - syn.rg_source_noise())});
      in_kinds.push_back(IN_ANOISE);
      audio = decoder_refine(zdec, har, an);
    } else {
      audio = decoder(zdec, har);
    }
    if (!no_output) g.output(audio);
  }

  // CPU side of one call: whatever is not in the graph, plus the sine source
  void cpu_front(Synth& syn, const float* phone, const int32_t* pitch, const float* pitchf, const float* rnd,
                 const float* nsf_noise) const {
    if (part != Part::All) syn.run_encoder(phone, pitch, rnd);
    if (part == Part::Dec) syn.run_flow();
    syn.run_source(pitchf, nsf_noise);
  }
  // runtime input i in NCHW order (fp32); call cpu_front first.
  // anoise (RefineGAN only): the AdaIN noise in the layout of the graph ([C][T] per site)
  void pack_input(size_t i, const Synth& syn, const float* phone, const int32_t* pitch, const float* rnd, float* d,
                  const float* anoise = nullptr) const {
    auto nchw = [](const float* src, int Tn, int C, float* dst) {  // [T][C] -> [C][T]
      for (int t = 0; t < Tn; ++t)
        for (int c = 0; c < C; ++c) dst[size_t(c) * Tn + t] = src[size_t(t) * C + c];
    };
    switch (in_kinds[i]) {
      case IN_Z: nchw(syn.z() + size_t(dec_head) * inter, Td, inter, d); break;
      case IN_ZP: nchw(syn.z(), Tf, inter, d); break;
      case IN_PHONE: nchw(phone, T, feat_dim, d); break;
      case IN_PEMB:
        for (int t = 0; t < T; ++t) {
          int pi = pitch[t];
          pi = pi < 0 ? 0 : pi > 255 ? 255 : pi;
          for (int c = 0; c < hidden; ++c) d[size_t(c) * T + t] = emb_pitch[size_t(pi) * hidden + c];
        }
        break;
      case IN_RND: nchw(rnd, Tf, inter, d); break;
      case IN_HAR: std::memcpy(d, syn.har(), size_t(Td) * upp * 4); break;
      case IN_ANOISE:
        if (!anoise) throw std::runtime_error("synth graph: the AdaIN noise was not given");
        std::memcpy(d, anoise, size_t(syn.noise_samples() - syn.rg_source_noise()) * 4);
        break;
    }
  }

 private:
  Graph& g_;
  const pth::Checkpoint& ck_;
  const Synth& s_;
  const X* phone_src_ = nullptr;
  const X* pemb_src_ = nullptr;
  const X* har_src_ = nullptr;
  int wd_ = -1;
  std::vector<float> spk_;
  static u32 U(int v) { return u32(v); }

  // ---------------- weights ----------------
  bool has(const std::string& name) const { return ck_.get(wd_, name) >= 0; }
  std::vector<float> get(const std::string& name) const {
    const int h = ck_.get(wd_, name);
    if (h < 0 || ck_.at(h).kind != pth::Kind::Tensor) throw std::runtime_error("missing tensor: " + name);
    const pth::Tensor& t = ck_.at(h).tensor;
    std::vector<float> v(t.numel);
    if (t.dtype == pth::DType::F16) simd::half_to_float(reinterpret_cast<const uint16_t*>(t.data), v.data(), t.numel);
    else if (t.dtype == pth::DType::F32) std::memcpy(v.data(), t.data, t.numel * 4);
    else throw std::runtime_error("unsupported dtype: " + name);
    return v;
  }
  struct W {
    std::vector<float> w, b;  // w: [d0][d1][k]
    int d0 = 0, d1 = 0, k = 0;
  };
  // `<p>.weight`, or `<p>.weight_g/_v` folded (weight_norm over dim 0)
  W raw(const std::string& p, int d0, int d1, int k, bool bias = true) const {
    W r;
    r.d0 = d0; r.d1 = d1; r.k = k;
    const size_t per = size_t(d1) * k;
    if (has(p + ".weight")) {
      r.w = get(p + ".weight");
    } else {
      r.w = get(p + ".weight_v");
      const auto gg = get(p + ".weight_g");
      if (gg.size() != size_t(d0)) throw std::runtime_error("unexpected weight_g shape: " + p);
      for (int i = 0; i < d0; ++i) {
        double n = 0;
        for (size_t j = 0; j < per; ++j) n += double(r.w[i * per + j]) * r.w[i * per + j];
        const float sc = float(double(gg[size_t(i)]) / std::sqrt(n));
        for (size_t j = 0; j < per; ++j) r.w[i * per + j] *= sc;
      }
    }
    if (r.w.size() != size_t(d0) * per) throw std::runtime_error("unexpected shape: " + p);
    if (bias) r.b = get(p + ".bias");
    else r.b.assign(size_t(d0), 0.f);
    if (r.b.size() != size_t(d0)) throw std::runtime_error("unexpected bias shape: " + p);
    return r;
  }
  // rows [r0, r0+n) of a forward-conv weight as its own conv
  static W rows(const W& a, int r0, int n) {
    W r;
    r.d0 = n; r.d1 = a.d1; r.k = a.k;
    const size_t per = size_t(a.d1) * a.k;
    r.w.assign(a.w.begin() + ptrdiff_t(r0 * per), a.w.begin() + ptrdiff_t((r0 + n) * per));
    r.b.assign(a.b.begin() + r0, a.b.begin() + r0 + n);
    return r;
  }
  // forward conv from W (filter [d0, d1, 1, k])
  X conv(const X& x, const W& w, int dil, int pad, Act act = Act::None, float alpha = 0.f, bool bias = true,
         int stride = 1) {
    X f = g_.constant(w.w.data(), {U(w.d0), U(w.d1), 1, U(w.k)});
    if (!bias) return g_.conv(x, f, nullptr, U(stride), U(dil), U(pad), U(pad), act, alpha);
    X b = g_.constant(w.b.data(), {1, U(w.d0), 1, 1});
    return g_.conv(x, f, &b, U(stride), U(dil), U(pad), U(pad), act, alpha);
  }
  // sum_c cond_w[o][c] * g[c] + cond_b[o]
  std::vector<float> cond(const W& c) const {
    std::vector<float> r(size_t(c.d0));
    for (int o = 0; o < c.d0; ++o) {
      float s = 0.f;
      for (int i = 0; i < c.d1; ++i) s += c.w[size_t(o) * c.d1 + i] * spk_[size_t(i)];
      r[size_t(o)] = s + c.b[size_t(o)];
    }
    return r;
  }

  // ---------------- TextEncoder ----------------
  X encoder() {
    const int H = s_.n_heads, kc = hidden / H, win = 10, R = 2 * T - 1;
    X phone;
    if (phone_src_) {
      phone = *phone_src_;
    } else {
      phone = g_.input({1, U(feat_dim), 1, U(T)});
      in_kinds.push_back(IN_PHONE);
    }
    X pemb;  // models without F0 have no pitch embedding
    if (!s_.has_f0) {
    } else if (pemb_src_) {
      pemb = *pemb_src_;
    } else {
      pemb = g_.input({1, U(hidden), 1, U(T)});
      in_kinds.push_back(IN_PEMB);
    }
    X rnd = g_.input({1, U(inter), 1, U(Tf)});
    in_kinds.push_back(IN_RND);
    if (s_.has_f0) emb_pitch = get("enc_p.emb_pitch.weight");
    W ep;
    ep.d0 = hidden; ep.d1 = feat_dim; ep.k = 1;
    ep.w = get("enc_p.emb_phone.weight");
    ep.b = get("enc_p.emb_phone.bias");
    X x = conv(phone, ep, 1, 0);
    if (s_.has_f0) x = g_.add(x, pemb);
    x = g_.scale(x, std::sqrt(float(hidden)));
    x = g_.lrelu(x, 0.1f);
    const float qs = 1.0f / std::sqrt(float(kc));
    for (int l = 0; l < s_.n_layers; ++l) {
      const std::string a = "enc_p.encoder.attn_layers." + std::to_string(l);
      const std::string f = "enc_p.encoder.ffn_layers." + std::to_string(l);
      const std::string n = "enc_p.encoder.norm_layers_";
      // The 1/sqrt(kc) of the attention scores is folded into conv_q.  Scaling after the q.k product overflows
      // half precision: the pretrained 48k / no-F0 generators reach |q.k| > 65504 in the first layer on ordinary
      // speech (scores up to 1.7e4 after the scaling), which turns the whole output into NaN in fp16 graphs.
      W wq = raw(a + ".conv_q", hidden, hidden, 1);
      for (auto& v : wq.w) v *= qs;
      for (auto& v : wq.b) v *= qs;
      X q = Graph::reshape(conv(x, wq, 1, 0), {1, U(H), U(kc), U(T)});
      X k = Graph::reshape(conv(x, raw(a + ".conv_k", hidden, hidden, 1), 1, 0), {1, U(H), U(kc), U(T)});
      X v = Graph::reshape(conv(x, raw(a + ".conv_v", hidden, hidden, 1), 1, 0), {1, U(H), U(kc), U(T)});
      // relative embeddings laid out as [1, H, kc, 2T-1]; column m is offset (m - (T-1)), zero outside +-win
      const auto ek = get(a + ".emb_rel_k"), ev = get(a + ".emb_rel_v");  // [1][2*win+1][kc]
      std::vector<float> ekt(size_t(H) * kc * R, 0.f), evt(size_t(H) * kc * R, 0.f);
      for (int h = 0; h < H; ++h)
        for (int c = 0; c < kc; ++c)
          for (int m = 0; m < R; ++m) {
            const int r = m - (T - 1) + win;
            if (r < 0 || r > 2 * win) continue;
            ekt[(size_t(h) * kc + c) * R + m] = ek[size_t(r) * kc + c];
            evt[(size_t(h) * kc + c) * R + m] = ev[size_t(r) * kc + c];
          }
      X EK = g_.constant(ekt.data(), {1, U(H), U(kc), U(R)});
      X EV = g_.constant(evt.data(), {1, U(H), U(kc), U(R)});
      // scores[i][j] = (q_i . k_j + q_i . E_k[j - i]) / sqrt(kc)
      X sc = g_.gemm(q, k, true, false);    // [1, H, T, T]
      X rl = g_.gemm(q, EK, true, false);   // [1, H, T, 2T-1], column = j - i + T - 1
      // relative -> absolute position: pad, re-wrap rows, slice
      rl = g_.pad_last(rl, 0, 1);                                   // [T][2T]
      rl = g_.pad_last(Graph::reshape(rl, {1, U(H), 1, U(T * 2 * T)}), 0, U(T - 1));
      rl = Graph::reshape(rl, {1, U(H), U(T + 1), U(R)});
      rl = g_.slice(g_.slice(rl, 2, 0, U(T)), 3, U(T - 1), U(T));  // [1, H, T, T]
      sc = g_.add(sc, rl);
      // softmax over j
      X mx = g_.reduce_last(sc, true);
      X e = g_.exp(g_.sub(sc, Graph::broadcast_last(mx, U(T))));
      X sm = g_.reduce_last(e, false);
      X p = g_.div(e, Graph::broadcast_last(sm, U(T)));
      // out[c][i] = sum_j p[i][j] v[c][j] + sum_m p[i][i + m - (T-1)] E_v[m][c]
      X o = g_.gemm(v, p, false, true);  // [1, H, kc, T]
      X pr = g_.pad_last(p, 0, U(T - 1));                            // absolute -> relative position
      pr = g_.pad_last(Graph::reshape(pr, {1, U(H), 1, U(T * R)}), U(T), 0);
      pr = Graph::reshape(pr, {1, U(H), U(T), U(2 * T)});
      pr = g_.slice(pr, 3, 1, U(R));                                 // [1, H, T, 2T-1]
      o = g_.add(o, g_.gemm(EV, pr, false, true));
      X y = conv(Graph::reshape(o, {1, U(hidden), 1, U(T)}), raw(a + ".conv_o", hidden, hidden, 1), 1, 0);
      x = g_.add(x, y);
      {
        const auto ga = get(n + "1." + std::to_string(l) + ".gamma"), be = get(n + "1." + std::to_string(l) + ".beta");
        x = g_.norm_channels(x, g_.constant(ga.data(), {1, U(hidden), 1, 1}), g_.constant(be.data(), {1, U(hidden), 1, 1}),
                             1e-5f);
      }
      const int fk = s_.ffn_k;
      y = conv(x, raw(f + ".conv_1", s_.filter, hidden, fk), 1, (fk - 1) / 2, Act::Relu);
      y = conv(y, raw(f + ".conv_2", hidden, s_.filter, fk), 1, (fk - 1) / 2);
      x = g_.add(x, y);
      {
        const auto ga = get(n + "2." + std::to_string(l) + ".gamma"), be = get(n + "2." + std::to_string(l) + ".beta");
        x = g_.norm_channels(x, g_.constant(ga.data(), {1, U(hidden), 1, 1}), g_.constant(be.data(), {1, U(hidden), 1, 1}),
                             1e-5f);
      }
    }
    // m_p, logs_p for frames [flow_head, T);  z_p = m + exp(logs) * rnd * 0.66666
    if (flow_head > 0) x = g_.slice(x, 3, U(flow_head), U(Tf));
    const W pj = raw("enc_p.proj", 2 * inter, hidden, 1);
    X m = conv(x, rows(pj, 0, inter), 1, 0);
    X logs = conv(x, rows(pj, inter, inter), 1, 0);
    return g_.add(m, g_.scale(g_.mul(g_.exp(logs), rnd), 0.66666f));
  }

  // ---------------- reverse flow ----------------
  // z is kept as two halves A, B.  The channel flips are not executed: a flag per half records
  // whether the stored tensor is channel-reversed, and the 1x1 convolutions that read A / write B
  // get their channels permuted instead.
  X flow(const X& zp) {
    const int half = inter / 2, L = s_.flow_layers, fk = s_.flow_k;
    if (s_.n_flows % 2 != 0) throw std::runtime_error("odd number of flows is not supported");
    X A = g_.slice(zp, 1, 0, U(half)), B = g_.slice(zp, 1, U(half), U(half));
    bool ra = false, rb = false;
    for (int f = s_.n_flows - 1; f >= 0; --f) {
      const std::string p = "flow.flows." + std::to_string(2 * f);
      {  // Flip: cat(A', B') reversed = cat(rev B', rev A')
        std::swap(A, B);
        const bool t = ra;
        ra = !rb;
        rb = !t;
      }
      W pre = raw(p + ".pre", hidden, half, 1);
      if (ra)
        for (int o = 0; o < hidden; ++o)
          for (int c = 0; c < half / 2; ++c) std::swap(pre.w[size_t(o) * half + c], pre.w[size_t(o) * half + half - 1 - c]);
      X h = conv(A, pre, 1, 0);
      const auto gc = cond(raw(p + ".enc.cond_layer", 2 * hidden * L, s_.gin, 1));
      X out;
      for (int i = 0; i < L; ++i) {
        const std::string s = std::to_string(i);
        W in = raw(p + ".enc.in_layers." + s, 2 * hidden, hidden, fk);
        for (int o = 0; o < 2 * hidden; ++o) in.b[size_t(o)] += gc[size_t(i) * 2 * hidden + o];
        X ta = conv(h, rows(in, 0, hidden), 1, (fk - 1) / 2, Act::Tanh);
        X si = conv(h, rows(in, hidden, hidden), 1, (fk - 1) / 2, Act::Sigmoid);
        X acts = g_.mul(ta, si);
        const bool last = i == L - 1;
        const W rs = raw(p + ".enc.res_skip_layers." + s, last ? hidden : 2 * hidden, hidden, 1);
        X sk;
        if (!last) {
          h = g_.add(h, conv(acts, rows(rs, 0, hidden), 1, 0));
          sk = conv(acts, rows(rs, hidden, hidden), 1, 0);
        } else {
          sk = conv(acts, rs, 1, 0);
        }
        out = i == 0 ? sk : g_.add(out, sk);
      }
      // x1 = x1 - post(out)   (mean_only coupling, reverse direction)
      W post = raw(p + ".post", half, hidden, 1);
      for (auto& v : post.w) v = -v;
      for (auto& v : post.b) v = -v;
      if (rb) {
        for (int o = 0; o < half / 2; ++o) {
          std::swap(post.b[size_t(o)], post.b[size_t(half - 1 - o)]);
          for (int c = 0; c < hidden; ++c)
            std::swap(post.w[size_t(o) * hidden + c], post.w[size_t(half - 1 - o) * hidden + c]);
        }
      }
      B = g_.add(B, conv(out, post, 1, 0));
    }
    if (ra || rb) throw std::runtime_error("flow: unexpected flip state");
    return g_.join2(A, B, 1);
  }

  // ---------------- NSF-HiFiGAN generator ----------------
  X decoder(const X& z, const X& har) {
    W pre = raw("dec.conv_pre", s_.up_init, inter, 7);
    {
      const auto c = cond(raw("dec.cond", s_.up_init, s_.gin, 1));
      for (int o = 0; o < s_.up_init; ++o) pre.b[size_t(o)] += c[size_t(o)];
    }
    X x = conv(z, pre, 1, 3, Act::LRelu, 0.1f);  // the leaky_relu in front of ups[0] is fused here
    int Cin = s_.up_init;
    for (int i = 0; i < 4; ++i) {
      const int u = s_.up_rates[size_t(i)], k = s_.up_k[size_t(i)], C = Cin / 2;
      const std::string si = std::to_string(i);
      {
        // ConvTranspose1d weight is [Cin][C][k]; weight_norm is over dim 0 (the input channel)
        const W up = raw("dec.ups." + si, Cin, C, k, false);
        const auto ub = get("dec.ups." + si + ".bias");
        X f = g_.constant(up.w.data(), {U(Cin), U(C), 1, U(k)});
        X b = g_.constant(ub.data(), {1, U(C), 1, 1});
        x = g_.conv(x, f, &b, U(u), 1, U((k - u) / 2), U((k - u) / 2), Act::None, 0.f, true);
      }
      if (s_.has_f0) {
        int stride = 1;
        for (int m = i + 1; m < 4; ++m) stride *= s_.up_rates[size_t(m)];
        const int nk = i + 1 < 4 ? stride * 2 : 1, npad = i + 1 < 4 ? stride / 2 : 0;
        x = g_.add(x, conv(har, raw("dec.noise_convs." + si, C, 1, nk), 1, npad, Act::None, 0.f, true, stride));
      }
      X a0 = g_.lrelu(x, 0.1f);
      X sum;
      for (int j = 0; j < 3; ++j) {
        const std::string p = "dec.resblocks." + std::to_string(i * 3 + j);
        const int kk = s_.rb_k[size_t(j)];
        X r = x;
        for (int m = 0; m < 3; ++m) {
          const int d = s_.rb_d[size_t(j)][size_t(m)];
          X t = m == 0 ? a0 : g_.lrelu(r, 0.1f);
          t = conv(t, raw(p + ".convs1." + std::to_string(m), C, C, kk), d, (kk * d - d) / 2, Act::LRelu, 0.1f);
          t = conv(t, raw(p + ".convs2." + std::to_string(m), C, C, kk), 1, (kk - 1) / 2);
          r = g_.add(t, r);
        }
        sum = j == 0 ? r : g_.add(sum, r);
      }
      x = g_.lrelu(g_.scale(sum, 1.0f / 3.0f), i < 3 ? 0.1f : 0.01f);
      Cin = C;
    }
    if (has("dec.conv_post.bias")) throw std::runtime_error("conv_post with bias is not supported");
    return conv(x, raw("dec.conv_post", 1, Cin, 7, false), 1, 3, Act::Tanh, 0.f, false);
  }

  // ---------------- RefineGAN generator (Applio) ----------------
  // Same definition as Synth::rg_decoder (model.hpp).  The low-pass down-sampling of the F0 branch is a depthwise
  // strided convolution with the Kaiser-windowed sinc kernel; the linear up-sampling is a depthwise transposed
  // convolution with a triangular kernel (F0Graph::upsample_linear); the AdaIN noise comes in as one input.
  X decoder_refine(const X& z, const X& har, const X& an) {
    const float sl = 0.2f;
    static const int kK[3] = {3, 7, 11}, kD[3] = {1, 3, 5};
    // F0 branch
    X d = conv(har, raw("dec.pre_conv", 16, 1, 7), 1, 3, Act::LRelu, sl);
    X skip[4];
    int Cb = 16;
    for (int j = 0; j < 4; ++j) {
      skip[j] = d;
      const int r = s_.up_rates[size_t(3 - j)];
      int width = 0;
      const std::vector<float> h = Synth::rg_kernel(r, width);
      std::vector<float> hw(size_t(Cb) * h.size());
      for (int c = 0; c < Cb; ++c) std::copy(h.begin(), h.end(), hw.begin() + ptrdiff_t(size_t(c) * h.size()));
      X rs = g_.conv(d, g_.constant(hw.data(), {U(Cb), 1, 1, U(int(h.size()))}), nullptr, U(r), 1, U(width), U(width),
                     Act::None, 0.f, false, U(Cb));
      const W dw = raw("dec.downsample_blocks." + std::to_string(j), 2 * Cb, Cb, 7);
      d = j < 3 ? conv(rs, dw, 1, 3, Act::LRelu, sl) : conv(rs, dw, 1, 3);
      Cb *= 2;
    }
    // mel_conv + speaker, concatenated with the F0 branch
    W mel = raw("dec.mel_conv", s_.up_init / 2, inter, 7);
    {
      const auto c = cond(raw("dec.cond", s_.up_init / 2, s_.gin, 1));
      for (int o = 0; o < s_.up_init / 2; ++o) mel.b[size_t(o)] += c[size_t(o)];
    }
    X x = g_.lrelu(g_.join2(conv(z, mel, 1, 3), d, 1), sl);
    u32 off = 0;
    int Cin = s_.up_init, Tc = Td;
    for (int i = 0; i < 4; ++i) {
      const int u = s_.up_rates[size_t(i)], C = Cin / 2, Tn = Tc * u;
      const std::string p = "dec.upsample_conv_blocks." + std::to_string(i);
      x = F0Graph::upsample_linear(g_, x, u, Synth::rg_linear_kernel(u));
      x = conv(g_.join2(x, skip[3 - i], 1), raw(p + ".input_conv", C, Cin + Cin / 4, 7), 1, 3);
      // x + noise * w (per channel) -> leaky_relu
      auto adain = [&](const X& v, const std::string& name) {
        X n = Graph::reshape(g_.slice(an, 3, off, U(C * Tn)), {1, U(C), 1, U(Tn)});
        off += U(C * Tn);
        const auto w = get(name);
        if (w.size() != size_t(C)) throw std::runtime_error("unexpected shape: " + name);
        X nw = g_.conv(n, g_.constant(w.data(), {U(C), 1, 1, 1}), nullptr, 1, 1, 0, 0, Act::None, 0.f, false, U(C));
        return g_.lrelu(g_.add(v, nw), sl);
      };
      X sum;
      for (int j = 0; j < 3; ++j) {
        const std::string b = p + ".blocks." + std::to_string(j);
        const int kk = kK[j];
        X r = adain(x, b + ".0.weight");
        for (int m = 0; m < 3; ++m) {
          const int dd = kD[m];
          X t = g_.lrelu(r, sl);
          t = conv(t, raw(b + ".1.convs1." + std::to_string(m), C, C, kk), dd, (kk * dd - dd) / 2, Act::LRelu, sl);
          t = conv(t, raw(b + ".1.convs2." + std::to_string(m), C, C, kk), 1, (kk - 1) / 2);
          r = g_.add(t, r);
        }
        X o = adain(r, b + ".2.weight");
        sum = j == 0 ? o : g_.add(sum, o);
      }
      x = g_.lrelu(g_.scale(sum, 1.0f / 3.0f), sl);
      Cin = C;
      Tc = Tn;
    }
    if (off != an.sz[3]) throw std::runtime_error("internal error (RefineGAN noise size)");
    if (has("dec.conv_post.bias")) throw std::runtime_error("conv_post with bias is not supported");
    return conv(x, raw("dec.conv_post", 1, Cin, 7, false), 1, 3, Act::Tanh, 0.f, false);
  }
};

}  // namespace rvcn::dml
