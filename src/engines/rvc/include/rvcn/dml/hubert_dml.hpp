// rvc-native: HuBERT base / ContentVec (12th layer, 768-D, no final_proj) as a dml::Graph (ir.hpp).
// Same mathematical definition as hubert.hpp (HuBERT as used by the official RVC, post-norm encoder,
// "group" feature-extractor norm); weights from the fairseq checkpoint through pth.hpp.  Clean-room.
//
// Input : wave [1, 1, 1, samples] (16 kHz)          Output: [1, 768, 1, T]
#pragma once
#include <cmath>
#include <string>
#include "../nn.hpp"
#include "ir.hpp"

namespace rvcn::dml {

class HubertGraph {
 public:
  static constexpr int kC = 512, kD = 768, kF = 3072, kHeads = 12, kLayers = 12, kPosK = 128, kPosG = 16;
  int samples = 0, T = 0;
  X wave, out;

  HubertGraph(Graph& g, const pth::Checkpoint& ck, int n_samples) : samples(n_samples), g_(g) {
    if (ck.at(ck.root).kind != pth::Kind::Dict) throw std::runtime_error("hubert: checkpoint root is not a dict");
    w_ = Weights{&ck, ck.get(ck.root, "model")};
    if (w_.dict < 0 || ck.at(w_.dict).kind != pth::Kind::Dict) throw std::runtime_error("hubert: 'model' missing");
    static const int ks[7] = {10, 3, 3, 3, 3, 2, 2}, st[7] = {5, 2, 2, 2, 2, 2, 2};
    wave = g.input({1, 1, 1, U(samples)});
    X x = wave;
    for (int i = 0; i < 7; ++i) {
      const int ic = i == 0 ? 1 : kC;
      if (int(x.sz[3]) < ks[i]) throw std::runtime_error("hubert: input too short");
      const auto cw = w_.get("feature_extractor.conv_layers." + std::to_string(i) + ".0.weight", {kC, ic, ks[i]});
      x = g.conv(x, g.constant(cw.data(), {U(kC), U(ic), 1, U(ks[i])}), nullptr, U(st[i]), 1, 0, 0);
      if (i == 0) {
        // GroupNorm(512 groups, 512 channels) = per-channel normalisation over time
        x = g.norm(x, vec("feature_extractor.conv_layers.0.2.weight", kC), vec("feature_extractor.conv_layers.0.2.bias", kC),
                   1e-5f, 3);
      }
      x = g.gelu(x);
    }
    T = int(x.sz[3]);
    x = g.norm_channels(x, vec("layer_norm.weight", kC), vec("layer_norm.bias", kC), 1e-5f);
    x = lin(x, "post_extract_proj", kD, kC);
    {
      // positional convolution: weight_norm over dim 2 (the kernel axis), groups 16, kernel 128, padding 64,
      // last output dropped (-> right padding 63)
      const int gc = kD / kPosG;
      auto v = w_.get("encoder.pos_conv.0.weight_v", {kD, gc, kPosK});
      const auto gg = w_.get("encoder.pos_conv.0.weight_g", {1, 1, kPosK});
      const auto b = w_.get("encoder.pos_conv.0.bias", {kD});
      for (int k = 0; k < kPosK; ++k) {
        double n = 0;
        for (size_t i = 0; i < size_t(kD) * gc; ++i) n += double(v[i * kPosK + k]) * v[i * kPosK + k];
        const double s = double(gg[size_t(k)]) / std::sqrt(n);
        for (size_t i = 0; i < size_t(kD) * gc; ++i) v[i * kPosK + k] = float(v[i * kPosK + k] * s);
      }
      X bb = g.constant(b.data(), {1, U(kD), 1, 1});
      X pos = g.conv(x, g.constant(v.data(), {U(kD), U(gc), 1, U(kPosK)}), &bb, 1, 1, U(kPosK / 2), U(kPosK / 2 - 1),
                     Act::None, 0.f, false, U(kPosG));
      x = g.add(x, g.gelu(pos));
    }
    x = g.norm_channels(x, vec("encoder.layer_norm.weight", kD), vec("encoder.layer_norm.bias", kD), 1e-5f);
    const int kc = kD / kHeads;
    const float qs = 1.0f / std::sqrt(float(kc));
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      X q = Graph::reshape(lin(x, p + "self_attn.q_proj", kD, kD), {1, U(kHeads), U(kc), U(T)});
      X k = Graph::reshape(lin(x, p + "self_attn.k_proj", kD, kD), {1, U(kHeads), U(kc), U(T)});
      X v = Graph::reshape(lin(x, p + "self_attn.v_proj", kD, kD), {1, U(kHeads), U(kc), U(T)});
      X sc = g.gemm(q, k, true, false, qs);  // [1, heads, T, T]
      X mx = g.reduce_last(sc, true);
      X e = g.exp(g.sub(sc, Graph::broadcast_last(mx, U(T))));
      X pr = g.div(e, Graph::broadcast_last(g.reduce_last(e, false), U(T)));
      X o = Graph::reshape(g.gemm(v, pr, false, true), {1, U(kD), 1, U(T)});
      x = g.add(x, lin(o, p + "self_attn.out_proj", kD, kD));
      x = g.norm_channels(x, vec(p + "self_attn_layer_norm.weight", kD), vec(p + "self_attn_layer_norm.bias", kD), 1e-5f);
      X f = g.gelu(lin(x, p + "fc1", kF, kD));
      x = g.add(x, lin(f, p + "fc2", kD, kF));
      x = g.norm_channels(x, vec(p + "final_layer_norm.weight", kD), vec(p + "final_layer_norm.bias", kD), 1e-5f);
    }
    out = x;
  }

  // official RVC feature preparation for the synthesizer: append the last frame, repeat every frame twice,
  // keep the first p_len frames.  feats: [1, 768, 1, Th] -> [1, 768, 1, p_len]
  static X to_phone(Graph& g, const X& feats, int p_len) {
    const u32 C = feats.sz[1], Th = feats.sz[3];
    if (p_len > int(2 * (Th + 1))) throw std::runtime_error("to_phone: p_len too long");
    X f2 = g.join2(feats, g.slice(feats, 3, Th - 1, 1), 3);  // [1, C, 1, Th+1]
    X rep = g.copy(Graph::strided(f2, {1, C, Th + 1, 2}, {0, Th + 1, 1, 0}));
    rep = Graph::reshape(rep, {1, C, 1, 2 * (Th + 1)});
    return u32(p_len) == 2 * (Th + 1) ? rep : g.slice(rep, 3, 0, u32(p_len));
  }

 private:
  Graph& g_;
  Weights w_;
  static u32 U(int v) { return u32(v); }
  X vec(const std::string& name, int c) {
    const auto v = w_.get(name, {c});
    return g_.constant(v.data(), {1, U(c), 1, 1});
  }
  X lin(const X& x, const std::string& p, int out_c, int in_c) {
    const auto a = w_.get(p + ".weight", {out_c, in_c});
    const auto b = w_.get(p + ".bias", {out_c});
    X bb = g_.constant(b.data(), {1, U(out_c), 1, 1});
    return g_.conv(x, g_.constant(a.data(), {U(out_c), U(in_c), 1, 1}), &bb, 1, 1, 0, 0);
  }
};

}  // namespace rvcn::dml
