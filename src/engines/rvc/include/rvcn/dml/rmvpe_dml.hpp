// rvc-native: RMVPE network (deep U-Net + BiGRU + 360-bin salience) as a dml::Graph (ir.hpp).
// Same mathematical definition as rmvpe.hpp (infer/rmvpe.py of the official RVC, MIT); weights from
// rmvpe.pt through pth.hpp.  Clean-room.
//
// Input : log-mel image [1, 1, Tm, 128] (time x mel; Tm = frames rounded up to 32, padding rows zero).
//         The mel spectrogram itself is computed on the CPU (Rmvpe::compute_mel).
// Output: salience [1, 1, Tm, 360] (after the sigmoid).  The F0 decode stays on the CPU (Rmvpe::decode).
#pragma once
#include <cmath>
#include <string>
#include "../nn.hpp"
#include "ir.hpp"

namespace rvcn::dml {

class RmvpeGraph {
 public:
  static constexpr int kMel = 128, kBins = 360, kGru = 256;
  int Tm = 0;
  X mel, out;

  RmvpeGraph(Graph& g, const pth::Checkpoint& ck, int tm) : Tm(tm), g_(g) {
    if (Tm <= 0 || Tm % 32 != 0) throw std::runtime_error("rmvpe: Tm must be a positive multiple of 32");
    if (ck.at(ck.root).kind != pth::Kind::Dict) throw std::runtime_error("rmvpe: checkpoint root is not a dict");
    w_ = Weights{&ck, ck.root};
    mel = g.input({1, 1, U(Tm), U(kMel)});
    X x;
    {
      const Bn b = bn("unet.encoder.bn", 1);
      x = g.scale(mel, b.scale[0], b.shift[0]);
    }
    // encoder: 5 levels of 4 residual blocks, 2x2 average pooling between levels
    X skip[5];
    int in = 1, oc = 16;
    for (int i = 0; i < 5; ++i) {
      const std::string p = "unet.encoder.layers." + std::to_string(i) + ".conv.";
      for (int b = 0; b < 4; ++b) x = block(x, p + std::to_string(b), b == 0 ? in : oc, oc);
      skip[i] = x;
      // average pooling as a depth-wise 2x2 convolution with stride 2
      const std::vector<float> q(size_t(oc) * 4, 0.25f);
      x = g.conv2d(x, g.constant(q.data(), {U(oc), 1, 2, 2}), nullptr, 2, 2, 1, 0, 0, 0, 0, Act::None, 0.f, false, U(oc));
      in = oc;
      oc *= 2;
    }
    for (int l = 0; l < 4; ++l)
      for (int b = 0; b < 4; ++b)
        x = block(x, "unet.intermediate.layers." + std::to_string(l) + ".conv." + std::to_string(b),
                  l == 0 && b == 0 ? 256 : 512, 512);
    // decoder: transposed 3x3 convolution (stride 2, padding 1, output padding 1) + BN + ReLU, concat with the skip
    for (int j = 0; j < 5; ++j) {
      const int i = 4 - j;
      const int c = 16 << i, ic = 2 * c;
      const std::string p = "unet.decoder.layers." + std::to_string(j);
      auto tw = w_.get(p + ".conv1.0.weight", {ic, c, 3, 3});
      const Bn b = bn(p + ".conv1.1", c);
      for (int a = 0; a < ic; ++a)
        for (int o = 0; o < c; ++o)
          for (int k = 0; k < 9; ++k) tw[(size_t(a) * c + o) * 9 + k] *= b.scale[size_t(o)];
      X bb = g.constant(b.shift.data(), {1, U(c), 1, 1});
      // output size 2n = (n - 1) * 2 + 3 - 1 (start padding) - 0 (end padding)
      x = g.conv2d(x, g.constant(tw.data(), {U(ic), U(c), 3, 3}), &bb, 2, 2, 1, 1, 0, 1, 0, Act::Relu, 0.f, true);
      x = g.join2(x, skip[i], 1);
      for (int k = 0; k < 4; ++k) x = block(x, p + ".conv2." + std::to_string(k), k == 0 ? 2 * c : c, c);
    }
    {
      const auto cw = w_.get("cnn.weight", {3, 16, 3, 3});
      const auto cb = w_.get("cnn.bias", {3});
      X bb = g.constant(cb.data(), {1, 3, 1, 1});
      x = g.conv2d(x, g.constant(cw.data(), {3, 16, 3, 3}), &bb, 1, 1, 1, 1, 1, 1, 1);  // [1, 3, Tm, 128]
    }
    // [c][t][f] -> [t][c][f] = GRU input [1, Tm, 1, 384]
    x = g.copy(Graph::strided(x, {1, U(Tm), 3, U(kMel)}, {0, U(kMel), U(Tm * kMel), 1}));
    x = Graph::reshape(x, {1, U(Tm), 1, U(3 * kMel)});
    {
      // PyTorch gate order (r, z, n) -> (z, r, n)
      const int H = kGru, I = 3 * kMel;
      std::vector<float> W(size_t(2) * 3 * H * I), R(size_t(2) * 3 * H * H), B(size_t(2) * 6 * H);
      static const int order[3] = {1, 0, 2};
      for (int d = 0; d < 2; ++d) {
        const std::string sfx = d ? "_reverse" : "";
        const auto wi = w_.get("fc.0.gru.weight_ih_l0" + sfx, {3 * H, I});
        const auto wh = w_.get("fc.0.gru.weight_hh_l0" + sfx, {3 * H, H});
        const auto bi = w_.get("fc.0.gru.bias_ih_l0" + sfx, {3 * H});
        const auto bh = w_.get("fc.0.gru.bias_hh_l0" + sfx, {3 * H});
        for (int gt = 0; gt < 3; ++gt) {
          const int src = order[gt];
          std::memcpy(&W[(size_t(d) * 3 + gt) * H * I], &wi[size_t(src) * H * I], sizeof(float) * size_t(H) * I);
          std::memcpy(&R[(size_t(d) * 3 + gt) * H * H], &wh[size_t(src) * H * H], sizeof(float) * size_t(H) * H);
          std::memcpy(&B[(size_t(d) * 6 + gt) * H], &bi[size_t(src) * H], sizeof(float) * size_t(H));
          std::memcpy(&B[(size_t(d) * 6 + 3 + gt) * H], &bh[size_t(src) * H], sizeof(float) * size_t(H));
        }
      }
      // the GRU operator does not accept DirectML-owned tensors: bound once as ordinary inputs
      x = g.gru(x, g.fixed(W.data(), {1, 2, U(3 * H), U(I)}), g.fixed(R.data(), {1, 2, U(3 * H), U(H)}),
                g.fixed(B.data(), {1, 1, 2, U(6 * H)}));  // [Tm, 2, 1, 256]
      x = Graph::reshape(x, {1, 1, U(Tm), U(2 * H)});
    }
    {
      const auto fw = w_.get("fc.1.weight", {kBins, 2 * kGru});
      const auto fb = w_.get("fc.1.bias", {kBins});
      std::vector<float> bt(size_t(Tm) * kBins);
      for (int t = 0; t < Tm; ++t) std::memcpy(&bt[size_t(t) * kBins], fb.data(), sizeof(float) * kBins);
      X c = g.constant(bt.data(), {1, 1, U(Tm), U(kBins)});
      out = g.gemm(x, g.constant(fw.data(), {1, 1, U(kBins), U(2 * kGru)}), false, true, 1.f, Act::Sigmoid, &c);
    }
  }

 private:
  Graph& g_;
  Weights w_;
  static u32 U(int v) { return u32(v); }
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
  // 3x3 convolution (no bias) with the following BatchNorm folded in, then ReLU
  X conv_bn_relu(const X& x, const std::string& pc, const std::string& pb, int oc, int ic) {
    auto cw = w_.get(pc + ".weight", {oc, ic, 3, 3});
    const Bn b = bn(pb, oc);
    for (int o = 0; o < oc; ++o)
      for (size_t k = 0; k < size_t(ic) * 9; ++k) cw[size_t(o) * ic * 9 + k] *= b.scale[size_t(o)];
    X bb = g_.constant(b.shift.data(), {1, U(oc), 1, 1});
    return g_.conv2d(x, g_.constant(cw.data(), {U(oc), U(ic), 3, 3}), &bb, 1, 1, 1, 1, 1, 1, 1, Act::Relu);
  }
  // ConvBlockRes: relu(bn(conv(relu(bn(conv(x)))))) + shortcut(x)
  X block(const X& x, const std::string& p, int in, int out_c) {
    X y = conv_bn_relu(x, p + ".conv.0", p + ".conv.1", out_c, in);
    y = conv_bn_relu(y, p + ".conv.3", p + ".conv.4", out_c, out_c);
    if (in == out_c) return g_.add(y, x);
    const auto sw = w_.get(p + ".shortcut.weight", {out_c, in, 1, 1});
    const auto sb = w_.get(p + ".shortcut.bias", {out_c});
    X bb = g_.constant(sb.data(), {1, U(out_c), 1, 1});
    return g_.add(y, g_.conv2d(x, g_.constant(sw.data(), {U(out_c), U(in), 1, 1}), &bb, 1, 1, 1, 0, 0, 0, 0));
  }
};

}  // namespace rvcn::dml
