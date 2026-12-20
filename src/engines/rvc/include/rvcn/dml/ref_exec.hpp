// rvc-native: naive CPU evaluation of a dml::Graph (ir.hpp).
// Purpose: check that a graph built for the GPU backends (synth_dml.hpp, ...) computes the same thing as
// the CPU engine, on a machine without a GPU.  It follows the operator semantics the GPU backends rely
// on; it does not prove that a backend itself behaves that way (that needs a run on the GPU).
// Slow and allocation-heavy by design.  Clean-room.
#pragma once
#include <cmath>
#include <cstring>
#include "ir.hpp"

namespace rvcn::dml {

class RefExec {
 public:
  explicit RefExec(const Graph& g) : g_(g), val_(g.nodes.size()), in_(g.inputs.size()) {}
  // runtime inputs in graph-input order (constants skipped), each fp32 in NCHW order
  const std::vector<float>& run(const std::vector<const float*>& runtime_inputs) {
    size_t r = 0;
    for (size_t i = 0; i < g_.inputs.size(); ++i) {
      const auto& in = g_.inputs[i];
      const float* p = (in.owned || in.fixed) ? g_.cdata.data() + in.offset : runtime_inputs.at(r++);
      in_[i].assign(p, p + in.n());
    }
    for (size_t i = 0; i < g_.nodes.size(); ++i) eval(g_.nodes[i], val_[i]);
    return val_[size_t(g_.outs.at(0).node)];
  }

 private:
  const Graph& g_;
  std::vector<std::vector<float>> val_, in_;

  // dense copy of a tensor reference (applies reshape / broadcast strides)
  std::vector<float> dense(const X& x) const {
    const std::vector<float>& b = x.node < 0 ? in_[x.index] : val_[size_t(x.node)];
    if (!x.has_st) {
      if (b.size() != x.n()) throw std::runtime_error("ref: tensor size mismatch");
      return b;
    }
    std::vector<float> d(x.n());
    size_t k = 0;
    for (u32 a = 0; a < x.sz[0]; ++a)
      for (u32 c = 0; c < x.sz[1]; ++c)
        for (u32 h = 0; h < x.sz[2]; ++h)
          for (u32 w = 0; w < x.sz[3]; ++w) d[k++] = b.at(size_t(a) * x.st[0] + size_t(c) * x.st[1] + size_t(h) * x.st[2] + size_t(w) * x.st[3]);
    return d;
  }
  static float act(Act a, float alpha, float v) {
    switch (a) {
      case Act::LRelu: return v >= 0.f ? v : v * alpha;
      case Act::Tanh: return std::tanh(v);
      case Act::Sigmoid: return 1.0f / (1.0f + std::exp(-v));
      case Act::Relu: return v > 0.f ? v : 0.f;
      default: return v;
    }
  }
  void eval(const Node& n, std::vector<float>& out) const {
    const size_t N = size_t(n.osz[0]) * n.osz[1] * n.osz[2] * n.osz[3];
    out.assign(N, 0.f);
    const std::vector<float> a = dense(n.in[0]);
    switch (n.op) {
      case Op::Conv: {
        const std::vector<float> w = dense(n.in[1]);
        const int Hi = int(n.in[0].sz[2]), T = int(n.in[0].sz[3]), Ho = int(n.osz[2]), To = int(n.osz[3]);
        const int KH = int(n.in[1].sz[2]), K = int(n.in[1].sz[3]), O = int(n.osz[1]), I = int(n.in[0].sz[1]);
        const int G = int(n.groups), s = int(n.stride), d = int(n.dil), pl = int(n.pad_l), sh = int(n.stride_h), pt = int(n.pad_t);
        if (n.in[0].sz[0] != 1) throw std::runtime_error("ref conv: batch must be 1");
        if (n.nin == 3) {
          const std::vector<float> b = dense(n.in[2]);
          for (int o = 0; o < O; ++o)
            for (int t = 0; t < Ho * To; ++t) out[size_t(o) * Ho * To + t] = b[size_t(o)];
        }
        const int Ig = I / G, Og = O / G;
        for (int g = 0; g < G; ++g)
          for (int o = 0; o < Og; ++o)
            for (int i = 0; i < Ig; ++i)
              for (int ky = 0; ky < KH; ++ky)
                for (int k = 0; k < K; ++k) {
                  const int off = k * d - pl;
                  if (!n.transposed) {
                    const float wv = w[((size_t(g * Og + o) * Ig + i) * KH + ky) * K + k];
                    if (wv == 0.f) continue;
                    int t0 = off < 0 ? (-off + s - 1) / s : 0;
                    int t1 = To;
                    while (t1 > t0 && (t1 - 1) * s + off >= T) --t1;
                    for (int yo = 0; yo < Ho; ++yo) {
                      const int yi = yo * sh - pt + ky;
                      if (yi < 0 || yi >= Hi) continue;
                      float* y = out.data() + (size_t(g * Og + o) * Ho + yo) * To;
                      const float* x = a.data() + (size_t(g * Ig + i) * Hi + yi) * T;
                      for (int t = t0; t < t1; ++t) y[t] += wv * x[t * s + off];
                    }
                  } else {
                    const float wv = w[((size_t(g * Ig + i) * Og + o) * KH + ky) * K + k];
                    for (int yi = 0; yi < Hi; ++yi) {
                      const int yo = yi * sh + ky - pt;
                      if (yo < 0 || yo >= Ho) continue;
                      float* y = out.data() + (size_t(g * Og + o) * Ho + yo) * To;
                      const float* x = a.data() + (size_t(g * Ig + i) * Hi + yi) * T;
                      for (int t = 0; t < T; ++t) {
                        const int u = t * s + off;
                        if (u >= 0 && u < To) y[u] += wv * x[t];
                      }
                    }
                  }
                }
        if (n.act != Act::None)
          for (auto& v : out) v = act(n.act, n.alpha, v);
        break;
      }
      case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: {
        const std::vector<float> b = dense(n.in[1]);
        for (size_t i = 0; i < N; ++i)
          out[i] = n.op == Op::Add ? a[i] + b[i] : n.op == Op::Sub ? a[i] - b[i] : n.op == Op::Mul ? a[i] * b[i] : a[i] / b[i];
        break;
      }
      case Op::Scale:
        for (size_t i = 0; i < N; ++i) out[i] = a[i] * n.s + n.bias;
        break;
      case Op::Exp:
        for (size_t i = 0; i < N; ++i) out[i] = std::exp(a[i]);
        break;
      case Op::Abs:
        for (size_t i = 0; i < N; ++i) out[i] = std::fabs(a[i]);
        break;
      case Op::Sign:
        for (size_t i = 0; i < N; ++i) out[i] = a[i] > 0.f ? 1.f : a[i] < 0.f ? -1.f : 0.f;
        break;
      case Op::Log:
        for (size_t i = 0; i < N; ++i) out[i] = std::log(a[i]);
        break;
      case Op::Floor:
        for (size_t i = 0; i < N; ++i) out[i] = std::floor(a[i]);
        break;
      case Op::Sin:
        for (size_t i = 0; i < N; ++i) out[i] = std::sin(a[i]);
        break;
      case Op::Round:
        for (size_t i = 0; i < N; ++i) out[i] = std::nearbyint(a[i]);
        break;
      case Op::Clip:
        for (size_t i = 0; i < N; ++i) out[i] = a[i] < n.s ? n.s : a[i] > n.bias ? n.bias : a[i];
        break;
      case Op::LRelu:
        for (size_t i = 0; i < N; ++i) out[i] = a[i] >= 0.f ? a[i] : a[i] * n.alpha;
        break;
      case Op::Gemm: {
        const std::vector<float> b = dense(n.in[1]);
        const int B = int(n.osz[0] * n.osz[1]), M = int(n.osz[2]), Nn = int(n.osz[3]);
        const int ar = int(n.in[0].sz[2]), ac = int(n.in[0].sz[3]), br = int(n.in[1].sz[2]), bc = int(n.in[1].sz[3]);
        const int Kk = n.ta ? ar : ac;
        for (int q = 0; q < B; ++q) {
          const float* A = a.data() + size_t(q) * ar * ac;
          const float* Bm = b.data() + size_t(q) * br * bc;
          float* Y = out.data() + size_t(q) * M * Nn;
          for (int i = 0; i < M; ++i)
            for (int j = 0; j < Nn; ++j) {
              double sum = 0;
              for (int k = 0; k < Kk; ++k) {
                const float av = n.ta ? A[size_t(k) * ac + i] : A[size_t(i) * ac + k];
                const float bv = n.tb ? Bm[size_t(j) * bc + k] : Bm[size_t(k) * bc + j];
                sum += double(av) * bv;
              }
              Y[size_t(i) * Nn + j] = float(sum) * n.alpha;
            }
        }
        if (n.nin == 3) {
          const std::vector<float> c = dense(n.in[2]);
          for (size_t i = 0; i < N; ++i) out[i] += c[i];
        }
        if (n.act != Act::None)
          for (auto& v : out) v = act(n.act, 0.f, v);
        break;
      }
      case Op::ReduceMax: case Op::ReduceSum: {
        const u32 W = n.in[0].sz[3];
        for (size_t r = 0; r < N; ++r) {
          float v = n.op == Op::ReduceMax ? -INFINITY : 0.f;
          for (u32 w = 0; w < W; ++w) {
            const float x = a[r * W + w];
            v = n.op == Op::ReduceMax ? (x > v ? x : v) : v + x;
          }
          out[r] = v;
        }
        break;
      }
      case Op::Slice: {
        const u32* s = n.in[0].sz;
        u32 off[4] = {0, 0, 0, 0};
        off[n.axis] = n.offset;
        size_t k = 0;
        for (u32 i0 = 0; i0 < n.osz[0]; ++i0)
          for (u32 i1 = 0; i1 < n.osz[1]; ++i1)
            for (u32 i2 = 0; i2 < n.osz[2]; ++i2)
              for (u32 i3 = 0; i3 < n.osz[3]; ++i3)
                out[k++] = a[((size_t(i0 + off[0]) * s[1] + i1 + off[1]) * s[2] + i2 + off[2]) * s[3] + i3 + off[3]];
        break;
      }
      case Op::Join: {
        const std::vector<float> b = dense(n.in[1]);
        const u32* sa = n.in[0].sz;
        const u32* sb = n.in[1].sz;
        size_t k = 0;
        for (u32 i0 = 0; i0 < n.osz[0]; ++i0)
          for (u32 i1 = 0; i1 < n.osz[1]; ++i1)
            for (u32 i2 = 0; i2 < n.osz[2]; ++i2)
              for (u32 i3 = 0; i3 < n.osz[3]; ++i3) {
                u32 id[4] = {i0, i1, i2, i3};
                if (id[n.axis] < sa[n.axis]) {
                  out[k++] = a[((size_t(id[0]) * sa[1] + id[1]) * sa[2] + id[2]) * sa[3] + id[3]];
                } else {
                  id[n.axis] -= sa[n.axis];
                  out[k++] = b[((size_t(id[0]) * sb[1] + id[1]) * sb[2] + id[2]) * sb[3] + id[3]];
                }
              }
        break;
      }
      case Op::Pad: {
        const u32 W = n.in[0].sz[3], Wo = n.osz[3];
        const size_t rows = N / Wo;
        for (size_t r = 0; r < rows; ++r) std::memcpy(out.data() + r * Wo + n.before, a.data() + r * W, size_t(W) * 4);
        break;
      }
      case Op::Norm: {
        const std::vector<float> ga = dense(n.in[1]), be = dense(n.in[2]);
        const u32 C = n.osz[1], H = n.osz[2], W = n.osz[3];
        if (n.osz[0] != 1 || (n.axis != 1 && n.axis != 3)) throw std::runtime_error("ref norm: unsupported");
        // groups of elements that share statistics: (h, w) over c for axis 1; (c, h) over w for axis 3
        const u32 outer = n.axis == 1 ? H * W : C * H, inner = n.axis == 1 ? C : W;
        for (u32 q = 0; q < outer; ++q) {
          auto idx = [&](u32 k) { return n.axis == 1 ? size_t(k) * H * W + q : size_t(q) * W + k; };
          double m = 0, v = 0;
          for (u32 k = 0; k < inner; ++k) m += a[idx(k)];
          m /= inner;
          for (u32 k = 0; k < inner; ++k) {
            const double d = a[idx(k)] - m;
            v += d * d;
          }
          const double inv = 1.0 / std::sqrt(v / inner + double(n.eps));
          for (u32 k = 0; k < inner; ++k) {
            const u32 c = n.axis == 1 ? k : q / H;
            out[idx(k)] = float((a[idx(k)] - m) * inv * ga[c] + be[c]);
          }
        }
        break;
      }
      case Op::Gelu:
        for (size_t i = 0; i < N; ++i) out[i] = float(0.5 * double(a[i]) * (1.0 + std::erf(double(a[i]) / std::sqrt(2.0))));
        break;
      case Op::Gru: {
        const std::vector<float> w = dense(n.in[1]), r = dense(n.in[2]), b = dense(n.in[3]);
        const int T = int(n.in[0].sz[1]), I = int(n.in[0].sz[3]), Hh = int(n.osz[3]);
        std::vector<float> h(static_cast<size_t>(Hh)), gi(static_cast<size_t>(3 * Hh)), gh(static_cast<size_t>(3 * Hh));
        auto sg = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (int d = 0; d < 2; ++d) {
          const float* W = w.data() + size_t(d) * 3 * Hh * I;
          const float* R = r.data() + size_t(d) * 3 * Hh * Hh;
          const float* B = b.data() + size_t(d) * 6 * Hh;
          std::fill(h.begin(), h.end(), 0.f);
          for (int st = 0; st < T; ++st) {
            const int t = d ? T - 1 - st : st;
            const float* x = a.data() + size_t(t) * I;
            for (int o = 0; o < 3 * Hh; ++o) {
              double s1 = 0, s2 = 0;
              for (int c = 0; c < I; ++c) s1 += double(W[size_t(o) * I + c]) * x[c];
              for (int c = 0; c < Hh; ++c) s2 += double(R[size_t(o) * Hh + c]) * h[size_t(c)];
              gi[size_t(o)] = float(s1) + B[o];
              gh[size_t(o)] = float(s2) + B[3 * Hh + o];
            }
            float* y = out.data() + (size_t(t) * 2 + d) * Hh;
            for (int c = 0; c < Hh; ++c) {
              const float z = sg(gi[size_t(c)] + gh[size_t(c)]);
              const float rr = sg(gi[size_t(Hh + c)] + gh[size_t(Hh + c)]);
              const float nn = std::tanh(gi[size_t(2 * Hh + c)] + rr * gh[size_t(2 * Hh + c)]);
              y[c] = (1.0f - z) * nn + z * h[size_t(c)];
            }
            for (int c = 0; c < Hh; ++c) h[size_t(c)] = y[c];
          }
        }
        break;
      }
    }
  }
};

}  // namespace rvcn::dml
