// rvc-native: tensor-graph description shared by the GPU backends (platform independent).
// A graph is a list of nodes over 4-D NCHW tensors (sequences are [1, C, 1, T]).  It is consumed by
//   dml_backend.hpp         : turned into DirectML operators, compiled with IDMLDevice1::CompileGraph, run on the GPU
//   trt/trt_backend.hpp     : turned into a TensorRT network
//   metal/mps_backend.hpp   : turned into an MPSGraph
//   ref_exec.hpp            : evaluated naively on the CPU, to check the graph construction without a GPU
// Clean-room.
#pragma once
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace rvcn::dml {

using u32 = uint32_t;

struct X {  // a tensor in the graph: output of a node, or a graph input
  int node = -1;  // producing node; -1: graph input
  u32 index = 0;  // graph input index (node outputs are always output 0)
  u32 sz[4] = {1, 1, 1, 1};
  bool owned = false;  // constant, bound once at initialisation
  bool has_st = false; // explicit strides (used for broadcasting)
  u32 st[4] = {0, 0, 0, 0};
  bool valid = false;
  u32 n() const { return sz[0] * sz[1] * sz[2] * sz[3]; }
};
enum class Act { None, LRelu, Tanh, Sigmoid, Relu };
enum class Op { Conv, Add, Sub, Mul, Div, Scale, Exp, LRelu, Gemm, ReduceMax, ReduceSum, Slice, Join, Pad, Norm, Gelu, Gru, Abs, Sign, Log, Floor, Sin, Round, Clip };

struct Node {
  Op op{};
  X in[4];
  int nin = 0;  // number of operator input slots used (a slot may be unset: optional input not given)
  u32 osz[4] = {1, 1, 1, 1};
  // Conv
  u32 stride = 1, dil = 1, pad_l = 0, pad_r = 0, groups = 1;  // along the last axis (W)
  u32 stride_h = 1, pad_t = 0, pad_b = 0;                     // along H (2-D convolution)
  bool transposed = false;
  Act act = Act::None;
  float alpha = 0.f;       // LRelu slope (fused or stand-alone); Gemm: scalar factor
  float s = 1.f, bias = 0.f;  // Scale: y = x * s + bias
  bool ta = false, tb = false;  // Gemm: transpose A / B
  u32 axis = 0, offset = 0;     // Slice (size is osz[axis]); Join axis
  u32 before = 0, after = 0;    // Pad along the last axis (zeros)
  float eps = 0.f;              // Norm (statistics over `axis`)
};

class Graph {
 public:
  struct In {
    u32 sz[4];
    bool owned;     // constant owned by the backend after initialisation
    bool fixed;     // constant that stays an ordinary input (operators that do not accept owned tensors): bound once
    size_t offset;  // owned / fixed: index into cdata
    u32 n() const { return sz[0] * sz[1] * sz[2] * sz[3]; }
  };
  std::vector<In> inputs;
  std::vector<float> cdata;  // all constants, fp32
  std::vector<Node> nodes;
  std::vector<X> outs;

  // Appends the inputs, constants and nodes of `b` (its outputs are not taken over).  A tensor of `b` becomes a tensor
  // of this graph through Offsets::map.  The result is the graph that building `b`'s nodes here directly would give.
  struct Offsets {
    int node = 0;
    u32 input = 0;
    X map(X x) const {
      if (x.node >= 0) x.node += node;
      else x.index += input;
      return x;
    }
  };
  Offsets append(const Graph& b) {
    const Offsets o{int(nodes.size()), u32(inputs.size())};
    const size_t c0 = cdata.size();
    cdata.insert(cdata.end(), b.cdata.begin(), b.cdata.end());
    inputs.reserve(inputs.size() + b.inputs.size());
    for (In in : b.inputs) {
      if (in.owned || in.fixed) in.offset += c0;
      inputs.push_back(in);
    }
    nodes.reserve(nodes.size() + b.nodes.size());
    for (Node n : b.nodes) {
      for (X& x : n.in)
        if (x.valid) x = o.map(x);
      nodes.push_back(n);
    }
    n_linear_gemm += b.n_linear_gemm;
    return o;
  }

  X input(std::initializer_list<u32> sz) { return add_input(sz.begin(), false, nullptr); }
  X constant(const float* data, std::initializer_list<u32> sz) { return add_input(sz.begin(), true, data); }
  X fixed(const float* data, std::initializer_list<u32> sz) { return add_input(sz.begin(), false, data); }
  // same buffer read through explicit strides (transpose / repeat without copying); element i of the
  // new shape lives at sum(index[d] * st[d])
  static X strided(X x, std::initializer_list<u32> sz, std::initializer_list<u32> st) {
    if (x.has_st) throw std::runtime_error("strided: already strided");
    std::copy(sz.begin(), sz.end(), x.sz);
    std::copy(st.begin(), st.end(), x.st);
    x.has_st = true;
    return x;
  }
  X copy(const X& x) { return scale(x, 1.0f); }  // materialises a strided view
  void output(const X& x) {
    if (x.node < 0) throw std::runtime_error("graph output must come from a node");
    outs.push_back(x);
  }

  // same buffer, different shape (element count must match)
  static X reshape(X x, std::initializer_list<u32> sz) {
    const u32 n = x.n();
    std::copy(sz.begin(), sz.end(), x.sz);
    if (x.has_st || x.n() != n) throw std::runtime_error("reshape: element count mismatch");
    return x;
  }
  // [.., 1] -> [.., w]: repeat along the last axis without copying (stride 0)
  static X broadcast_last(X x, u32 w) {
    if (x.sz[3] != 1 || x.has_st) throw std::runtime_error("broadcast_last: last dimension must be 1");
    x.st[0] = x.sz[1] * x.sz[2];
    x.st[1] = x.sz[2];
    x.st[2] = 1;
    x.st[3] = 0;
    x.has_st = true;
    x.sz[3] = w;
    return x;
  }

  // 1-D convolution over the last axis.  w: [O, I/groups, 1, K] (transposed: [I, O/groups, 1, K]), b: [1, O, 1, 1]
  X conv(const X& x, const X& w, const X* b, u32 stride, u32 dil, u32 pad_l, u32 pad_r, Act act = Act::None,
         float alpha = 0.f, bool transposed = false, u32 groups = 1) {
    const u32 K = w.sz[3], T = x.sz[3];
    (void)K; (void)T;
    if (x.sz[2] != 1 || w.sz[2] != 1) throw std::runtime_error("conv: 1-D convolution expects H == 1");
    return conv2d(x, w, b, 1, stride, dil, 0, 0, pad_l, pad_r, act, alpha, transposed, groups);
  }
  // 2-D convolution.  w: [O, I/groups, KH, KW] (transposed: [I, O/groups, KH, KW]).  Dilation applies to W only.
  // Transposed: output = (in - 1) * stride + kernel - pad_start - pad_end per axis (no output padding).
  X conv2d(const X& x, const X& w, const X* b, u32 stride_h, u32 stride_w, u32 dil, u32 pad_t, u32 pad_b, u32 pad_l,
           u32 pad_r, Act act = Act::None, float alpha = 0.f, bool transposed = false, u32 groups = 1) {
    const u32 KH = w.sz[2], K = w.sz[3], Hh = x.sz[2], T = x.sz[3];
    if (k1_gemm && KH == 1 && K == 1 && Hh == 1 && stride_h == 1 && stride_w == 1 && !transposed && groups == 1 &&
        pad_t + pad_b + pad_l + pad_r == 0 && act != Act::LRelu && !x.has_st && w.node < 0 && !w.has_st && w.sz[1] == x.sz[1] &&
        (!b || (b->node < 0 && !b->has_st)))
      return linear_gemm(x, w, b, act);
    Node n;
    n.op = Op::Conv;
    n.in[0] = x; n.in[1] = w; n.nin = 2;
    if (b) { n.in[2] = *b; n.nin = 3; }
    n.stride = stride_w; n.dil = dil; n.pad_l = pad_l; n.pad_r = pad_r; n.groups = groups;
    n.stride_h = stride_h; n.pad_t = pad_t; n.pad_b = pad_b;
    n.transposed = transposed; n.act = act; n.alpha = alpha;
    n.osz[1] = transposed ? w.sz[1] * groups : w.sz[0];
    n.osz[2] = transposed ? (Hh - 1) * stride_h + KH - pad_t - pad_b : (Hh + pad_t + pad_b - KH) / stride_h + 1;
    n.osz[3] = transposed ? (T - 1) * stride_w + dil * (K - 1) + 1 - pad_l - pad_r
                          : (T + pad_l + pad_r - dil * (K - 1) - 1) / stride_w + 1;
    if ((transposed ? w.sz[0] : w.sz[1] * groups) != x.sz[1]) throw std::runtime_error("conv: channel mismatch");
    return push(n);
  }
  // A 1x1 convolution written as a matrix product: Y[O x T] = W[O x I] * X[I x T] (+ bias repeated over T).
  // x: [1, I, 1, T] (read as [1, 1, I, T]); w: constant [O, I, 1, 1] (re-declared as [1, 1, O, I]); b: constant
  // [1, O, 1, 1] (replaced by a constant [1, 1, O, T]).  The constants must not be used by another node.
  bool k1_gemm = false;  // while set, conv() / conv2d() route eligible 1x1 convolutions here
  int n_linear_gemm = 0;
  X linear_gemm(const X& x, const X& w, const X* b, Act act = Act::None) {
    const u32 O = w.sz[0], I = w.sz[1], T = x.sz[3];
    In& wi = inputs[size_t(w.index)];
    wi.sz[0] = 1; wi.sz[1] = 1; wi.sz[2] = O; wi.sz[3] = I;
    X w2 = w;
    w2.sz[0] = 1; w2.sz[1] = 1; w2.sz[2] = O; w2.sz[3] = I;
    X c;
    if (b) {
      const size_t old = inputs[size_t(b->index)].offset, off = cdata.size();
      cdata.resize(off + size_t(O) * T);
      for (u32 o = 0; o < O; ++o)
        for (u32 t = 0; t < T; ++t) cdata[off + size_t(o) * T + t] = cdata[old + o];
      In& bi = inputs[size_t(b->index)];
      bi.offset = off;
      bi.sz[0] = 1; bi.sz[1] = 1; bi.sz[2] = O; bi.sz[3] = T;
      c = *b;
      c.sz[0] = 1; c.sz[1] = 1; c.sz[2] = O; c.sz[3] = T;
    }
    ++n_linear_gemm;
    X y = gemm(w2, reshape(x, {1, 1, I, T}), false, false, 1.f, act, b ? &c : nullptr);
    return reshape(y, {1, O, 1, T});
  }
  X gelu(const X& x) { return push(unary(Op::Gelu, x)); }
  X abs(const X& x) { return push(unary(Op::Abs, x)); }
  X sign(const X& x) { return push(unary(Op::Sign, x)); }    // -1, 0, +1
  X log(const X& x) { return push(unary(Op::Log, x)); }
  X floor(const X& x) { return push(unary(Op::Floor, x)); }
  X sin(const X& x) { return push(unary(Op::Sin, x)); }
  X round(const X& x) { return push(unary(Op::Round, x)); }  // halves to nearest even
  X clip(const X& x, float lo, float hi) {
    Node n = unary(Op::Clip, x);
    n.s = lo; n.bias = hi;
    return push(n);
  }
  X relu(const X& x) { return lrelu(x, 0.f); }
  // number of runtime inputs created so far (= binding index of the next one)
  size_t runtime_inputs() const {
    size_t r = 0;
    for (const auto& in : inputs) r += !in.owned && !in.fixed;
    return r;
  }  // x * 0.5 * (1 + erf(x / sqrt(2)))
  // Bidirectional GRU, PyTorch semantics (reset gate applied after the recurrent linear map), zero initial state.
  // x: [1, T, 1, I];  w: [1, 2, 3H, I], r: [1, 2, 3H, H], gates ordered z, r, n;  b: [1, 1, 2, 6H] = (b_ih, b_hh) per
  // direction, same gate order.  Output: [T, 2, 1, H] (index 0 forward, 1 backward, both aligned to time).
  X gru(const X& x, const X& w, const X& r, const X& b) {
    Node n;
    n.op = Op::Gru;
    n.in[0] = x; n.in[1] = w; n.in[2] = r; n.in[3] = b; n.nin = 4;
    n.osz[0] = x.sz[1]; n.osz[1] = 2; n.osz[2] = 1; n.osz[3] = r.sz[3];
    return push(n);
  }
  X add(const X& a, const X& b) { return binary(Op::Add, a, b); }
  X sub(const X& a, const X& b) { return binary(Op::Sub, a, b); }
  X mul(const X& a, const X& b) { return binary(Op::Mul, a, b); }
  X div(const X& a, const X& b) { return binary(Op::Div, a, b); }
  X scale(const X& x, float s, float bias = 0.f) {  // y = x * s + bias
    Node n = unary(Op::Scale, x);
    n.s = s; n.bias = bias;
    return push(n);
  }
  X exp(const X& x) { return push(unary(Op::Exp, x)); }
  X lrelu(const X& x, float alpha) {
    Node n = unary(Op::LRelu, x);
    n.alpha = alpha;
    return push(n);
  }
  // matrix product over the last two axes: op(A) * op(B) * alpha, leading axes are batch
  // optional c: added to the product (same shape as the output)
  X gemm(const X& a, const X& b, bool trans_a, bool trans_b, float alpha = 1.f, Act act = Act::None,
         const X* c = nullptr) {
    const u32 M = trans_a ? a.sz[3] : a.sz[2], Ka = trans_a ? a.sz[2] : a.sz[3];
    const u32 Kb = trans_b ? b.sz[3] : b.sz[2], N = trans_b ? b.sz[2] : b.sz[3];
    if (Ka != Kb || a.sz[0] != b.sz[0] || a.sz[1] != b.sz[1]) throw std::runtime_error("gemm: shape mismatch");
    Node n;
    n.op = Op::Gemm;
    n.in[0] = a; n.in[1] = b; n.nin = 2;
    if (c) { n.in[2] = *c; n.nin = 3; }
    n.ta = trans_a; n.tb = trans_b; n.alpha = alpha; n.act = act;
    n.osz[0] = a.sz[0]; n.osz[1] = a.sz[1]; n.osz[2] = M; n.osz[3] = N;
    return push(n);
  }
  X reduce_last(const X& x, bool max) {  // max or sum over the last axis, which is kept with size 1
    Node n = unary(max ? Op::ReduceMax : Op::ReduceSum, x);
    n.osz[3] = 1;
    return push(n);
  }
  X slice(const X& x, u32 axis, u32 offset, u32 size) {
    if (offset + size > x.sz[axis]) throw std::runtime_error("slice: out of range");
    Node n = unary(Op::Slice, x);
    n.axis = axis; n.offset = offset;
    n.osz[axis] = size;
    return push(n);
  }
  X join2(const X& a, const X& b, u32 axis) {
    Node n;
    n.op = Op::Join;
    n.in[0] = a; n.in[1] = b; n.nin = 2;
    n.axis = axis;
    for (int i = 0; i < 4; ++i) n.osz[i] = a.sz[i];
    n.osz[axis] += b.sz[axis];
    return push(n);
  }
  X pad_last(const X& x, u32 before, u32 after) {  // zero padding along the last axis
    Node n = unary(Op::Pad, x);
    n.before = before; n.after = after;
    n.osz[3] = x.sz[3] + before + after;
    return push(n);
  }
  // (x - mean) / sqrt(var + eps) * gamma + beta; gamma, beta: [1, C, 1, 1].
  // axis 1: statistics over the channels of each position (LayerNorm); axis 3: over the last axis of each channel
  X norm(const X& x, const X& gamma, const X& beta, float eps, u32 axis) {
    Node n = unary(Op::Norm, x);
    n.in[1] = gamma; n.in[2] = beta; n.nin = 3;
    n.eps = eps;
    n.axis = axis;
    return push(n);
  }
  X norm_channels(const X& x, const X& gamma, const X& beta, float eps) { return norm(x, gamma, beta, eps, 1); }

 private:
  X add_input(const u32* sz, bool owned, const float* data) {
    X x;
    x.index = u32(inputs.size());
    for (int i = 0; i < 4; ++i) x.sz[i] = sz[i];
    x.owned = owned;
    x.valid = true;
    In in{};
    for (int i = 0; i < 4; ++i) in.sz[i] = sz[i];
    in.owned = owned;
    in.fixed = !owned && data != nullptr;
    if (data) {
      in.offset = cdata.size();
      cdata.insert(cdata.end(), data, data + x.n());
    }
    inputs.push_back(in);
    return x;
  }
  static Node unary(Op op, const X& x) {
    Node n;
    n.op = op;
    n.in[0] = x; n.nin = 1;
    for (int i = 0; i < 4; ++i) n.osz[i] = x.sz[i];
    return n;
  }
  X binary(Op op, const X& a, const X& b) {
    for (int i = 0; i < 4; ++i)
      if (a.sz[i] != b.sz[i]) throw std::runtime_error("element-wise op: shape mismatch");
    Node n = unary(op, a);
    n.in[1] = b; n.nin = 2;
    return push(n);
  }
  X push(const Node& n) {
    for (int i = 0; i < n.nin; ++i)
      if (!n.in[i].valid && !(i == 2 && n.op == Op::Conv)) throw std::runtime_error("use of an unset tensor");
    nodes.push_back(n);
    X y;
    y.node = int(nodes.size()) - 1;
    for (int i = 0; i < 4; ++i) y.sz[i] = n.osz[i];
    y.valid = true;
    return y;
  }
};

}  // namespace rvcn::dml
