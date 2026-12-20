// rvc-native: operator-level test graphs shared by the backend checks (rvcn_trt_optest, rvcn_metal_optest).
// check(name, graph, runtime_inputs) is called once per case.
#pragma once
#include <random>
#include <vector>
#include "rvcn/dml/ir.hpp"

namespace rvcn_tools {

template <class Check>
void op_cases(Check&& check) {
  using rvcn::dml::Act;
  using rvcn::dml::Graph;
  using rvcn::dml::X;
  namespace dml = rvcn::dml;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  auto rnd = [&](size_t n, float sc = 1.f) {
    std::vector<float> v(n);
    for (auto& x : v) x = sc * nd(rng);
    return v;
  };
  {
    Graph g;
    X x = g.input({1, 8, 1, 20});
    const auto w = rnd(16 * 8 * 7, 0.2f), b = rnd(16);
    X bb = g.constant(b.data(), {1, 16, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {16, 8, 1, 7}), &bb, 1, 1, 3, 3, Act::LRelu, 0.1f));
    check("conv k7 pad3 +bias +fused lrelu", g, {rnd(8 * 20)});
  }
  {
    Graph g;
    X x = g.input({1, 8, 1, 40});
    const auto w = rnd(8 * 8 * 3, 0.2f), b = rnd(8);
    X bb = g.constant(b.data(), {1, 8, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {8, 8, 1, 3}), &bb, 1, 5, 5, 5, Act::Tanh));
    check("conv k3 dilation5 +fused tanh", g, {rnd(8 * 40)});
  }
  {
    Graph g;
    X x = g.input({1, 8, 1, 40});
    const auto w = rnd(8 * 8 * 5, 0.2f), b = rnd(8);
    X bb = g.constant(b.data(), {1, 8, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {8, 8, 1, 5}), &bb, 1, 1, 2, 2, Act::Sigmoid));
    check("conv k5 +fused sigmoid", g, {rnd(8 * 40)});
  }
  {
    Graph g;
    X x = g.input({1, 1, 1, 400});
    const auto w = rnd(6 * 20, 0.2f), b = rnd(6);
    X bb = g.constant(b.data(), {1, 6, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {6, 1, 1, 20}), &bb, 10, 1, 5, 5));
    check("conv stride10 k20 pad5", g, {rnd(400)});
  }
  {
    Graph g;
    X x = g.input({1, 8, 1, 10});
    const auto w = rnd(8 * 4 * 16, 0.2f), b = rnd(4);
    X bb = g.constant(b.data(), {1, 4, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {8, 4, 1, 16}), &bb, 8, 1, 4, 4, Act::None, 0.f, true));
    check("transposed conv stride8 k16 pad4", g, {rnd(8 * 10)});
  }
  {
    Graph g;
    X x = g.input({1, 4, 1, 16}), y = g.input({1, 4, 1, 16});
    X t = g.add(g.mul(x, y), g.scale(g.exp(g.scale(x, 0.3f)), 1.0f / 3.0f, 0.25f));
    g.output(g.lrelu(g.sub(t, y), 0.01f));
    check("add/sub/mul/scale/exp/lrelu", g, {rnd(64), rnd(64)});
  }
  {
    Graph g;
    X a = g.input({1, 2, 6, 5}), b = g.input({1, 2, 6, 7});
    g.output(g.gemm(a, b, true, false, 0.5f));
    check("gemm A^T B (batch of 2)", g, {rnd(60), rnd(84)});
  }
  {
    Graph g;
    X a = g.input({1, 2, 6, 5}), b = g.input({1, 2, 7, 5});
    g.output(g.gemm(a, b, false, true));
    check("gemm A B^T (batch of 2)", g, {rnd(60), rnd(70)});
  }
  {
    Graph g;
    X x = g.input({1, 4, 1, 5});
    const auto w = rnd(12 * 4), c = rnd(2 * 6 * 7);
    X q = Graph::reshape(g.conv(x, g.constant(w.data(), {12, 4, 1, 1}), nullptr, 1, 1, 0, 0), {1, 2, 6, 5});
    X o = g.gemm(q, g.constant(c.data(), {1, 2, 6, 7}), true, false);  // [1, 2, 5, 7]
    g.output(g.scale(Graph::reshape(o, {1, 10, 1, 7}), 2.0f));
    check("reshape on an edge (conv->gemm)", g, {rnd(20)});
  }
  {
    Graph g;
    X x = g.input({1, 2, 5, 9});
    X mx = g.reduce_last(x, true);
    X e = g.exp(g.sub(x, Graph::broadcast_last(mx, 9)));
    g.output(g.div(e, Graph::broadcast_last(g.reduce_last(e, false), 9)));
    check("softmax: reduce + broadcast stride", g, {rnd(90, 3.f)});
  }
  {
    const dml::u32 T = 6, R = 2 * T - 1;
    Graph g;
    X r = g.input({1, 2, T, R});
    r = g.pad_last(r, 0, 1);
    r = g.pad_last(Graph::reshape(r, {1, 2, 1, T * 2 * T}), 0, T - 1);
    r = Graph::reshape(r, {1, 2, T + 1, R});
    g.output(g.slice(g.slice(r, 2, 0, T), 3, T - 1, T));
    check("pad/reshape/slice (rel->abs)", g, {rnd(2 * T * R)});
  }
  {
    const dml::u32 T = 6, R = 2 * T - 1;
    Graph g;
    X p = g.input({1, 2, T, T});
    p = g.pad_last(p, 0, T - 1);
    p = g.pad_last(Graph::reshape(p, {1, 2, 1, T * R}), T, 0);
    p = Graph::reshape(p, {1, 2, T, 2 * T});
    g.output(g.slice(p, 3, 1, R));
    check("pad/reshape/slice (abs->rel)", g, {rnd(2 * T * T)});
  }
  {
    Graph g;
    X x = g.input({1, 8, 1, 12});
    X a = g.slice(x, 1, 0, 4), b = g.slice(x, 1, 4, 4);
    g.output(g.slice(g.join2(b, a, 1), 3, 3, 7));
    check("slice channels / join / slice time", g, {rnd(96)});
  }
  {
    Graph g;
    X x = g.input({1, 16, 1, 9});
    const auto ga = rnd(16), be = rnd(16);
    g.output(g.norm_channels(x, g.constant(ga.data(), {1, 16, 1, 1}), g.constant(be.data(), {1, 16, 1, 1}), 1e-5f));
    check("layer norm over channels (MVN1)", g, {rnd(144, 2.f)});
  }
  // ---- operators added for the HuBERT / RMVPE graphs ----
  {
    Graph g;
    X x = g.input({1, 3, 12, 10});
    const auto w = rnd(5 * 3 * 9, 0.2f), b = rnd(5);
    X bb = g.constant(b.data(), {1, 5, 1, 1});
    g.output(g.conv2d(x, g.constant(w.data(), {5, 3, 3, 3}), &bb, 1, 1, 1, 1, 1, 1, 1, Act::Relu));
    check("conv2d 3x3 pad1 +bias +fused relu", g, {rnd(3 * 12 * 10)});
  }
  {
    Graph g;
    X x = g.input({1, 4, 8, 6});
    const std::vector<float> w(4 * 4, 0.25f);
    g.output(g.conv2d(x, g.constant(w.data(), {4, 1, 2, 2}), nullptr, 2, 2, 1, 0, 0, 0, 0, Act::None, 0.f, false, 4));
    check("conv2d depthwise 2x2 stride2 (avgpool)", g, {rnd(4 * 8 * 6)});
  }
  {
    Graph g;
    X x = g.input({1, 6, 4, 5});
    const auto w = rnd(6 * 3 * 9, 0.2f), b = rnd(3);
    X bb = g.constant(b.data(), {1, 3, 1, 1});
    g.output(g.conv2d(x, g.constant(w.data(), {6, 3, 3, 3}), &bb, 2, 2, 1, 1, 0, 1, 0, Act::Relu, 0.f, true));
    check("transposed conv2d 3x3 s2 pad(1,0)", g, {rnd(6 * 4 * 5)});
  }
  {
    Graph g;
    X x = g.input({1, 4, 1, 50});
    g.output(g.gelu(x));
    check("gelu", g, {rnd(200, 2.f)});
  }
  {
    Graph g;
    X x = g.input({1, 6, 1, 40});
    const auto ga = rnd(6), be = rnd(6);
    g.output(g.norm(x, g.constant(ga.data(), {1, 6, 1, 1}), g.constant(be.data(), {1, 6, 1, 1}), 1e-5f, 3));
    check("norm over time per channel", g, {rnd(240, 3.f)});
  }
  {
    Graph g;
    X x = g.input({1, 16, 1, 9});
    const auto w = rnd(16 * 4 * 8, 0.2f), b = rnd(16);
    X bb = g.constant(b.data(), {1, 16, 1, 1});
    g.output(g.conv(x, g.constant(w.data(), {16, 4, 1, 8}), &bb, 1, 1, 4, 3, Act::None, 0.f, false, 4));
    check("grouped conv k8 pad(4,3)", g, {rnd(16 * 9)});
  }
  {
    Graph g;
    X x = g.input({1, 3, 5, 4});  // [c][t][f] -> [t][c][f]
    X y = g.copy(Graph::strided(x, {1, 5, 3, 4}, {0, 4, 20, 1}));
    g.output(g.scale(Graph::reshape(y, {1, 5, 1, 12}), 2.0f));
    check("transpose by strides + copy", g, {rnd(60)});
  }
  {
    Graph g;
    X x = g.input({1, 3, 1, 4});  // repeat every element of the last axis twice
    X y = g.copy(Graph::strided(x, {1, 3, 4, 2}, {0, 4, 1, 0}));
    g.output(g.slice(Graph::reshape(y, {1, 3, 1, 8}), 3, 0, 7));
    check("repeat x2 by strides + slice", g, {rnd(12)});
  }
  {
    Graph g;
    const dml::u32 T = 7, I = 10, H = 8;  // (not H = 6: TensorRT-RTX 1.7.1 hangs creating the context for H = 6, T >= 5)
    X x = g.input({1, T, 1, I});
    const auto w = rnd(2 * 3 * H * I, 0.4f), r = rnd(2 * 3 * H * H, 0.4f), b = rnd(2 * 6 * H, 0.4f);
    X y = g.gru(x, g.fixed(w.data(), {1, 2, 3 * H, I}), g.fixed(r.data(), {1, 2, 3 * H, H}), g.fixed(b.data(), {1, 1, 2, 6 * H}));
    g.output(g.scale(Graph::reshape(y, {1, 1, T, 2 * H}), 1.0f));
    check("bidirectional GRU (fixed weights)", g, {rnd(T * I)});
  }
  {
    Graph g;
    X x = g.input({1, 1, 5, 8});
    const auto w = rnd(6 * 8, 0.5f), c = rnd(5 * 6);
    X cc = g.constant(c.data(), {1, 1, 5, 6});
    g.output(g.gemm(x, g.constant(w.data(), {1, 1, 6, 8}), false, true, 1.f, Act::Sigmoid, &cc));
    check("gemm A B^T + C + fused sigmoid", g, {rnd(40)});
  }
  // ---- operators added for the F0 graph ----
  {
    Graph g;
    X x = g.input({1, 1, 4, 30});
    X t = g.add(g.abs(x), g.scale(g.sign(x), 0.5f));
    t = g.add(t, g.scale(g.floor(g.scale(x, 3.7f)), 0.1f));
    t = g.add(t, g.sin(g.scale(x, 6.2831853f)));
    t = g.add(t, g.round(g.scale(x, 10.f)));
    g.output(g.add(g.clip(t, -2.f, 3.f), g.log(g.scale(g.abs(x), 1.f, 1.f))));
    auto v = rnd(120, 2.f);
    for (int i = 0; i < 8; ++i) v[size_t(i)] = float(i - 4) * 0.25f;  // exact halves and zero for sign / round
    check("abs/sign/floor/sin/round/clip/log", g, {v});
  }
  {
    Graph g;  // first-maximum one-hot (ties included) and the +-4 window used by the F0 decode
    X S = g.input({1, 1, 3, 40});
    X m = g.reduce_last(S, true);
    X oh = g.scale(g.sign(g.sub(S, Graph::broadcast_last(m, 40))), 1.f, 1.f);
    const std::vector<float> ones(40, 1.f);
    X cnt = g.conv2d(oh, g.constant(ones.data(), {1, 1, 1, 39}), nullptr, 1, 1, 1, 0, 0, 39, 0);
    X first = g.relu(g.sub(oh, g.clip(g.slice(cnt, 3, 0, 40), 0.f, 1.f)));
    g.output(g.conv2d(first, g.constant(ones.data(), {1, 1, 1, 9}), nullptr, 1, 1, 1, 0, 0, 4, 4));
    auto v = rnd(120);
    v[5] = v[17] = 9.f;   // tie in row 0
    v[40 + 39] = 9.f;     // maximum at the edge in row 1
    check("first-argmax one-hot + window", g, {v});
  }
  {
    Graph g;  // outer product through strides on both inputs + gemm with a column
    X c = g.input({1, 1, 5, 1}), r = g.input({1, 1, 1, 7});
    X o = g.mul(Graph::strided(c, {1, 1, 5, 7}, {0, 0, 1, 0}), Graph::strided(r, {1, 1, 5, 7}, {0, 0, 0, 1}));
    const auto L = rnd(25);
    g.output(g.add(o, Graph::broadcast_last(g.gemm(g.constant(L.data(), {1, 1, 5, 5}), c, false, false), 7)));
    check("strided outer product + gemm column", g, {rnd(5), rnd(7)});
  }
  {
    Graph g;  // scalar input broadcast with zero strides, one-hot lookup over channels
    X idx = g.input({1, 1, 1, 6}), sc = g.input({1, 1, 1, 1});
    std::vector<float> K(8 * 6), tab = rnd(3 * 8);
    for (int k = 0; k < 8; ++k)
      for (int t = 0; t < 6; ++t) K[size_t(k * 6 + t)] = float(k);
    X oh = g.relu(g.scale(g.abs(g.sub(Graph::strided(idx, {1, 8, 1, 6}, {0, 0, 0, 1}), g.constant(K.data(), {1, 8, 1, 6}))), -1.f, 1.f));
    X e = g.conv(oh, g.constant(tab.data(), {3, 8, 1, 1}), nullptr, 1, 1, 0, 0);
    g.output(g.mul(e, Graph::strided(sc, {1, 3, 1, 6}, {0, 0, 0, 0})));
    check("one-hot lookup + scalar broadcast", g, {{0.f, 7.f, 3.f, 3.f, 1.f, 5.f}, {1.5f}});
  }
}

}  // namespace rvcn_tools
