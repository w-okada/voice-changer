// rvc-native: everything between the RMVPE salience and the synthesizer as dml::Graph nodes, so that the
// whole pipeline runs in one dispatch without a CPU round trip.
// Same definitions as the CPU code: Rmvpe::decode_frame (argmax, +-4 bin weighted average, threshold),
// Pipeline::post_f0 (np.interp over unvoiced frames, pitch shift, coarse mel quantisation), the rolling
// cache of pipeline.hpp, the pitch embedding lookup and Synth::source (SineGen + l_linear + tanh).
// Only float tensors are used: comparisons are built from sign / abs / clip, lookups from one-hot
// matrices and GEMM.  Arithmetic is fp32 where the CPU code uses fp64 (decode, interpolation, phase sum).
#pragma once
#include <cmath>
#include <vector>
#include "ir.hpp"

namespace rvcn::dml {

struct F0Graph {
  static constexpr int kBins = 360;
  X f0_raw;   // [1, 1, 1, n]  decoded F0 in Hz, 0 = unvoiced
  X pitchf;   // [1, 1, 1, T]  F0 fed to the synthesizer (rolling: also the next state)
  X coarse;   // [1, 1, 1, T]  coarse pitch 1..255 (integral values)

  static u32 U(int v) { return u32(v); }
  static X bc_rows(const X& col, u32 w) { return Graph::broadcast_last(col, w); }  // [.., n, 1] -> [.., n, w]

  // salience: [1, 1, Tm, 360]; n: valid frames (<= Tm)
  static X decode(Graph& g, const X& salience, int n, float thred = 0.03f) {
    const u32 N = U(n), B = kBins;
    X S = salience.sz[2] == N ? salience : g.slice(salience, 2, 0, N);
    X m = g.reduce_last(S, true);                                   // [1,1,n,1]
    X onehot = g.scale(g.sign(g.sub(S, bc_rows(m, B))), 1.f, 1.f);  // 1 where S == max
    // keep the first maximum only (the CPU argmax takes the first)
    const std::vector<float> ones(B, 1.f);
    X cnt = g.conv2d(onehot, g.constant(ones.data(), {1, 1, 1, B - 1}), nullptr, 1, 1, 1, 0, 0, B - 1, 0);
    X first = g.relu(g.sub(onehot, g.clip(g.slice(cnt, 3, 0, B), 0.f, 1.f)));
    X W = g.conv2d(first, g.constant(ones.data(), {1, 1, 1, 9}), nullptr, 1, 1, 1, 0, 0, 4, 4);  // +-4 bins
    X SW = g.mul(S, W);
    std::vector<float> cents(size_t(N) * B);
    for (u32 t = 0; t < N; ++t)
      for (u32 i = 0; i < B; ++i) cents[size_t(t) * B + i] = float(20.0 * i + 1997.3794084376191);
    X ps = g.reduce_last(g.mul(SW, g.constant(cents.data(), {1, 1, N, B})), false);
    X ws = g.reduce_last(SW, false);
    X f = g.exp(g.scale(g.div(ps, ws), float(std::log(2.0) / 1200.0), float(std::log(10.0))));  // 10 * 2^(cents/1200)
    X voiced = g.relu(g.sign(g.scale(m, 1.f, -thred)));  // max > thred
    return g.mul(f, voiced);                             // [1,1,n,1]
  }

  // np.interp over the unvoiced frames (edge values held), f0: [1,1,n,1] -> [1,1,n,1]
  static X interpolate(Graph& g, const X& f0, int n) {
    const u32 N = U(n);
    std::vector<float> j1(N), nj(N), i1(N), L(size_t(N) * N), Um(size_t(N) * N), J1(size_t(N) * N), NJ(size_t(N) * N);
    for (u32 i = 0; i < N; ++i) {
      j1[i] = float(i + 1);
      nj[i] = float(N - i);
      i1[i] = float(i + 1);
      for (u32 j = 0; j < N; ++j) {
        L[size_t(i) * N + j] = j <= i ? 1.f : 0.f;
        Um[size_t(i) * N + j] = j >= i ? 1.f : 0.f;
        J1[size_t(i) * N + j] = float(j + 1);
        NJ[size_t(i) * N + j] = float(N - j);
      }
    }
    X v = Graph::reshape(g.relu(g.sign(f0)), {1, 1, 1, N});  // voiced flags as a row
    auto rows = [&](const X& row) { return Graph::strided(row, {1, 1, N, N}, {0, 0, 0, 1}); };
    // P1 = (index of the last voiced frame <= i) + 1, 0 if none; N1 = n - (index of the first voiced frame >= i), 0 if none
    X P1 = g.reduce_last(g.mul(rows(g.mul(v, g.constant(j1.data(), {1, 1, 1, N}))), g.constant(L.data(), {1, 1, N, N})), true);
    X N1 = g.reduce_last(g.mul(rows(g.mul(v, g.constant(nj.data(), {1, 1, 1, N}))), g.constant(Um.data(), {1, 1, N, N})), true);
    auto pick = [&](const std::vector<float>& idx, const X& key) {  // f0 at the frame whose index code equals key
      X oh = g.relu(g.scale(g.abs(g.sub(g.constant(idx.data(), {1, 1, N, N}), bc_rows(key, N))), -1.f, 1.f));
      return g.gemm(oh, f0, false, false);
    };
    X fp = pick(J1, P1), fn = pick(NJ, N1);
    X hp = g.clip(P1, 0.f, 1.f), hn = g.clip(N1, 0.f, 1.f);
    X fp2 = g.add(fp, g.mul(g.scale(hp, -1.f, 1.f), fn));  // no voiced frame before: hold the next one
    X fn2 = g.add(fn, g.mul(g.scale(hn, -1.f, 1.f), fp));  // none after: hold the previous one
    X num = g.sub(g.constant(i1.data(), {1, 1, N, 1}), P1);                       // i - p
    X den = g.scale(g.relu(g.scale(g.add(N1, P1), -1.f, float(N))), 1.f, 1.f);    // max(q - p, 1)
    return g.add(fp2, g.mul(g.sub(fn2, fp2), g.div(num, den)));
  }

  // coarse pitch of Pipeline::post_f0, same operation order.  p: [1,1,1,T]
  static X quantise(Graph& g, const X& p) {
    const u32 T = p.sz[3];
    const float mel_min = float(1127.0 * std::log(1.0 + 50.0 / 700.0));
    const float mel_rng = float(1127.0 * std::log(1.0 + 1100.0 / 700.0) - 1127.0 * std::log(1.0 + 50.0 / 700.0));
    const std::vector<float> c700(T, 700.f), crng(T, mel_rng);
    X m = g.scale(g.log(g.scale(g.div(p, g.constant(c700.data(), {1, 1, 1, T})), 1.f, 1.f)), 1127.f);
    m = g.div(g.scale(g.scale(m, 1.f, -mel_min), 254.f), g.constant(crng.data(), {1, 1, 1, T}));
    return g.round(g.clip(g.scale(m, 1.f, 1.f), 1.f, 255.f));  // unvoiced (0 Hz) falls below 1 and is clipped to 1
  }

  // pitch embedding lookup: coarse [1,1,1,T], table [256][hidden] -> [1, hidden, 1, T]
  static X embed(Graph& g, const X& coarse_, const std::vector<float>& table, int hidden) {
    const u32 T = coarse_.sz[3], H = U(hidden);
    std::vector<float> K(size_t(256) * T), wt(size_t(H) * 256);
    for (u32 k = 0; k < 256; ++k)
      for (u32 t = 0; t < T; ++t) K[size_t(k) * T + t] = float(k);
    for (u32 h = 0; h < H; ++h)
      for (u32 k = 0; k < 256; ++k) wt[size_t(h) * 256 + k] = table[size_t(k) * H + h];
    X oh = g.relu(g.scale(g.abs(g.sub(Graph::strided(coarse_, {1, 256, 1, T}, {0, 0, 0, 1}), g.constant(K.data(), {1, 256, 1, T}))), -1.f, 1.f));
    return g.conv(oh, g.constant(wt.data(), {H, 256, 1, 1}), nullptr, 1, 1, 0, 0);
  }

  // Synth::source.  f: [1,1,1,Td] F0 of the decoded frames; noise: [1,1,Td,upp] standard normal -> [1,1,1,Td*upp]
  static X source(Graph& g, const X& f, const X& noise, int sr, int upp, float lin_w, float lin_b) {
    const u32 Td = f.sz[3], Up = U(upp);
    const std::vector<float> csr(Td, float(sr));
    std::vector<float> ramp(size_t(Td) * Up), Ls(size_t(Td) * Td);
    for (u32 i = 0; i < Td; ++i) {
      for (u32 k = 0; k < Up; ++k) ramp[size_t(i) * Up + k] = float(k + 1);
      for (u32 j = 0; j < Td; ++j) Ls[size_t(i) * Td + j] = j < i ? 1.f : 0.f;
    }
    X base = Graph::reshape(g.div(f, g.constant(csr.data(), {1, 1, 1, Td})), {1, 1, Td, 1});  // cycles per sample
    X last = g.scale(base, float(upp), 0.5f);
    X r2 = g.scale(g.sub(last, g.floor(last)), 1.f, -0.5f);  // per-frame phase advance wrapped to [-0.5, 0.5)
    X cum = g.gemm(g.constant(Ls.data(), {1, 1, Td, Td}), r2, false, false);  // phase at the start of each frame
    X prev = g.sub(cum, g.floor(cum));
    auto cols = [&](const X& col) { return Graph::strided(col, {1, 1, Td, Up}, {0, 0, 1, 0}); };
    X rad = g.add(g.mul(cols(base), g.constant(ramp.data(), {1, 1, Td, Up})), cols(prev));
    X sine = g.scale(g.sin(g.scale(rad, float(2.0 * M_PI))), 0.1f);
    X uv = g.relu(g.sign(base));
    const float na_v = 0.003f, na_u = float(0.1 / 3.0);
    X na = g.scale(uv, na_v - na_u, na_u);
    X mix = g.add(g.mul(sine, cols(uv)), g.mul(noise, cols(na)));
    X bb = g.constant(&lin_b, {1, 1, 1, 1});
    X har = g.conv2d(mix, g.constant(&lin_w, {1, 1, 1, 1}), &bb, 1, 1, 1, 0, 0, 0, 0, Act::Tanh);
    return Graph::reshape(har, {1, 1, 1, Td * Up});
  }

  // nn.Upsample / F.interpolate (linear, align_corners = False) by an even factor u along the last axis:
  // one replicated column at each end, then a transposed convolution with the triangular kernel `tri`
  // (Synth::rg_linear_kernel), depthwise over the C channels.  x: [1, C, 1, T] -> [1, C, 1, T*u]
  static X upsample_linear(Graph& g, const X& x, int u, const std::vector<float>& tri) {
    const u32 C = x.sz[1], T = x.sz[3], K = U(2 * u);
    std::vector<float> w(size_t(C) * K);
    for (u32 c = 0; c < C; ++c) std::copy(tri.begin(), tri.end(), w.begin() + ptrdiff_t(size_t(c) * K));
    X xp = g.join2(g.join2(g.slice(x, 3, 0, 1), x, 3), g.slice(x, 3, T - 1, 1), 3);
    return g.conv(xp, g.constant(w.data(), {C, 1, 1, K}), nullptr, U(u), 1, U(3 * u / 2), U(3 * u / 2), Act::None, 0.f,
                  true, C);
  }

  // Synth::rg_source (RefineGAN).  f: [1,1,1,Td] F0 of the decoded frames; noise: [1,1,Td,upp] standard normal;
  // tri: Synth::rg_linear_kernel(upp); merge_w: dec.m_source.merge.0.weight  -> [1,1,1,Td*upp]
  // The phase is the running sum of f0 / sr over the samples: the sum of the frames before (triangular GEMM over the
  // frames, wrapped) plus the running sum inside the frame (GEMM with a upp x upp triangular matrix).
  static X source_refine(Graph& g, const X& f, const X& noise, int sr, int upp, const std::vector<float>& tri,
                         float merge_w) {
    const u32 Td = f.sz[3], Up = U(upp), L = Td * Up;
    X fi = upsample_linear(g, f, upp, tri);  // [1,1,1,L]
    const std::vector<float> csr(L, float(sr));
    X rad = Graph::reshape(g.div(fi, g.constant(csr.data(), {1, 1, 1, L})), {1, 1, Td, Up});  // cycles per sample
    std::vector<float> Ls(size_t(Td) * Td), Lw(size_t(Up) * Up);
    for (u32 i = 0; i < Td; ++i)
      for (u32 j = 0; j < Td; ++j) Ls[size_t(i) * Td + j] = j < i ? 1.f : 0.f;
    for (u32 i = 0; i < Up; ++i)
      for (u32 j = 0; j < Up; ++j) Lw[size_t(i) * Up + j] = i <= j ? 1.f : 0.f;
    X fsum = g.reduce_last(rad, false);                                          // [1,1,Td,1] cycles per frame
    X cum = g.gemm(g.constant(Ls.data(), {1, 1, Td, Td}), fsum, false, false);   // cycles before each frame
    X prev = g.sub(cum, g.floor(cum));
    X within = g.gemm(rad, g.constant(Lw.data(), {1, 1, Up, Up}), false, false); // [1,1,Td,Up] running sum in the frame
    X phase = g.add(within, Graph::strided(prev, {1, 1, Td, Up}, {0, 0, 1, 0}));
    X sine = g.scale(g.sin(g.scale(phase, float(2.0 * M_PI))), 0.1f);
    X uv = g.relu(g.sign(rad));
    const float na_v = 0.003f, na_u = float(0.1 / 3.0);
    X mix = g.add(g.mul(sine, uv), g.mul(noise, g.scale(uv, na_v - na_u, na_u)));
    const float zero = 0.f;
    X bb = g.constant(&zero, {1, 1, 1, 1});
    X har = g.conv2d(mix, g.constant(&merge_w, {1, 1, 1, 1}), &bb, 1, 1, 1, 0, 0, 0, 0, Act::Tanh);
    return Graph::reshape(har, {1, 1, 1, L});
  }
};

}  // namespace rvcn::dml
