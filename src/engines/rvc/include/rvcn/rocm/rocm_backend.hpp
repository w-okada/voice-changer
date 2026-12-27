// rvc-native: ROCm executor for the tensor-graph IR (dml/ir.hpp).  Linux + AMD GPU.
// The graph is not compiled: it is turned into a list of kernel launches, and the list is replayed for every chunk.
// The kernels (kernels.hpp) take the shapes as arguments and are compiled once per process (about half a second);
// convolutions are done as matrix products.  A new voice model or chunk
// length therefore only costs reading the weights and copying them to the GPU.
// HIP and hipRTC are loaded at run time through the few C functions declared below, so building this needs no
// ROCm installation.
// Clean-room.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "../dml/ir.hpp"
#include "hip_api.hpp"
#include "kernels.hpp"

namespace rvcn::rocm {

using dml::Act;
using dml::Graph;
using dml::Node;
using dml::Op;
using dml::u32;
using dml::X;

struct Api : hiprt::Api {
  int (*hipModuleLoadData)(void** module, const void* image);
  int (*hipModuleUnload)(void*);
  int (*hipModuleGetFunction)(void** fn, void* module, const char* name);
  int (*hipModuleLaunchKernel)(void* fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, void* stream, void** params, void** extra);
  int (*rtcCreate)(void** prog, const char* src, const char* name, int n_headers, const char** headers, const char** names);
  int (*rtcCompile)(void* prog, int n_options, const char** options);
  int (*rtcLogSize)(void* prog, size_t*);
  int (*rtcLog)(void* prog, char*);
  int (*rtcCodeSize)(void* prog, size_t*);
  int (*rtcCode)(void* prog, char*);
  int (*rtcDestroy)(void** prog);
};

// Loads the libraries once per process; throws (and tries again next time) when they are missing.
inline const Api& api() {
  static std::mutex m;
  static Api a;
  static bool ready = false;
  std::lock_guard<std::mutex> lock(m);
  if (ready) return a;
  hiprt::prepare_environment();
  auto open = [](const char* what, const std::vector<std::string>& names) {
    std::string errs;
    void* h = hiprt::open_library(names, errs);
    if (!h) throw std::runtime_error(std::string(what) + " (part of ROCm) could not be loaded: " + errs);
    return h;
  };
  using hiprt::sym;
  void* h = open("the HIP runtime", {"libamdhip64.so.7", "libamdhip64.so.6"});
  a.load_hip(h);
  sym(h, a.hipModuleLoadData, "hipModuleLoadData");
  sym(h, a.hipModuleUnload, "hipModuleUnload");
  sym(h, a.hipModuleGetFunction, "hipModuleGetFunction");
  sym(h, a.hipModuleLaunchKernel, "hipModuleLaunchKernel");
  void* r = open("hipRTC", {"libhiprtc.so.7", "libhiprtc.so.6"});
  sym(r, a.rtcCreate, "hiprtcCreateProgram");
  sym(r, a.rtcCompile, "hiprtcCompileProgram");
  sym(r, a.rtcLogSize, "hiprtcGetProgramLogSize");
  sym(r, a.rtcLog, "hiprtcGetProgramLog");
  sym(r, a.rtcCodeSize, "hiprtcGetCodeSize");
  sym(r, a.rtcCode, "hiprtcGetCode");
  sym(r, a.rtcDestroy, "hiprtcDestroyProgram");
  ready = true;
  return a;
}
inline int default_device() { return hiprt::default_device(api()); }

// The stream and the compiled kernels of a GPU.
struct Context : hiprt::Stream {
  const Api& api;
  void* module = nullptr;
  void *ew, *unfold, *fold, *join, *window, *reduce, *norm, *gru, *gemm;
  double compile_ms = 0;
  explicit Context(int dev) : hiprt::Stream(rocm::api(), dev), api(rocm::api()) {
    try {
      const double t0 = hiprt::wall_ms();
      const std::vector<char> code = compile();
      a.ok(api.hipModuleLoadData(&module, code.data()), "loading the kernels");
      compile_ms = hiprt::wall_ms() - t0;
      const std::pair<void**, const char*> fns[] = {{&ew, "ew"},         {&unfold, "unfold"}, {&fold, "fold"}, {&join, "join"},
                                                    {&window, "window"}, {&reduce, "reduce"}, {&norm, "norm"},     {&gru, "gru"}, {&gemm, "gemm"}};
      for (const auto& f : fns) a.ok(api.hipModuleGetFunction(f.first, module, f.second), f.second);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Context() { release(); }

 private:
  void release() {
    if (module) api.hipModuleUnload(module);
    module = nullptr;
  }
  std::vector<char> compile() {  // for the current device
    void* prog = nullptr;
    if (api.rtcCreate(&prog, kernel_source, "rvcn_kernels", 0, nullptr, nullptr) != 0) throw std::runtime_error("hipRTC: cannot create a program");
    const char* opts[] = {"-O3", "-ffp-contract=fast"};
    const int e = api.rtcCompile(prog, 2, opts);
    std::vector<char> code;
    std::string log;
    size_t n = 0;
    if (e != 0) {
      if (api.rtcLogSize(prog, &n) == 0 && n) {
        log.resize(n);
        api.rtcLog(prog, log.data());
      }
    } else if (api.rtcCodeSize(prog, &n) == 0 && n) {
      code.resize(n);
      if (api.rtcCode(prog, code.data()) != 0) code.clear();
    }
    api.rtcDestroy(&prog);
    if (code.empty()) throw std::runtime_error("hipRTC: compiling the kernels failed: " + log.substr(std::min(log.find("error:"), log.size()), 700));
    return code;
  }
};

// A graph with its weights on the GPU, GPU buffers for every runtime input, and pinned host staging buffers.
class Engine {
 public:
  std::string name;
  double total_ms = 0;
  std::vector<size_t> in_elems;
  size_t out_elems = 0;

  Engine(Context& cx, const Graph& g, const std::string& nm) : name(nm), cx_(cx), a_(cx.api) {
    const double t0 = hiprt::wall_ms();
    for (const auto& in : g.inputs)
      if (!in.owned && !in.fixed) in_elems.push_back(in.n());
    out_elems = g.outs.at(0).n();
    build(g);
    total_ms = hiprt::wall_ms() - t0;
  }
  ~Engine() {
    for (const auto& t : times_)
      std::fprintf(stderr, "[rocm profile] %-7s %-12s %4zu launches/run %8.3f ms/run\n", name.c_str(), t.first.c_str(), size_t(t.second.first) / runs_, t.second.second / double(runs_));
    release();
  }
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  std::string trace() const {
    char b[200];
    std::snprintf(b, sizeof b, "%.0f ms | %zu launches | weights %.0f MB, tensors %.1f MB", total_ms, cmds_.size(), double(weight_bytes_) * 1e-6,
                  double(arena_bytes_) * 1e-6);
    return b;
  }
  // make input i read from another GPU buffer (e.g. the output of another engine)
  void bind_input(int i, void* dev) { bound_[size_t(i)] = static_cast<float*>(dev); }
  void* out_dev() { return out_dev_; }
  float* out_host() { return out_host_; }
  // all of the following are queued on the stream; Context::sync() waits for them
  void upload(int i, const float* p) {
    const size_t k = size_t(i), n = in_elems[k] * 4;
    std::memcpy(in_host_[k], p, n);
    ok(a_.hipMemcpyAsync(in_dev_[k], in_host_[k], n, hiprt::COPY_TO_DEVICE, cx_.stream), "upload");
  }
  void enqueue() {
    if (profile_) return enqueue_timed();
    for (const Cmd& c : cmds_) launch(c);
  }
  void download(size_t off = 0, size_t n = size_t(-1)) {  // into out_host()
    if (n == size_t(-1)) n = out_elems - off;
    ok(a_.hipMemcpyAsync(out_host_ + off, out_dev_ + off, n * 4, hiprt::COPY_TO_HOST, cx_.stream), "download");
  }
  // copy of a part of the output into an input (state feedback), queued after the run
  void feedback(int input, size_t out_off, size_t n) {
    ok(a_.hipMemcpyAsync(in_dev_[size_t(input)], out_dev_ + out_off, n * 4, hiprt::COPY_ON_DEVICE, cx_.stream), "feedback");
  }
  void zero_input(int i) { ok(a_.hipMemsetAsync(in_dev_[size_t(i)], 0, in_elems[size_t(i)] * 4, cx_.stream), "memset"); }

 private:
  // where a tensor is: in the weights, in the arena, or (WEIGHT / ARENA excluded) runtime input number `in`
  struct Loc {
    enum Kind { NONE, WEIGHT, ARENA, INPUT } kind = NONE;
    size_t off = 0;  // elements
    int in = 0;
  };
  struct Cmd {
    const char* what;
    void* fn = nullptr;
    unsigned gx = 1, gy = 1, gz = 1, group = 256;  // groups, work-items per group
    Args p{};
    Loc a, b, c, y;
  };
  Context& cx_;
  const Api& a_;
  std::vector<Cmd> cmds_;
  std::vector<float*> in_dev_, in_host_, bound_;
  float *weights_ = nullptr, *arena_ = nullptr, *out_dev_ = nullptr, *out_host_ = nullptr;
  size_t weight_bytes_ = 0, arena_bytes_ = 0;
  const bool profile_ = std::getenv("RVCN_ROCM_PROFILE") != nullptr;
  std::map<std::string, std::pair<int, double>> times_;
  size_t runs_ = 0;

  void ok(int e, const char* what) const { a_.ok(e, what); }
  float* at(const Loc& l) const {
    switch (l.kind) {
      case Loc::WEIGHT: return weights_ + l.off;
      case Loc::ARENA: return arena_ + l.off;
      case Loc::INPUT: return bound_[size_t(l.in)] + l.off;
      default: return nullptr;
    }
  }
  void launch(const Cmd& c) {
    Args p = c.p;
    p.a = at(c.a);
    p.b = at(c.b);
    p.c = at(c.c);
    p.y = at(c.y);
    void* params[] = {&p};
    ok(a_.hipModuleLaunchKernel(c.fn, c.gx, c.gy, c.gz, c.group, 1, 1, 0, cx_.stream, params, nullptr), c.what);
  }
  // RVCN_ROCM_PROFILE: time per kind of launch, printed at the end.  Each launch is waited for, so the sum is more than a
  // normal run takes.
  void enqueue_timed() {
    ++runs_;
    cx_.sync();
    for (const Cmd& c : cmds_) {
      const double t0 = hiprt::wall_ms();
      launch(c);
      cx_.sync();
      auto& e = times_[c.what];
      ++e.first;
      e.second += hiprt::wall_ms() - t0;
    }
  }
  void release() {
    if (cx_.stream) a_.hipStreamSynchronize(cx_.stream);
    for (float* p : in_dev_)
      if (p) a_.hipFree(p);
    for (float* p : in_host_)
      if (p) a_.hipHostFree(p);
    if (weights_) a_.hipFree(weights_);
    if (arena_) a_.hipFree(arena_);
    if (out_host_) a_.hipHostFree(out_host_);
    in_dev_.clear();
    in_host_.clear();
    weights_ = arena_ = out_dev_ = out_host_ = nullptr;
  }

  // ---------------------------------------------------------------- building
  // Places tensors in one GPU buffer; the space of a tensor is used again once nothing reads it any more.  The launches
  // of an engine run in order on one stream, so "later in the list" is all that is needed.
  struct Arena {
    std::map<size_t, size_t> free;  // offset -> size, merged
    size_t end = 0;
    static size_t round(size_t n) { return (n + 63) & ~size_t(63); }
    size_t take(size_t n) {
      n = round(n + 3);
      auto best = free.end();
      for (auto it = free.begin(); it != free.end(); ++it)
        if (it->second >= n && (best == free.end() || it->second < best->second)) best = it;
      if (best != free.end()) {
        const size_t off = best->first, left = best->second - n;
        free.erase(best);
        if (left) free[off + n] = left;
        return off;
      }
      size_t off = end;
      if (!free.empty()) {  // grow the last hole
        auto last = std::prev(free.end());
        if (last->first + last->second == end) {
          off = last->first;
          free.erase(last);
        }
      }
      end = off + n;
      return off;
    }
    void give(size_t off, size_t n) {
      n = round(n + 3);
      auto it = free.emplace(off, n).first;
      auto nx = std::next(it);
      if (nx != free.end() && off + n == nx->first) {
        it->second += nx->second;
        free.erase(nx);
      }
      if (it != free.begin()) {
        auto pv = std::prev(it);
        if (pv->first + pv->second == it->first) {
          pv->second += it->second;
          free.erase(it);
        }
      }
    }
  };
  struct Builder {
    Engine& e;
    const Graph& g;
    Arena arena;
    std::vector<Loc> in_loc, node_loc;
    std::vector<int> root, last;                       // node whose storage a node uses; last node that reads the storage
    std::vector<std::pair<size_t, size_t>> temporary;  // of the node being emitted

    static size_t count(const Node& n) { return size_t(n.osz[0]) * n.osz[1] * n.osz[2] * n.osz[3]; }
    // a slice that is one contiguous piece needs no copy
    static bool is_alias(const Node& n) {
      if (n.op != Op::Slice || n.in[0].has_st) return false;
      for (u32 d = 0; d < n.axis; ++d)
        if (n.osz[d] != 1) return false;
      return true;
    }
    Builder(Engine& en, const Graph& gr) : e(en), g(gr) {
      const int N = int(g.nodes.size());
      in_loc.resize(g.inputs.size());
      node_loc.resize(size_t(N));
      root.resize(size_t(N));
      last.assign(size_t(N), -1);
      int r = 0;
      for (size_t i = 0; i < g.inputs.size(); ++i) {
        if (g.inputs[i].owned || g.inputs[i].fixed) in_loc[i] = {Loc::WEIGHT, g.inputs[i].offset, 0};
        else in_loc[i] = {Loc::INPUT, 0, r++};
      }
      for (int i = 0; i < N; ++i) {
        const Node& n = g.nodes[size_t(i)];
        const X& s = n.in[0];
        root[size_t(i)] = is_alias(n) ? (s.node >= 0 ? root[size_t(s.node)] : -1) : i;
        for (int k = 0; k < n.nin; ++k)
          if (n.in[k].valid && n.in[k].node >= 0 && root[size_t(n.in[k].node)] >= 0) last[size_t(root[size_t(n.in[k].node)])] = i;
      }
      const int out = g.outs.at(0).node;
      if (g.outs.size() != 1 || root[size_t(out)] < 0) throw std::runtime_error("rocm: exactly one computed graph output expected");
      last[size_t(root[size_t(out)])] = N;  // stays until the next run
      for (int i = 0; i < N; ++i) {
        const Node& n = g.nodes[size_t(i)];
        if (is_alias(n)) {
          size_t inner = 1;
          for (u32 d = n.axis + 1; d < 4; ++d) inner *= n.osz[d];
          node_loc[size_t(i)] = loc(n.in[0]);
          node_loc[size_t(i)].off += n.offset * inner;
        } else {
          node_loc[size_t(i)] = {Loc::ARENA, arena.take(count(n)), 0};
          emit(n, node_loc[size_t(i)]);
          for (const auto& t : temporary) arena.give(t.first, t.second);
          temporary.clear();
        }
        // storage that was read here for the last time, or is never read
        for (int k = 0; k < n.nin; ++k)
          if (n.in[k].valid && n.in[k].node >= 0) drop(root[size_t(n.in[k].node)], i);
        if (root[size_t(i)] == i && last[size_t(i)] < 0) drop(i, -1);
      }
    }
    void drop(int r, int i) {
      if (r < 0 || last[size_t(r)] != i) return;
      last[size_t(r)] = -2;  // once
      arena.give(node_loc[size_t(r)].off, count(g.nodes[size_t(r)]));
    }
    Loc loc(const X& x) const { return x.node < 0 ? in_loc[size_t(x.index)] : node_loc[size_t(x.node)]; }
    Loc temp(size_t n) {
      const size_t off = arena.take(n);
      temporary.emplace_back(off, n);
      return {Loc::ARENA, off, 0};
    }
    Cmd& add(const char* what, void* fn, size_t items, const Loc& y) {
      if (items > size_t(1) << 31) throw std::runtime_error("rocm: tensor too large");
      Cmd c;
      c.what = what;
      c.fn = fn;
      c.gx = unsigned((items + 255) / 256);
      c.y = y;
      e.cmds_.push_back(c);
      return e.cmds_.back();
    }
    void elementwise(const char* what, int op, const X& a, const X* b, const Loc& y, float f0 = 0.f, float f1 = 0.f) {
      Cmd& c = add(what, e.cx_.ew, a.n(), y);
      c.a = loc(a);
      if (b) c.b = loc(*b);
      c.p.f[0] = f0;
      c.p.f[1] = f1;
      c.p.i[0] = op;
      auto strides = [&](const X& x, int at) {
        const u32 st[4] = {x.sz[1] * x.sz[2] * x.sz[3], x.sz[2] * x.sz[3], x.sz[3], 1};
        for (int d = 0; d < 4; ++d) c.p.i[at + d] = int(x.has_st ? x.st[d] : st[d]);
      };
      for (int d = 0; d < 4; ++d) c.p.i[1 + d] = int(a.sz[d]);
      strides(a, 5);
      if (b) strides(*b, 9);
      c.p.i[13] = int(a.n());
      c.p.i[14] = !a.has_st && (!b || !b->has_st);
    }
    // where the tensor is in plain row-major order (a strided view is copied)
    Loc dense(const X& x) {
      if (!x.has_st) return loc(x);
      const Loc t = temp(x.n());
      elementwise("copy", EW_SCALE, x, nullptr, t, 1.f, 0.f);
      return t;
    }
    // y[batch][M][N] = act(alpha * op(a) * op(b) + bias), row-major.  bias_mode: 1 one value per row, 2 one per element
    void product(const char* what, const Loc& a, bool ta, int lda, int64_t sa, const Loc& b, bool tb, int ldb, int64_t sb, const Loc& y, int M, int N, int K, int batch,
                 float alpha, const Loc* bias = nullptr, int bias_mode = 0, Act act = Act::None, float slope = 0.f) {
      Cmd& c = add(what, e.cx_.gemm, 1, y);
      const unsigned tm = unsigned(M + 3) / 4, tn = unsigned(N + 3) / 4;  // tiles
      // work-items per tile (kernels.hpp): enough of them in all to keep the GPU busy, but not more, as splitting costs a
      // second pass; the value was found by trying on a Radeon RX 7900 XTX (8192: +5 %, 131072: +30 % time per chunk)
      const size_t want = 32768;
      unsigned S = 1, tx = 1, ty = 1;
      while (S < 64 && size_t(S) * tm * tn * unsigned(batch) < want && unsigned(K) >= S * 2 * 16) S *= 2;
      while (S * tx * ty < 256 && (tx < tn || ty < tm)) {
        if (tx < tn && (tx <= ty || ty >= tm)) tx *= 2;
        else ty *= 2;
      }
      c.group = S * tx * ty;
      c.gx = (tn + tx - 1) / tx;
      c.gy = (tm + ty - 1) / ty;
      c.gz = unsigned(batch);
      c.a = a;
      c.b = b;
      if (bias) c.c = *bias;
      const int v[15] = {M, N, K, ta, lda, int(sa), tb, ldb, int(sb), bias ? bias_mode : 0, int(act), int(S), int(tx), int(ty),
                         ((K + int(S) - 1) / int(S) + 3) & ~3};
      std::copy(v, v + 15, c.p.i);
      c.p.f[0] = alpha;
      c.p.f[1] = slope;
    }
    void conv(const Node& n, const Loc& y) {
      const X &x = n.in[0], &w = n.in[1];
      if (x.sz[0] != 1) throw std::runtime_error("rocm: convolution: batch must be 1");
      const int I = int(x.sz[1]), Hi = int(x.sz[2]), Ti = int(x.sz[3]), O = int(n.osz[1]), Ho = int(n.osz[2]), To = int(n.osz[3]);
      const int KH = int(w.sz[2]), K = int(w.sz[3]), G = int(n.groups), KK = KH * K;
      const Loc xl = dense(x), wl = dense(w);
      const bool has_b = n.nin == 3 && n.in[2].valid;
      const Loc bl = has_b ? dense(n.in[2]) : Loc{};
      const int geo[12] = {n.transposed ? O : I, Hi, Ti, KH, K, Ho, To, int(n.stride_h), int(n.stride), int(n.dil), int(n.pad_t), int(n.pad_l)};
      if (!n.transposed) {
        const int L = Ho * To, rows = I / G * KK;
        Loc m = xl;
        if (KK != 1 || n.stride != 1 || n.stride_h != 1 || n.pad_t + n.pad_b + n.pad_l + n.pad_r) {
          m = temp(size_t(I) * size_t(KK) * size_t(L));
          const bool wide = L >= 128;
          Cmd& c = add("unfold", e.cx_.unfold, wide ? size_t(L) : size_t(I) * size_t(KK) * size_t(L), m);
          if (wide) c.gy = unsigned(I * KK);
          c.a = xl;
          for (int j = 0; j < 12; ++j) c.p.i[j] = geo[j];
          c.p.i[12] = wide;
        }
        product("gemm(conv)", wl, false, rows, int64_t(O / G) * rows, m, false, L, int64_t(rows) * L, y, O / G, L, rows, G, 1.f, has_b ? &bl : nullptr, 1, n.act, n.alpha);
        return;
      }
      // w: [I, O / G, KH, K]; products [O / G * KK][Hi * Ti] per group, then summed where they overlap
      const int L = Hi * Ti, rows = O / G * KK;
      const Loc m = temp(size_t(O) * size_t(KK) * size_t(L));
      product("gemm(conv)", wl, true, rows, int64_t(I / G) * rows, xl, false, L, int64_t(I / G) * L, m, rows, L, I / G, G, 1.f);
      Cmd& c = add("fold", e.cx_.fold, size_t(O) * size_t(Ho) * size_t(To), y);
      c.a = m;
      c.b = bl;
      for (int j = 0; j < 12; ++j) c.p.i[j] = geo[j];
      c.p.i[12] = int(n.act);
      c.p.i[13] = has_b;
      c.p.f[0] = n.alpha;
    }
    void emit(const Node& n, const Loc& y) {
      const X& x = n.in[0];
      auto un = [&](int op, float f0 = 0.f, float f1 = 0.f) { elementwise("elementwise", op, x, nullptr, y, f0, f1); };
      auto bin = [&](int op) { elementwise("elementwise", op, x, &n.in[1], y); };
      const size_t N = count(n);
      switch (n.op) {
        case Op::Conv: return conv(n, y);
        case Op::Add: return bin(EW_ADD);
        case Op::Sub: return bin(EW_SUB);
        case Op::Mul: return bin(EW_MUL);
        case Op::Div: return bin(EW_DIV);
        case Op::Scale: return un(EW_SCALE, n.s, n.bias);
        case Op::Exp: return un(EW_EXP);
        case Op::LRelu: return un(EW_LRELU, n.alpha);
        case Op::Gelu: return un(EW_GELU);
        case Op::Abs: return un(EW_ABS);
        case Op::Sign: return un(EW_SIGN);
        case Op::Log: return un(EW_LOG);
        case Op::Floor: return un(EW_FLOOR);
        case Op::Sin: return un(EW_SIN);
        case Op::Round: return un(EW_ROUND);
        case Op::Clip: return un(EW_CLIP, n.s, n.bias);
        case Op::Gemm: {
          const X& b = n.in[1];
          const Loc al = dense(x), bl = dense(b), cl = n.nin == 3 ? dense(n.in[2]) : Loc{};
          product("gemm", al, n.ta, int(x.sz[3]), int64_t(x.sz[2]) * x.sz[3], bl, n.tb, int(b.sz[3]), int64_t(b.sz[2]) * b.sz[3], y, int(n.osz[2]), int(n.osz[3]),
                  int(n.ta ? x.sz[2] : x.sz[3]), int(n.osz[0] * n.osz[1]), n.alpha, n.nin == 3 ? &cl : nullptr, 2, n.act);
          return;
        }
        case Op::ReduceMax: case Op::ReduceSum: {
          const Loc a = dense(x);
          Cmd& c = add("reduce", e.cx_.reduce, N, y);
          c.a = a;
          c.p.i[0] = int(N);
          c.p.i[1] = int(x.sz[3]);
          c.p.i[2] = n.op == Op::ReduceMax;
          return;
        }
        case Op::Slice: case Op::Pad: case Op::Join: {
          const u32 axis = n.op == Op::Pad ? 3 : n.axis;
          int rows = 1, inner = 1;
          for (u32 d = 0; d < axis; ++d) rows *= int(n.osz[d]);
          for (u32 d = axis + 1; d < 4; ++d) inner *= int(n.osz[d]);
          const Loc a = dense(x), b = n.op == Op::Join ? dense(n.in[1]) : Loc{};
          Cmd& c = add(n.op == Op::Join ? "join" : "window", n.op == Op::Join ? e.cx_.join : e.cx_.window, N, y);
          c.a = a;
          c.b = b;
          c.p.i[0] = rows;
          c.p.i[1] = int(x.sz[axis]) * inner;
          c.p.i[2] = n.op == Op::Join ? int(n.in[1].sz[axis]) * inner : n.op == Op::Slice ? int(n.offset) * inner : -int(n.before);
          c.p.i[3] = int(n.osz[axis]) * inner;
          return;
        }
        case Op::Norm: {
          if (n.osz[0] != 1 || (n.axis != 1 && n.axis != 3)) throw std::runtime_error("rocm: norm: unsupported");
          const Loc a = dense(x), ga = dense(n.in[1]), be = dense(n.in[2]);
          const int C = int(n.osz[1]), H = int(n.osz[2]), W = int(n.osz[3]);
          const bool ch = n.axis == 1;
          Cmd& c = add("norm", e.cx_.norm, size_t(ch ? H * W : C * H) * 256, y);
          c.a = a; c.b = ga; c.c = be;
          c.p.i[0] = ch ? C : W;
          c.p.i[1] = ch ? H * W : 1;
          c.p.i[2] = ch ? 1 : W;
          c.p.i[3] = ch;
          c.p.i[4] = H;
          c.p.f[0] = n.eps;
          return;
        }
        case Op::Gru: {
          const int T = int(x.sz[1]), I = int(x.sz[3]), H = int(n.osz[3]);
          if (H > 512) throw std::runtime_error("rocm: GRU: unsupported size");
          const Loc a = dense(x), w = dense(n.in[1]), r = dense(n.in[2]), b = dense(n.in[3]), m = temp(size_t(T) * 6 * size_t(H));
          product("gemm(gru)", a, false, I, 0, w, true, I, 0, m, T, 6 * H, I, 1, 1.f);
          Cmd& c = add("gru", e.cx_.gru, 2 * 256, y);
          c.a = m; c.b = r; c.c = b;
          c.p.i[0] = T;
          c.p.i[1] = H;
          return;
        }
      }
      throw std::runtime_error("rocm: unknown operator");
    }
  };

  void build(const Graph& g) {
    cx_.use();
    try {
      const Builder b(*this, g);
      auto gpu = [&](float*& p, size_t n) { ok(a_.hipMalloc(reinterpret_cast<void**>(&p), (n + 4) * 4), "hipMalloc"); };
      auto host = [&](float*& p, size_t n) { ok(a_.hipHostMalloc(reinterpret_cast<void**>(&p), n * 4, 0), "hipHostMalloc"); };
      weight_bytes_ = g.cdata.size() * 4;
      arena_bytes_ = b.arena.end * 4;
      gpu(weights_, g.cdata.size());
      gpu(arena_, b.arena.end);
      if (weight_bytes_) ok(a_.hipMemcpyAsync(weights_, g.cdata.data(), weight_bytes_, hiprt::COPY_TO_DEVICE, cx_.stream), "copying the weights");
      out_dev_ = arena_ + b.node_loc[size_t(g.outs[0].node)].off;
      host(out_host_, out_elems);
      in_dev_.resize(in_elems.size(), nullptr);
      in_host_.resize(in_elems.size(), nullptr);
      for (size_t i = 0; i < in_elems.size(); ++i) {
        gpu(in_dev_[i], in_elems[i]);
        host(in_host_[i], in_elems[i]);
        zero_input(int(i));
      }
      bound_ = in_dev_;
      cx_.sync();  // the graph may go away now
    } catch (...) {
      release();
      throw;
    }
  }
};

}  // namespace rvcn::rocm
