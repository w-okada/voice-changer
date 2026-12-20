// rvc-native: TensorRT backend for the tensor-graph IR (dml/ir.hpp).  Linux + NVIDIA GPU.
// The graph is the same one the DirectML backend consumes (hubert_dml.hpp, rmvpe_dml.hpp, f0_dml.hpp, synth_dml.hpp):
// here every IR node is added to a nvinfer1::INetworkDefinition layer by layer (no ONNX), the builder produces an
// engine, and an execution context runs it on a CUDA stream.
// Written against the headers of TensorRT-RTX 1.7.1 (NvInfer.h / NvInferRuntime.h): networks are always strongly
// typed there, so precision is chosen per IR node (fp32 / fp16 constants and Cast layers), not by builder flags.
// Clean-room.
#pragma once
#include <system_error>
#include <filesystem>
#include <atomic>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "../dml/ir.hpp"

namespace rvcn::trt {

namespace nv = nvinfer1;
using dml::Act;
using dml::Graph;
using dml::Node;
using dml::Op;
using dml::u32;
using dml::X;

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cu(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what + ": " + cudaGetErrorString(e));
}

struct Logger : nv::ILogger {
  int verbose = 0;  // 0: errors and warnings, 1: + info, 2: + verbose
  std::string last_error;
  long warnings = 0;
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kERROR) {
      last_error = msg;
      std::fprintf(stderr, "[trt error] %s\n", msg);
    } else if (s == Severity::kWARNING) {
      ++warnings;
      if (verbose >= 0) std::fprintf(stderr, "[trt warning] %s\n", msg);
    } else if ((s == Severity::kINFO && verbose >= 1) || verbose >= 2) {
      std::fprintf(stderr, "[trt] %s\n", msg);
    }
  }
};

// One CUDA stream, one runtime, shared by the engines of a pipeline.
struct Context {
  Logger log;
  cudaStream_t stream = nullptr;
  std::unique_ptr<nv::IRuntime> runtime;
  // device >= 0: CUDA device index for the calling thread (cudaSetDevice); < 0: the current / default device
  explicit Context(bool blocking_sync = false, int verbose = 0, int device = -1) {
    log.verbose = verbose;
    if (device >= 0) cu(cudaSetDevice(device), "cudaSetDevice");
    if (blocking_sync) cu(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync), "cudaSetDeviceFlags");
    cu(cudaStreamCreate(&stream), "cudaStreamCreate");
    runtime.reset(nv::createInferRuntime(log));
    if (!runtime) throw std::runtime_error("createInferRuntime failed");
  }
  ~Context() {
    runtime.reset();
    if (stream) cudaStreamDestroy(stream);
  }
  void sync() { cu(cudaStreamSynchronize(stream), "cudaStreamSynchronize"); }
  static void mem_mib(double* used, double* total) {
    size_t f = 0, t = 0;
    cu(cudaMemGetInfo(&f, &t), "cudaMemGetInfo");
    *used = double(t - f) / 1048576.0;
    *total = double(t) / 1048576.0;
  }
};

struct Options {
  bool fp16 = false;               // every node in half precision (inputs / outputs stay fp32)
  std::vector<uint8_t> half_node;  // per-node override (size == nodes.size()); empty: use fp16 for all
  // TF32 (reduced-precision fp32 convolutions / matrix products on Ampere and later).  TensorRT-RTX decides this from
  // the environment variable NVIDIA_TF32_OVERRIDE (0 = off); clearing BuilderFlag::kTF32 alone has no effect in
  // 1.7.1, and a plan is tied to the value the variable had when it was built.  set_tf32() sets both.
  bool tf32 = false;
  bool cuda_graph = false;         // CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE
  bool gru_unroll = false;         // GRU as T unrolled steps instead of an ILoop
  bool native_norm = false;        // Norm as INormalizationLayer instead of reduce / elementwise layers
  int opt_level = -1;              // setBuilderOptimizationLevel when >= 0
  std::string cache_dir;           // plan + runtime cache files; empty: no caching
};

// Call before the first TensorRT / CUDA call of the process.
inline void set_tf32(bool on) {
  if (on) unsetenv("NVIDIA_TF32_OVERRIDE");
  else setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
}

// IR -> INetworkDefinition
class NetBuilder {
 public:
  NetBuilder(nv::INetworkDefinition& net, const Graph& g, const Options& o) : net_(net), g_(g), o_(o) {
    val_.assign(g.nodes.size(), nullptr);
    in_.assign(g.inputs.size(), nullptr);
    half_.assign(g.nodes.size(), o.fp16 ? 1 : 0);
    if (!o.half_node.empty()) {
      if (o.half_node.size() != g.nodes.size()) throw std::runtime_error("trt: half_node size mismatch");
      half_ = o.half_node;
    }
    size_t r = 0;
    for (size_t i = 0; i < g.inputs.size(); ++i) {
      const auto& in = g.inputs[i];
      if (in.owned || in.fixed) continue;
      const std::string name = "in" + std::to_string(r++);
      in_[i] = net.addInput(name.c_str(), nv::DataType::kFLOAT, dims4(in.sz));
      if (!in_[i]) throw std::runtime_error("trt: addInput failed");
      input_elems.push_back(in.n());
    }
    for (size_t i = 0; i < g.nodes.size(); ++i) {
      cur_ = int(i);
      val_[i] = emit(g.nodes[i], half_[i] ? nv::DataType::kHALF : nv::DataType::kFLOAT);
      if (!val_[i]) throw std::runtime_error("trt: node " + std::to_string(i) + " produced no tensor");
      const nv::Dims d = val_[i]->getDimensions();
      for (int k = 0; k < 4; ++k)
        if (d.nbDims != 4 || d.d[k] != int64_t(g.nodes[i].osz[k]))
          throw std::runtime_error("trt: node " + std::to_string(i) + " (op " + std::to_string(int(g.nodes[i].op)) +
                                   "): output shape differs from the IR");
    }
    if (g.outs.size() != 1) throw std::runtime_error("trt: exactly one graph output expected");
    nv::ITensor* out = tensor(g.outs[0], nv::DataType::kFLOAT);
    out = chk(net.addIdentity(*out), "identity")->getOutput(0);
    out->setName("out");
    net.markOutput(*out);
    output_elems = g.outs[0].n();
  }
  std::vector<size_t> input_elems;
  size_t output_elems = 0;
  int n_gather_views = 0, n_loops = 0;

 private:
  nv::INetworkDefinition& net_;
  const Graph& g_;
  const Options& o_;
  std::vector<nv::ITensor*> val_, in_;
  std::vector<uint8_t> half_;
  std::vector<std::unique_ptr<std::vector<uint8_t>>> store_;  // weight storage, alive until the engine is built
  int cur_ = -1;

  template <class L>
  L* chk(L* l, const char* what) {
    if (!l) throw std::runtime_error(std::string("trt: failed to add layer (") + what + ") at node " + std::to_string(cur_));
    return l;
  }
  static nv::Dims dims4(const u32* sz) {
    nv::Dims d{};
    d.nbDims = 4;
    for (int i = 0; i < 4; ++i) d.d[i] = sz[i];
    return d;
  }
  static nv::Dims dimsn(std::initializer_list<int64_t> v) {
    nv::Dims d{};
    d.nbDims = int32_t(v.size());
    int i = 0;
    for (int64_t x : v) d.d[i++] = x;
    return d;
  }
  nv::Weights weights(const float* p, size_t n, nv::DataType t) {
    auto buf = std::make_unique<std::vector<uint8_t>>(n * (t == nv::DataType::kHALF ? 2 : 4));
    if (t == nv::DataType::kHALF) {
      uint16_t* h = reinterpret_cast<uint16_t*>(buf->data());
      for (size_t i = 0; i < n; ++i) h[i] = _cvtss_sh(p[i], 0);
    } else {
      std::memcpy(buf->data(), p, n * 4);
    }
    nv::Weights w{t, buf->data(), int64_t(n)};
    store_.push_back(std::move(buf));
    return w;
  }
  nv::ITensor* constant(const float* p, nv::Dims d, nv::DataType t) {
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i) n *= size_t(d.d[i]);
    return chk(net_.addConstant(d, weights(p, n, t)), "constant")->getOutput(0);
  }
  nv::ITensor* scalar(float v, nv::DataType t) { return constant(&v, dimsn({1, 1, 1, 1}), t); }
  nv::ITensor* const_i32(const std::vector<int32_t>& v, nv::Dims d) {
    auto buf = std::make_unique<std::vector<uint8_t>>(v.size() * 4);
    std::memcpy(buf->data(), v.data(), v.size() * 4);
    nv::Weights w{nv::DataType::kINT32, buf->data(), int64_t(v.size())};
    store_.push_back(std::move(buf));
    return chk(net_.addConstant(d, w), "int constant")->getOutput(0);
  }
  bool is_const(const X& x) const { return x.node < 0 && (g_.inputs[x.index].owned || g_.inputs[x.index].fixed); }
  // dense fp32 copy of a constant tensor reference (applies strides)
  std::vector<float> const_dense(const X& x) const {
    if (!is_const(x)) throw std::runtime_error("trt: a constant tensor is required at node " + std::to_string(cur_));
    const auto& in = g_.inputs[x.index];
    const float* b = g_.cdata.data() + in.offset;
    std::vector<float> d(x.n());
    if (!x.has_st) {
      if (in.n() != x.n()) throw std::runtime_error("trt: constant size mismatch");
      std::memcpy(d.data(), b, d.size() * 4);
      return d;
    }
    size_t k = 0;
    for (u32 a = 0; a < x.sz[0]; ++a)
      for (u32 c = 0; c < x.sz[1]; ++c)
        for (u32 h = 0; h < x.sz[2]; ++h)
          for (u32 w = 0; w < x.sz[3]; ++w)
            d[k++] = b[size_t(a) * x.st[0] + size_t(c) * x.st[1] + size_t(h) * x.st[2] + size_t(w) * x.st[3]];
    return d;
  }
  nv::Weights const_weights(const X& x, nv::DataType t) {
    const std::vector<float> d = const_dense(x);
    return weights(d.data(), d.size(), t);
  }
  nv::ITensor* cast(nv::ITensor* t, nv::DataType want) {
    if (t->getType() == want) return t;
    return chk(net_.addCast(*t, want), "cast")->getOutput(0);
  }
  nv::ITensor* reshape(nv::ITensor* t, nv::Dims d) {
    auto* l = chk(net_.addShuffle(*t), "shuffle");
    l->setReshapeDimensions(d);
    return l->getOutput(0);
  }
  // Tensor for an IR reference, in data type `want`.  Applies reshapes and strided views.
  // lazy_bc: dimensions repeated with stride 0 may be left with size 1 (the consumer broadcasts).
  nv::ITensor* tensor(const X& x, nv::DataType want, bool lazy_bc = false) {
    if (is_const(x)) {
      const std::vector<float> d = const_dense(x);
      return constant(d.data(), dims4(x.sz), want);
    }
    nv::ITensor* b = x.node < 0 ? in_[x.index] : val_[size_t(x.node)];
    if (!b) throw std::runtime_error("trt: use of an undefined tensor");
    const nv::Dims bd = b->getDimensions();
    size_t N = 1;
    for (int i = 0; i < bd.nbDims; ++i) N *= size_t(bd.d[i]);
    if (!x.has_st) {
      bool same = bd.nbDims == 4;
      for (int i = 0; same && i < 4; ++i) same = bd.d[i] == int64_t(x.sz[i]);
      if (N != x.n()) throw std::runtime_error("trt: reshape element count mismatch");
      return cast(same ? b : reshape(b, dims4(x.sz)), want);
    }
    // strided view: dimensions with a non-zero stride must enumerate the buffer contiguously in some order
    int order[4], k = 0;
    for (int d = 0; d < 4; ++d)
      if (x.sz[d] > 1 && x.st[d] != 0) order[k++] = d;
    std::sort(order, order + k, [&](int a, int c) { return x.st[a] > x.st[c]; });
    size_t expect = 1;
    bool ok = true;
    for (int i = k - 1; i >= 0; --i) {
      ok = ok && x.st[order[i]] == expect;
      expect *= x.sz[order[i]];
    }
    ok = ok && expect == N;
    if (!ok) {  // general case: gather from the flattened buffer
      ++n_gather_views;
      std::vector<int32_t> idx(x.n());
      size_t q = 0;
      for (u32 a = 0; a < x.sz[0]; ++a)
        for (u32 c = 0; c < x.sz[1]; ++c)
          for (u32 h = 0; h < x.sz[2]; ++h)
            for (u32 w = 0; w < x.sz[3]; ++w)
              idx[q++] = int32_t(size_t(a) * x.st[0] + size_t(c) * x.st[1] + size_t(h) * x.st[2] + size_t(w) * x.st[3]);
      nv::ITensor* flat = reshape(b, dimsn({int64_t(N)}));
      return cast(chk(net_.addGather(*flat, *const_i32(idx, dims4(x.sz)), 0), "gather")->getOutput(0), want);
    }
    // reshape to [1.., n(order[0]), .., n(order[k-1])], then move source axis 4-k+i to output axis order[i]
    nv::Dims rd{};
    rd.nbDims = 4;
    for (int i = 0; i < 4; ++i) rd.d[i] = 1;
    for (int i = 0; i < k; ++i) rd.d[4 - k + i] = x.sz[order[i]];
    nv::Permutation perm{};
    bool used_out[4] = {false, false, false, false};
    for (int i = 0; i < k; ++i) {
      perm.order[order[i]] = 4 - k + i;
      used_out[order[i]] = true;
    }
    int free_src = 0;
    bool ident = true;
    for (int d = 0; d < 4; ++d) {
      if (!used_out[d]) perm.order[d] = free_src++;
      ident = ident && perm.order[d] == d;
    }
    auto* sh = chk(net_.addShuffle(*b), "view shuffle");
    sh->setReshapeDimensions(rd);
    if (!ident) sh->setSecondTranspose(perm);
    nv::ITensor* t = sh->getOutput(0);
    if (!lazy_bc)
      for (int d = 0; d < 4; ++d)
        if (x.sz[d] > 1 && x.st[d] == 0) {
          std::vector<int32_t> zeros(x.sz[d], 0);
          t = chk(net_.addGather(*t, *const_i32(zeros, dimsn({int64_t(x.sz[d])})), d), "repeat gather")->getOutput(0);
        }
    return cast(t, want);
  }
  nv::ITensor* activation(nv::ITensor* t, Act a, float alpha) {
    if (a == Act::None) return t;
    nv::ActivationType ty = a == Act::Tanh      ? nv::ActivationType::kTANH
                            : a == Act::Sigmoid ? nv::ActivationType::kSIGMOID
                            : a == Act::Relu || alpha == 0.f ? nv::ActivationType::kRELU
                                                             : nv::ActivationType::kLEAKY_RELU;
    auto* l = chk(net_.addActivation(*t, ty), "activation");
    if (ty == nv::ActivationType::kLEAKY_RELU) l->setAlpha(alpha);
    return l->getOutput(0);
  }
  nv::ITensor* ew(nv::ITensor* a, nv::ITensor* b, nv::ElementWiseOperation op) {
    return chk(net_.addElementWise(*a, *b, op), "elementwise")->getOutput(0);
  }
  nv::ITensor* unary(nv::ITensor* a, nv::UnaryOperation op) { return chk(net_.addUnary(*a, op), "unary")->getOutput(0); }
  nv::ITensor* slice(nv::ITensor* t, int axis, int64_t off, int64_t size) {
    nv::Dims d = t->getDimensions(), st = d, one = d;
    for (int i = 0; i < d.nbDims; ++i) {
      st.d[i] = 0;
      one.d[i] = 1;
    }
    st.d[axis] = off;
    d.d[axis] = size;
    return chk(net_.addSlice(*t, st, d, one), "slice")->getOutput(0);
  }
  nv::ITensor* matmul(nv::ITensor* a, bool ta, nv::ITensor* b, bool tb) {
    return chk(net_.addMatrixMultiply(*a, ta ? nv::MatrixOperation::kTRANSPOSE : nv::MatrixOperation::kNONE, *b,
                                      tb ? nv::MatrixOperation::kTRANSPOSE : nv::MatrixOperation::kNONE),
               "matmul")
        ->getOutput(0);
  }

  nv::ITensor* emit(const Node& n, nv::DataType ty) {
    using EW = nv::ElementWiseOperation;
    using UN = nv::UnaryOperation;
    switch (n.op) {
      case Op::Conv: {
        nv::ITensor* x = tensor(n.in[0], ty);
        const X& w = n.in[1];
        const nv::Weights kw = const_weights(w, ty);
        nv::Weights bw{ty, nullptr, 0};
        if (n.nin == 3 && n.in[2].valid) bw = const_weights(n.in[2], ty);
        const nv::Dims ks = dimsn({int64_t(w.sz[2]), int64_t(w.sz[3])});
        nv::ITensor* y;
        if (!n.transposed) {
          auto* l = chk(net_.addConvolutionNd(*x, int64_t(n.osz[1]), ks, kw, bw), "convolution");
          l->setStrideNd(dimsn({int64_t(n.stride_h), int64_t(n.stride)}));
          l->setDilationNd(dimsn({1, int64_t(n.dil)}));
          l->setPrePadding(dimsn({int64_t(n.pad_t), int64_t(n.pad_l)}));
          l->setPostPadding(dimsn({int64_t(n.pad_b), int64_t(n.pad_r)}));
          l->setNbGroups(int64_t(n.groups));
          y = l->getOutput(0);
        } else {
          auto* l = chk(net_.addDeconvolutionNd(*x, int64_t(n.osz[1]), ks, kw, bw), "deconvolution");
          l->setStrideNd(dimsn({int64_t(n.stride_h), int64_t(n.stride)}));
          if (n.dil != 1) l->setDilationNd(dimsn({1, int64_t(n.dil)}));
          l->setPrePadding(dimsn({int64_t(n.pad_t), int64_t(n.pad_l)}));
          l->setPostPadding(dimsn({int64_t(n.pad_b), int64_t(n.pad_r)}));
          l->setNbGroups(int64_t(n.groups));
          y = l->getOutput(0);
        }
        return activation(y, n.act, n.alpha);
      }
      case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: {
        nv::ITensor* a = tensor(n.in[0], ty, true);
        nv::ITensor* b = tensor(n.in[1], ty, true);
        return ew(a, b, n.op == Op::Add ? EW::kSUM : n.op == Op::Sub ? EW::kSUB : n.op == Op::Mul ? EW::kPROD : EW::kDIV);
      }
      case Op::Scale: {
        nv::ITensor* y = tensor(n.in[0], ty);
        if (n.s != 1.f) y = ew(y, scalar(n.s, ty), EW::kPROD);
        if (n.bias != 0.f) y = ew(y, scalar(n.bias, ty), EW::kSUM);
        if (n.s == 1.f && n.bias == 0.f && y == (n.in[0].node < 0 ? in_[n.in[0].index] : val_[size_t(n.in[0].node)]))
          y = chk(net_.addIdentity(*y), "identity")->getOutput(0);
        return y;
      }
      case Op::Exp: return unary(tensor(n.in[0], ty), UN::kEXP);
      case Op::Abs: return unary(tensor(n.in[0], ty), UN::kABS);
      case Op::Sign: return unary(tensor(n.in[0], ty), UN::kSIGN);
      case Op::Log: return unary(tensor(n.in[0], ty), UN::kLOG);
      case Op::Floor: return unary(tensor(n.in[0], ty), UN::kFLOOR);
      case Op::Sin: return unary(tensor(n.in[0], ty), UN::kSIN);
      case Op::Round: return unary(tensor(n.in[0], ty), UN::kROUND);
      case Op::Clip: {
        auto* l = chk(net_.addActivation(*tensor(n.in[0], ty), nv::ActivationType::kCLIP), "clip");
        l->setAlpha(n.s);
        l->setBeta(n.bias);
        return l->getOutput(0);
      }
      case Op::LRelu: return activation(tensor(n.in[0], ty), Act::LRelu, n.alpha);
      case Op::Gelu:
        return chk(net_.addActivation(*tensor(n.in[0], ty), nv::ActivationType::kGELU_ERF), "gelu")->getOutput(0);
      case Op::Gemm: {
        nv::ITensor* y = matmul(tensor(n.in[0], ty), n.ta, tensor(n.in[1], ty), n.tb);
        if (n.alpha != 1.f) y = ew(y, scalar(n.alpha, ty), EW::kPROD);
        if (n.nin == 3) y = ew(y, tensor(n.in[2], ty, true), EW::kSUM);
        return activation(y, n.act, 0.f);
      }
      case Op::ReduceMax: case Op::ReduceSum:
        return chk(net_.addReduce(*tensor(n.in[0], ty), n.op == Op::ReduceMax ? nv::ReduceOperation::kMAX : nv::ReduceOperation::kSUM,
                                  1u << 3, true),
                   "reduce")
            ->getOutput(0);
      case Op::Slice: return slice(tensor(n.in[0], ty), int(n.axis), n.offset, n.osz[n.axis]);
      case Op::Join: {
        nv::ITensor* ts[2] = {tensor(n.in[0], ty), tensor(n.in[1], ty)};
        auto* l = chk(net_.addConcatenation(ts, 2), "concatenation");
        l->setAxis(int32_t(n.axis));
        return l->getOutput(0);
      }
      case Op::Pad:
        return chk(net_.addPaddingNd(*tensor(n.in[0], ty), dimsn({0, int64_t(n.before)}), dimsn({0, int64_t(n.after)})), "padding")
            ->getOutput(0);
      case Op::Norm: {
        nv::ITensor* x = tensor(n.in[0], ty);
        const u32 C = n.osz[1];
        const std::vector<float> ga = const_dense(n.in[1]), be = const_dense(n.in[2]);
        if (ga.size() != C || be.size() != C) throw std::runtime_error("trt norm: gamma / beta must be [1, C, 1, 1]");
        const uint32_t axes = 1u << n.axis;
        if (o_.native_norm) {
          // INormalizationLayer wants scale / bias broadcastable to the input; statistics over `axes`
          auto* l = chk(net_.addNormalizationV2(*x, *constant(ga.data(), dimsn({1, int64_t(C), 1, 1}), ty),
                                                *constant(be.data(), dimsn({1, int64_t(C), 1, 1}), ty), axes),
                        "normalization");
          l->setEpsilon(n.eps);
          return l->getOutput(0);
        }
        nv::ITensor* m = chk(net_.addReduce(*x, nv::ReduceOperation::kAVG, axes, true), "mean")->getOutput(0);
        nv::ITensor* d = ew(x, m, EW::kSUB);
        nv::ITensor* v = chk(net_.addReduce(*ew(d, d, EW::kPROD), nv::ReduceOperation::kAVG, axes, true), "var")->getOutput(0);
        nv::ITensor* sd = unary(ew(v, scalar(n.eps, ty), EW::kSUM), UN::kSQRT);
        nv::ITensor* y = ew(d, sd, EW::kDIV);
        y = ew(y, constant(ga.data(), dimsn({1, int64_t(C), 1, 1}), ty), EW::kPROD);
        return ew(y, constant(be.data(), dimsn({1, int64_t(C), 1, 1}), ty), EW::kSUM);
      }
      case Op::Gru: return gru(n, ty);
    }
    throw std::runtime_error("trt: unsupported op");
  }

  // Bidirectional GRU (see ir.hpp).  The input projection of all time steps is one matrix product outside the
  // recurrence; the recurrence itself is an ILoop per direction (or T unrolled steps).
  nv::ITensor* gru(const Node& n, nv::DataType ty) {
    const int64_t T = n.in[0].sz[1], I = n.in[0].sz[3], H = n.osz[3];
    const std::vector<float> w = const_dense(n.in[1]), r = const_dense(n.in[2]), b = const_dense(n.in[3]);
    nv::ITensor* x = reshape(tensor(n.in[0], ty), dimsn({T, I}));
    nv::ITensor* dirs[2];
    for (int d = 0; d < 2; ++d) {
      const float* W = w.data() + size_t(d) * size_t(3 * H * I);
      const float* R = r.data() + size_t(d) * size_t(3 * H * H);
      const float* B = b.data() + size_t(d) * size_t(6 * H);
      // gi[T, 3H] = x * W^T + b_ih
      nv::ITensor* gi = ew(matmul(x, false, constant(W, dimsn({3 * H, I}), ty), true), constant(B, dimsn({1, 3 * H}), ty),
                           nv::ElementWiseOperation::kSUM);
      nv::ITensor* Rc = constant(R, dimsn({3 * H, H}), ty);
      nv::ITensor* bh = constant(B + 3 * H, dimsn({1, 3 * H}), ty);
      const std::vector<float> zeros(static_cast<size_t>(H), 0.f);
      nv::ITensor* h0 = constant(zeros.data(), dimsn({1, H}), ty);
      auto step = [&](nv::ITensor* g, nv::ITensor* h) {  // g: [1, 3H], h: [1, H]
        using EW = nv::ElementWiseOperation;
        nv::ITensor* gh = ew(matmul(h, false, Rc, true), bh, EW::kSUM);
        nv::ITensor* zr = activation(ew(slice(g, 1, 0, 2 * H), slice(gh, 1, 0, 2 * H), EW::kSUM), Act::Sigmoid, 0.f);
        nv::ITensor* z = slice(zr, 1, 0, H);
        nv::ITensor* rr = slice(zr, 1, H, H);
        nv::ITensor* nn = activation(ew(slice(g, 1, 2 * H, H), ew(rr, slice(gh, 1, 2 * H, H), EW::kPROD), EW::kSUM), Act::Tanh, 0.f);
        // (1 - z) * n + z * h = n + z * (h - n)
        return ew(nn, ew(z, ew(h, nn, EW::kSUB), EW::kPROD), EW::kSUM);
      };
      if (o_.gru_unroll) {
        std::vector<nv::ITensor*> ys(static_cast<size_t>(T));
        nv::ITensor* h = h0;
        for (int64_t s = 0; s < T; ++s) {
          const int64_t t = d ? T - 1 - s : s;
          h = step(slice(gi, 0, t, 1), h);
          ys[size_t(t)] = h;
        }
        auto* cat = chk(net_.addConcatenation(ys.data(), int32_t(T)), "gru concat");
        cat->setAxis(0);
        dirs[d] = reshape(cat->getOutput(0), dimsn({T, 1, H}));
      } else {
        ++n_loops;
        nv::ILoop* loop = chk(net_.addLoop(), "loop");
        const std::vector<int32_t> tc{int32_t(T)};
        nv::Dims d0{};
        d0.nbDims = 0;
        nv::ITensor* trip = const_i32(tc, d0);
        chk(loop->addTripLimit(*trip, nv::TripLimit::kCOUNT), "trip limit");
        nv::ITensor* g = chk(loop->addIterator(*reshape(gi, dimsn({T, 1, 3 * H})), 0, d == 1), "iterator")->getOutput(0);
        auto* rec = chk(loop->addRecurrence(*h0), "recurrence");
        nv::ITensor* h1 = step(g, rec->getOutput(0));
        rec->setInput(1, *h1);
        auto* lo = chk(loop->addLoopOutput(*h1, d ? nv::LoopOutput::kREVERSE : nv::LoopOutput::kCONCATENATE, 0), "loop output");
        lo->setInput(1, *trip);
        dirs[d] = lo->getOutput(0);  // [T, 1, H]
      }
    }
    auto* cat = chk(net_.addConcatenation(dirs, 2), "gru directions");
    cat->setAxis(1);
    return reshape(cat->getOutput(0), dimsn({T, 2, 1, H}));
  }
};

inline uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
inline bool read_file(const std::string& path, std::vector<char>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return false;
  out.resize(size_t(f.tellg()));
  f.seekg(0);
  f.read(out.data(), std::streamsize(out.size()));
  return bool(f);
}
// A file mapped for reading (a cached plan of several hundred MiB is handed to TensorRT without copying it first).
struct MappedFile {
  const char* data = nullptr;
  size_t size = 0;
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  bool open(const std::string& path) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
      void* p = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
      if (p != MAP_FAILED) {
        data = static_cast<const char*>(p);
        size = size_t(st.st_size);
      }
    }
    ::close(fd);
    return data != nullptr;
  }
  void close() {
    if (data) ::munmap(const_cast<char*>(data), size);
    data = nullptr;
    size = 0;
  }
  ~MappedFile() { close(); }
};
// Writes through a temporary file and renames it, so that a reader (this or another process) never sees a half
// written cache file.  Failures are ignored: the cache is an optimisation.
inline void write_file(const std::string& path, const void* p, size_t n) {
  static std::atomic<unsigned> seq{0};
  const std::string tmp = path + ".tmp" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                          std::to_string(seq.fetch_add(1));
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(p), std::streamsize(n));
    if (!f) {
      f.close();
      std::remove(tmp.c_str());
      return;
    }
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) std::remove(tmp.c_str());
}
// Marks a cache file as used now (the cache cleaner of the application removes the least recently used files and
// does not rely on atime).
inline void touch_file(const std::string& path) {
  std::error_code ec;
  std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

// Part of the cache key of plans that are known by their source (Engine::Source) instead of by their graph: such a
// plan is found again without building the graph, so a change in how the graphs are built (include/rvcn/dml/
// hubert_dml.hpp, rmvpe_dml.hpp, synth_dml.hpp, pipeline_dml.hpp) or in how they become TensorRT networks (NetBuilder)
// must come with a new number here.  Otherwise old plans would be used for the new code.
#define RVCN_TRT_GRAPH_VERSION 1

// A built engine with its execution context, device buffers for every runtime input and for the output,
// and pinned host staging buffers.
class Engine {
 public:
  std::string name;
  double net_ms = 0, build_ms = 0, load_ms = 0, ctx_ms = 0;  // network definition, builder, deserialise, context
  double total_ms = 0;                                       // the whole constructor (+ cache key, plan file I/O, buffers)
  double graph_ms = 0;                                       // building the graph on demand (Source)
  std::string plan_path() const { return plan_path_; }       // "" without a cache directory
  bool plan_cached = false, rt_cache_loaded = false;
  bool plan_rebuilt = false;  // a cached plan existed but could not be loaded, and was replaced
  size_t plan_bytes = 0, rt_cache_bytes = 0;
  int n_layers = 0, n_gather_views = 0;
  std::vector<size_t> in_elems;
  size_t out_elems = 0;

  // A plan known by what it is made from instead of by its graph: the cache key is `key` (the identity of the model
  // file, the lengths, the settings: everything the graph depends on; see RVCN_TRT_GRAPH_VERSION) together with the
  // options.  When the plan is in the cache, the graph is never built: `build` is only called to compile a plan
  // (none cached, or the cached one does not load).  It fills the graph and may set per-node precision in the options.
  struct Source {
    std::string key;
    std::vector<size_t> in_elems;  // runtime inputs, in order
    size_t out_elems = 0;
    std::function<void(Graph&, Options&)> build;
  };
  bool graph_built = false;  // the graph had to be built (Source only)

  Engine(Context& cx, const Graph& g, const Options& o, const std::string& nm) : name(nm), cx_(cx) {
    const double t_ctor = wall_ms();
    // cache key: graph structure + constants + options + library version + TF32 override of the environment
    // (field by field: the structs have padding bytes)
    uint64_t key = 1469598103934665603ull;
    auto hx = [&](const X& x) {
      const int64_t v[12] = {x.node, x.index, x.sz[0], x.sz[1], x.sz[2], x.sz[3], x.has_st, x.st[0], x.st[1], x.st[2], x.st[3], x.valid};
      key = fnv(v, sizeof(v), key);
    };
    for (const Node& n : g.nodes) {
      for (int i = 0; i < 4; ++i) hx(n.in[i]);
      const int64_t v[20] = {int64_t(n.op), n.nin, n.osz[0], n.osz[1], n.osz[2], n.osz[3], n.stride, n.dil, n.pad_l, n.pad_r, n.groups,
                             n.stride_h, n.pad_t, n.pad_b, n.transposed, int64_t(n.act), (int64_t(n.ta) << 1) | int64_t(n.tb), n.axis, n.offset,
                             (int64_t(n.before) << 32) | n.after};
      key = fnv(v, sizeof(v), key);
      const float f[4] = {n.alpha, n.s, n.bias, n.eps};
      key = fnv(f, sizeof(f), key);
    }
    for (const auto& in : g.inputs) {
      const int64_t v[7] = {in.sz[0], in.sz[1], in.sz[2], in.sz[3], in.owned, in.fixed, (in.owned || in.fixed) ? int64_t(in.offset) : 0};
      key = fnv(v, sizeof(v), key);
    }
    key = fnv(g.cdata.data(), g.cdata.size() * 4, key);
    for (const X& x : g.outs) hx(x);
    key = option_key(o, key);
    if (!o.half_node.empty()) key = fnv(o.half_node.data(), o.half_node.size(), key);
    for (const auto& in : g.inputs)
      if (!in.owned && !in.fixed) in_elems.push_back(in.n());
    out_elems = g.outs.at(0).n();
    Options oo = o;
    init(cx, key, oo, [&]() -> const Graph& { return g; }, t_ctor);
  }
  // The graph is at hand, but the cache key comes from `key` (as for a Source) instead of from hashing the constants.
  Engine(Context& cx, const Graph& g, const std::string& src_key, const Options& o, const std::string& nm) : name(nm), cx_(cx) {
    const double t_ctor = wall_ms();
    const std::string material = "source-v" + std::to_string(RVCN_TRT_GRAPH_VERSION) + "|" + src_key;
    uint64_t key = option_key(o, fnv(material.data(), material.size()));
    if (!o.half_node.empty()) key = fnv(o.half_node.data(), o.half_node.size(), key);
    for (const auto& in : g.inputs)
      if (!in.owned && !in.fixed) in_elems.push_back(in.n());
    out_elems = g.outs.at(0).n();
    Options oo = o;
    init(cx, key, oo, [&]() -> const Graph& { return g; }, t_ctor);
  }
  Engine(Context& cx, const Source& src, const Options& o, const std::string& nm) : name(nm), cx_(cx) {
    const double t_ctor = wall_ms();
    const std::string material = "source-v" + std::to_string(RVCN_TRT_GRAPH_VERSION) + "|" + src.key;
    const uint64_t key = option_key(o, fnv(material.data(), material.size()));
    in_elems = src.in_elems;
    out_elems = src.out_elems;
    Options oo = o;
    Graph g;
    init(
        cx, key, oo,
        [&]() -> const Graph& {
          if (!graph_built) {
            src.build(g, oo);
            graph_built = true;
            size_t r = 0;
            bool same = g.outs.size() == 1 && g.outs[0].n() == out_elems;
            for (const auto& in : g.inputs)
              if (!in.owned && !in.fixed) same = same && r < in_elems.size() && in_elems[r++] == in.n();
            if (!same || r != in_elems.size()) throw std::runtime_error("trt: " + name + ": the graph does not have the announced inputs / output");
          }
          return g;
        },
        t_ctor);
  }

 private:
  static uint64_t option_key(const Options& o, uint64_t key) {
    const char* tf = std::getenv("NVIDIA_TF32_OVERRIDE");
    const int opts[8] = {o.fp16, o.tf32, o.gru_unroll, o.native_norm, o.opt_level, NV_TENSORRT_VERSION, tf ? std::atoi(tf) : -1, 3};
    return fnv(opts, sizeof(opts), key);
  }
  static size_t volume(const nv::Dims& d) {
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i) n *= size_t(d.d[i] > 0 ? d.d[i] : 0);
    return d.nbDims > 0 ? n : 0;
  }
  // does the loaded engine have the tensors this object expects?  (a plan from the cache is only trusted this far)
  bool shapes_match() const {
    for (size_t i = 0; i < in_elems.size(); ++i)
      if (volume(engine_->getTensorShape(("in" + std::to_string(i)).c_str())) != in_elems[i]) return false;
    return volume(engine_->getTensorShape("out")) == out_elems && size_t(engine_->getNbIOTensors()) == in_elems.size() + 1;
  }
  // o: may be changed by the graph source before the plan is built
  void init(Context& cx, uint64_t key, Options& o, const std::function<const Graph&()>& graph, double t_ctor) {
    const std::string& nm = name;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(key));
    const std::string base = o.cache_dir.empty() ? "" : o.cache_dir + "/" + nm + "-" + hex;
    rt_cache_path_ = base.empty() ? "" : base + ".rtcache";
    plan_path_ = base.empty() ? "" : base + ".plan";

    std::vector<char> plan;  // a plan built here
    MappedFile cached;       // a plan from the cache
    auto build_plan = [&] {
      double t0 = wall_ms();
      const Graph& g = graph();
      graph_ms = wall_ms() - t0;
      t0 = wall_ms();
      std::unique_ptr<nv::IBuilder> builder(nv::createInferBuilder(cx.log));
      if (!builder) throw std::runtime_error("createInferBuilder failed");
      std::unique_ptr<nv::INetworkDefinition> net(builder->createNetworkV2(0));
      if (!net) throw std::runtime_error("createNetworkV2 failed");
      NetBuilder nb(*net, g, o);
      n_layers = net->getNbLayers();
      n_gather_views = nb.n_gather_views;
      std::unique_ptr<nv::IBuilderConfig> cfg(builder->createBuilderConfig());
      const char* tfe = std::getenv("NVIDIA_TF32_OVERRIDE");
      if (!o.tf32 || (tfe && std::atoi(tfe) == 0)) cfg->clearFlag(nv::BuilderFlag::kTF32);
      if (o.opt_level >= 0) cfg->setBuilderOptimizationLevel(o.opt_level);
      double t1 = wall_ms();
      net_ms = t1 - t0;
      std::unique_ptr<nv::IHostMemory> mem(builder->buildSerializedNetwork(*net, *cfg));
      if (!mem) throw std::runtime_error("trt: buildSerializedNetwork failed for " + nm + ": " + cx.log.last_error);
      build_ms = wall_ms() - t1;
      plan.assign(static_cast<const char*>(mem->data()), static_cast<const char*>(mem->data()) + mem->size());
      if (!base.empty()) write_file(base + ".plan", plan.data(), plan.size());
    };
    if (!base.empty() && cached.open(base + ".plan")) {
      plan_cached = true;
    } else {
      build_plan();
    }
    double t2 = wall_ms();
    engine_.reset(plan_cached ? cx.runtime->deserializeCudaEngine(cached.data, cached.size) : cx.runtime->deserializeCudaEngine(plan.data(), plan.size()));
    if (plan_cached && (!engine_ || !shapes_match())) {
      // A cached plan that no longer loads (truncated file, another TensorRT / driver / GPU) or is not the expected
      // network: drop it together with its runtime cache and build again.
      engine_.reset();
      cached.close();
      std::remove((base + ".plan").c_str());
      std::remove(rt_cache_path_.c_str());
      plan_cached = false;
      plan_rebuilt = true;
      build_plan();
      t2 = wall_ms();
      engine_.reset(cx.runtime->deserializeCudaEngine(plan.data(), plan.size()));
    }
    plan_bytes = plan_cached ? cached.size : plan.size();
    cached.close();
    if (!engine_) throw std::runtime_error("trt: deserializeCudaEngine failed for " + nm + ": " + cx.log.last_error);
    if (plan_cached) touch_file(base + ".plan");
    load_ms = wall_ms() - t2;
    double t3 = wall_ms();
    rc_.reset(engine_->createRuntimeConfig());
    if (!rc_) throw std::runtime_error("trt: createRuntimeConfig failed");
    cache_.reset(rc_->createRuntimeCache());
    if (cache_) {
      std::vector<char> blob;
      if (!rt_cache_path_.empty() && read_file(rt_cache_path_, blob)) rt_cache_loaded = cache_->deserialize(blob.data(), blob.size());
      rc_->setRuntimeCache(*cache_);
    }
    if (o.cuda_graph && !rc_->setCudaGraphStrategy(nv::CudaGraphStrategy::kWHOLE_GRAPH_CAPTURE))
      throw std::runtime_error("trt: setCudaGraphStrategy failed");
    ctx_.reset(engine_->createExecutionContext(rc_.get()));
    if (!ctx_) throw std::runtime_error("trt: createExecutionContext failed for " + nm + ": " + cx.log.last_error);
    ctx_ms = wall_ms() - t3;

    in_dev_.resize(in_elems.size(), nullptr);
    in_host_.resize(in_elems.size(), nullptr);
    for (size_t i = 0; i < in_elems.size(); ++i) {
      cu(cudaMalloc(&in_dev_[i], in_elems[i] * 4), "cudaMalloc");
      cu(cudaMemsetAsync(in_dev_[i], 0, in_elems[i] * 4, cx.stream), "cudaMemset");
      cu(cudaMallocHost(reinterpret_cast<void**>(&in_host_[i]), in_elems[i] * 4), "cudaMallocHost");
      bind_input(int(i), in_dev_[i]);
    }
    cu(cudaMalloc(&out_dev_, out_elems * 4), "cudaMalloc");
    cu(cudaMallocHost(reinterpret_cast<void**>(&out_host_), out_elems * 4), "cudaMallocHost");
    if (!ctx_->setTensorAddress("out", out_dev_)) throw std::runtime_error("trt: setTensorAddress(out) failed");
    cx.sync();
    total_ms = wall_ms() - t_ctor;
  }

 public:
  ~Engine() {
    for (void* p : in_dev_) cudaFree(p);
    for (float* p : in_host_) cudaFreeHost(p);
    cudaFree(out_dev_);
    cudaFreeHost(out_host_);
  }
  // make input i read from another device buffer (e.g. the output of another engine)
  void bind_input(int i, void* dev) {
    const std::string nm = "in" + std::to_string(i);
    if (!ctx_->setTensorAddress(nm.c_str(), dev)) throw std::runtime_error("trt: setTensorAddress(" + nm + ") failed");
  }
  void* in_dev(int i) { return in_dev_[size_t(i)]; }
  void* out_dev() { return out_dev_; }
  float* out_host() { return out_host_; }
  // all of the following are queued on the stream; Context::sync() waits for them
  void upload(int i, const float* p) {
    std::memcpy(in_host_[size_t(i)], p, in_elems[size_t(i)] * 4);
    cu(cudaMemcpyAsync(in_dev_[size_t(i)], in_host_[size_t(i)], in_elems[size_t(i)] * 4, cudaMemcpyHostToDevice, cx_.stream), "upload");
  }
  void enqueue() {
    if (!ctx_->enqueueV3(cx_.stream)) throw std::runtime_error("trt: enqueueV3 failed for " + name + ": " + cx_.log.last_error);
  }
  void download(size_t off = 0, size_t n = size_t(-1)) {  // into out_host()
    if (n == size_t(-1)) n = out_elems - off;
    cu(cudaMemcpyAsync(out_host_ + off, static_cast<float*>(out_dev_) + off, n * 4, cudaMemcpyDeviceToHost, cx_.stream), "download");
  }
  // device-to-device copy of a part of the output into an input (state feedback), queued after the run
  void feedback(int input, size_t out_off, size_t n) {
    cu(cudaMemcpyAsync(in_dev_[size_t(input)], static_cast<float*>(out_dev_) + out_off, n * 4, cudaMemcpyDeviceToDevice, cx_.stream), "feedback");
  }
  void zero_input(int i) { cu(cudaMemsetAsync(in_dev_[size_t(i)], 0, in_elems[size_t(i)] * 4, cx_.stream), "memset"); }
  // writes the JIT runtime cache (kernels compiled on this machine) next to the plan
  void save_runtime_cache() {
    if (!cache_ || rt_cache_path_.empty()) return;
    std::unique_ptr<nv::IHostMemory> m(cache_->serialize());
    if (!m || m->size() == 0) return;
    rt_cache_bytes = m->size();
    write_file(rt_cache_path_, m->data(), m->size());
  }
  void set_profiler(nv::IProfiler* p) {
    ctx_->setProfiler(p);
  }

 private:
  Context& cx_;
  std::unique_ptr<nv::ICudaEngine> engine_;
  std::unique_ptr<nv::IRuntimeConfig> rc_;
  std::unique_ptr<nv::IRuntimeCache> cache_;
  std::unique_ptr<nv::IExecutionContext> ctx_;
  std::string rt_cache_path_, plan_path_;
  std::vector<void*> in_dev_;
  std::vector<float*> in_host_;
  void* out_dev_ = nullptr;
  float* out_host_ = nullptr;
};

}  // namespace rvcn::trt
