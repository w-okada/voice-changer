// rvc-native: Apple GPU backend (Metal Performance Shaders Graph).  Objective-C++ (include from a .mm file, ARC on).
// Turns the platform-independent graph IR (dml/ir.hpp, also used by the DirectML and TensorRT backends) into an
// MPSGraph, compiles it once into an MPSGraphExecutable and runs it with fixed input shapes.
//   Context      : MTLDevice + command queue
//   GraphBuilder : IR -> MPSGraph (per-node fp32 / fp16)
//   Engine       : compiled executable, runtime inputs / output in shared MTLBuffers (unified memory: no upload copy
//                  beyond one memcpy into the buffer)
// Written against the headers of the macOS 15.2 SDK (Command Line Tools).
// Needs macOS 13.0 or later (GRU operation, MPSGraphExecutable).  Clean-room.
#pragma once
#if !defined(__APPLE__) || !defined(__OBJC__)
#error "mps_backend.hpp needs Objective-C++ on an Apple platform"
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <time.h>
#include <vector>
#include "../dml/ir.hpp"

namespace rvcn::metal {

using dml::Act;
using dml::Graph;
using dml::Node;
using dml::Op;
using dml::u32;
using dml::X;

inline double wall_ms() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) * 1e3 + double(ts.tv_nsec) * 1e-6;
}

struct Context {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  MPSGraphDevice* gdev = nil;
  Context() {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("metal: MTLCreateSystemDefaultDevice returned nil (no Metal device for this process)");
    queue = [dev newCommandQueue];
    if (!queue) throw std::runtime_error("metal: newCommandQueue failed");
    gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
  }
  std::string name() const { return std::string([[dev name] UTF8String]); }
  bool unified() const { return [dev hasUnifiedMemory]; }
  // bytes of Metal resources allocated by this process on the device
  double allocated_mib() const { return double([dev currentAllocatedSize]) / 1048576.0; }
};

struct Options {
  bool fp16 = false;               // every node in half precision (inputs / output stay fp32)
  std::vector<uint8_t> half_node;  // per-node override (size == nodes.size()); empty: use fp16 for all
  bool gru_unroll = false;         // GRU as T unrolled steps of basic operations instead of the MPSGraph GRU operation
  bool native_norm = false;        // Norm with normalizationWithTensor instead of sub / div / mul / add
  bool nhwc = false;               // convolutions in NHWC (transposes around each one) instead of NCHW
  int opt_level = -1;              // MPSGraphOptimizationLevel0 / 1 when >= 0 (default of the framework otherwise)
  // 0: a new MPSGraphTensorData from host memory for every run, results read back with readBytes
  // 1: inputs are persistent shared MTLBuffers (the tensor data aliases them), results read back with readBytes
  int io = 1;
};

// IR -> MPSGraph
class GraphBuilder {
 public:
  MPSGraph* graph = nil;
  std::vector<MPSGraphTensor*> placeholders;  // runtime inputs in binding order, fp32
  std::vector<std::vector<u32>> in_shapes;
  MPSGraphTensor* out = nil;                  // fp32, shape of the IR output
  int n_gather_views = 0, n_native_gru = 0;

  GraphBuilder(const Graph& g, const Options& o) : g_(g), o_(o) {
    graph = [MPSGraph new];
    val_.assign(g.nodes.size(), nil);
    in_.assign(g.inputs.size(), nil);
    half_.assign(g.nodes.size(), o.fp16 ? 1 : 0);
    if (!o.half_node.empty()) {
      if (o.half_node.size() != g.nodes.size()) throw std::runtime_error("metal: half_node size mismatch");
      half_ = o.half_node;
    }
    for (size_t i = 0; i < g.inputs.size(); ++i) {
      const auto& in = g.inputs[i];
      if (in.owned || in.fixed) continue;
      NSString* nm = [NSString stringWithFormat:@"in%zu", placeholders.size()];
      in_[i] = [graph placeholderWithShape:shape4(in.sz) dataType:MPSDataTypeFloat32 name:nm];
      placeholders.push_back(in_[i]);
      in_shapes.push_back({in.sz[0], in.sz[1], in.sz[2], in.sz[3]});
    }
    for (size_t i = 0; i < g.nodes.size(); ++i) {
      cur_ = int(i);
      @autoreleasepool {
        val_[i] = emit(g.nodes[i], half_[i] ? MPSDataTypeFloat16 : MPSDataTypeFloat32);
      }
      if (!val_[i]) throw std::runtime_error("metal: node " + std::to_string(i) + " produced no tensor");
      NSArray<NSNumber*>* s = val_[i].shape;
      bool ok = s != nil && s.count == 4;
      for (int k = 0; ok && k < 4; ++k) ok = [s[NSUInteger(k)] longLongValue] == (long long)(g.nodes[i].osz[k]);
      if (!ok)
        throw std::runtime_error("metal: node " + std::to_string(i) + " (op " + std::to_string(int(g.nodes[i].op)) +
                                 "): output shape " + (s ? std::string([[s description] UTF8String]) : std::string("nil")) +
                                 " differs from the IR");
    }
    if (g.outs.size() != 1) throw std::runtime_error("metal: exactly one graph output expected");
    out = tensor(g.outs[0], MPSDataTypeFloat32);
    if (out == val_[size_t(g.outs[0].node)]) out = [graph identityWithTensor:out name:@"out"];
  }

  static NSArray<NSNumber*>* shape4(const u32* sz) { return @[ @(sz[0]), @(sz[1]), @(sz[2]), @(sz[3]) ]; }
  static NSArray<NSNumber*>* shapen(std::initializer_list<long long> v) {
    NSMutableArray<NSNumber*>* a = [NSMutableArray arrayWithCapacity:v.size()];
    for (long long x : v) [a addObject:@(x)];
    return a;
  }

 private:
  const Graph& g_;
  const Options& o_;
  std::vector<MPSGraphTensor*> val_, in_;
  std::vector<uint8_t> half_;
  int cur_ = -1;

  [[noreturn]] void fail(const std::string& what) const {
    throw std::runtime_error("metal: " + what + " at node " + std::to_string(cur_));
  }
  MPSGraphTensor* constant(const float* p, NSArray<NSNumber*>* shape, MPSDataType t) {
    size_t n = 1;
    for (NSNumber* d in shape) n *= size_t([d unsignedLongLongValue]);
    NSData* data;
    if (t == MPSDataTypeFloat16) {
      NSMutableData* m = [NSMutableData dataWithLength:n * 2];
      __fp16* h = static_cast<__fp16*>([m mutableBytes]);
      for (size_t i = 0; i < n; ++i) h[i] = __fp16(p[i]);
      data = m;
    } else {
      data = [NSData dataWithBytes:p length:n * 4];
    }
    return [graph constantWithData:data shape:shape dataType:t];
  }
  MPSGraphTensor* scalar(double v, MPSDataType t) { return [graph constantWithScalar:v dataType:t]; }
  MPSGraphTensor* const_i32(const std::vector<int32_t>& v, NSArray<NSNumber*>* shape) {
    return [graph constantWithData:[NSData dataWithBytes:v.data() length:v.size() * 4] shape:shape dataType:MPSDataTypeInt32];
  }
  bool is_const(const X& x) const { return x.node < 0 && (g_.inputs[x.index].owned || g_.inputs[x.index].fixed); }
  // dense fp32 copy of a constant tensor reference (applies strides)
  std::vector<float> const_dense(const X& x) const {
    if (!is_const(x)) fail("a constant tensor is required");
    const auto& in = g_.inputs[x.index];
    const float* b = g_.cdata.data() + in.offset;
    std::vector<float> d(x.n());
    if (!x.has_st) {
      if (in.n() != x.n()) fail("constant size mismatch");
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
  MPSGraphTensor* cast(MPSGraphTensor* t, MPSDataType want) {
    if (t.dataType == want) return t;
    return [graph castTensor:t toType:want name:nil];
  }
  MPSGraphTensor* reshape(MPSGraphTensor* t, NSArray<NSNumber*>* s) { return [graph reshapeTensor:t withShape:s name:nil]; }
  // Tensor for an IR reference, in data type `want`.  Applies reshapes and strided views.
  // lazy_bc: dimensions repeated with stride 0 may be left with size 1 (the consumer broadcasts).
  MPSGraphTensor* tensor(const X& x, MPSDataType want, bool lazy_bc = false) {
    if (is_const(x)) {
      const std::vector<float> d = const_dense(x);
      return constant(d.data(), shape4(x.sz), want);
    }
    MPSGraphTensor* b = x.node < 0 ? in_[x.index] : val_[size_t(x.node)];
    if (!b) fail("use of an undefined tensor");
    NSArray<NSNumber*>* bs = b.shape;
    size_t N = 1;
    for (NSNumber* d in bs) N *= size_t([d unsignedLongLongValue]);
    if (!x.has_st) {
      bool same = bs.count == 4;
      for (int i = 0; same && i < 4; ++i) same = [bs[NSUInteger(i)] unsignedLongLongValue] == x.sz[i];
      if (N != x.n()) fail("reshape element count mismatch");
      return cast(same ? b : reshape(b, shape4(x.sz)), want);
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
      MPSGraphTensor* flat = reshape(b, shapen({(long long)N}));
      MPSGraphTensor* gt = [graph gatherWithUpdatesTensor:flat
                                            indicesTensor:const_i32(idx, shapen({(long long)x.n()}))
                                                     axis:0
                                          batchDimensions:0
                                                     name:nil];
      return cast(reshape(gt, shape4(x.sz)), want);
    }
    // reshape to [1.., n(order[0]), .., n(order[k-1])], then move source axis 4-k+i to output axis order[i]
    long long rd[4] = {1, 1, 1, 1};
    for (int i = 0; i < k; ++i) rd[4 - k + i] = x.sz[order[i]];
    int perm[4];
    bool used_out[4] = {false, false, false, false};
    for (int i = 0; i < k; ++i) {
      perm[order[i]] = 4 - k + i;
      used_out[order[i]] = true;
    }
    int free_src = 0;
    bool ident = true;
    for (int d = 0; d < 4; ++d) {
      if (!used_out[d]) perm[d] = free_src++;
      ident = ident && perm[d] == d;
    }
    MPSGraphTensor* t = reshape(b, shapen({rd[0], rd[1], rd[2], rd[3]}));
    if (!ident) t = [graph transposeTensor:t permutation:@[ @(perm[0]), @(perm[1]), @(perm[2]), @(perm[3]) ] name:nil];
    if (!lazy_bc) {
      bool rep = false;
      for (int d = 0; d < 4; ++d) rep = rep || (x.sz[d] > 1 && x.st[d] == 0);
      if (rep) t = [graph broadcastTensor:t toShape:shape4(x.sz) name:nil];
    }
    return cast(t, want);
  }
  MPSGraphTensor* activation(MPSGraphTensor* t, Act a, float alpha) {
    switch (a) {
      case Act::None: return t;
      case Act::Tanh: return [graph tanhWithTensor:t name:nil];
      case Act::Sigmoid: return [graph sigmoidWithTensor:t name:nil];
      case Act::Relu: return [graph reLUWithTensor:t name:nil];
      case Act::LRelu:
        if (alpha == 0.f) return [graph reLUWithTensor:t name:nil];
        return [graph leakyReLUWithTensor:t alpha:double(alpha) name:nil];
    }
    return t;
  }
  MPSGraphTensor* add(MPSGraphTensor* a, MPSGraphTensor* b) { return [graph additionWithPrimaryTensor:a secondaryTensor:b name:nil]; }
  MPSGraphTensor* sub(MPSGraphTensor* a, MPSGraphTensor* b) { return [graph subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; }
  MPSGraphTensor* mul(MPSGraphTensor* a, MPSGraphTensor* b) { return [graph multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; }
  MPSGraphTensor* div(MPSGraphTensor* a, MPSGraphTensor* b) { return [graph divisionWithPrimaryTensor:a secondaryTensor:b name:nil]; }
  MPSGraphTensor* matmul(MPSGraphTensor* a, MPSGraphTensor* b) {
    return [graph matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
  }
  MPSGraphTensor* slice(MPSGraphTensor* t, int axis, long long off, long long size) {
    return [graph sliceTensor:t dimension:NSUInteger(axis) start:NSInteger(off) length:NSInteger(size) name:nil];
  }
  // matrix operand of a Gemm: constants are transposed on the CPU, anything else with a transpose operation
  MPSGraphTensor* gemm_operand(const X& x, bool tr, MPSDataType ty) {
    if (!tr) return tensor(x, ty);
    if (is_const(x)) {
      const std::vector<float> d = const_dense(x);
      const u32 B = x.sz[0] * x.sz[1], R = x.sz[2], C = x.sz[3];
      std::vector<float> t(d.size());
      for (u32 q = 0; q < B; ++q)
        for (u32 r = 0; r < R; ++r)
          for (u32 c = 0; c < C; ++c) t[(size_t(q) * C + c) * R + r] = d[(size_t(q) * R + r) * C + c];
      const u32 sz[4] = {x.sz[0], x.sz[1], C, R};
      return constant(t.data(), shape4(sz), ty);
    }
    return [graph transposeTensor:tensor(x, ty) dimension:2 withDimension:3 name:nil];
  }

  MPSGraphTensor* emit(const Node& n, MPSDataType ty) {
    switch (n.op) {
      case Op::Conv: {
        MPSGraphTensor* x = tensor(n.in[0], ty);
        const X& w = n.in[1];
        MPSGraphConvolution2DOpDescriptor* d =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:n.stride
                                                             strideInY:n.stride_h
                                                       dilationRateInX:n.dil
                                                       dilationRateInY:1
                                                                groups:n.groups
                                                           paddingLeft:n.pad_l
                                                          paddingRight:n.pad_r
                                                            paddingTop:n.pad_t
                                                         paddingBottom:n.pad_b
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:o_.nhwc ? MPSGraphTensorNamedDataLayoutNHWC : MPSGraphTensorNamedDataLayoutNCHW
                                                         weightsLayout:o_.nhwc ? MPSGraphTensorNamedDataLayoutHWIO : MPSGraphTensorNamedDataLayoutOIHW];
        if (!d) fail("convolution descriptor");
        // IR weights: [O, I/g, KH, KW]; transposed: [I, O/g, KH, KW] (= the weights of the forward convolution whose
        // gradient the transposed convolution is, which is what MPSGraph expects in OIHW)
        MPSGraphTensor* wt;
        if (o_.nhwc) {
          const std::vector<float> wd = const_dense(w);
          const u32 A = w.sz[0], B = w.sz[1], KH = w.sz[2], KW = w.sz[3];
          std::vector<float> hw(wd.size());  // HWIO: [KH, KW, B, A]
          for (u32 a = 0; a < A; ++a)
            for (u32 b = 0; b < B; ++b)
              for (u32 y = 0; y < KH; ++y)
                for (u32 k = 0; k < KW; ++k) hw[((size_t(y) * KW + k) * B + b) * A + a] = wd[((size_t(a) * B + b) * KH + y) * KW + k];
          wt = constant(hw.data(), shapen({KH, KW, B, A}), ty);
          x = [graph transposeTensor:x permutation:@[ @0, @2, @3, @1 ] name:nil];
        } else {
          wt = tensor(w, ty);
        }
        MPSGraphTensor* y;
        if (!n.transposed) {
          y = [graph convolution2DWithSourceTensor:x weightsTensor:wt descriptor:d name:nil];
        } else {
          NSArray<NSNumber*>* os = o_.nhwc ? shapen({n.osz[0], n.osz[2], n.osz[3], n.osz[1]}) : shape4(n.osz);
          y = [graph convolutionTranspose2DWithSourceTensor:x weightsTensor:wt outputShape:os descriptor:d name:nil];
        }
        if (o_.nhwc) y = [graph transposeTensor:y permutation:@[ @0, @3, @1, @2 ] name:nil];
        if (n.nin == 3 && n.in[2].valid) {
          const std::vector<float> b = const_dense(n.in[2]);
          if (b.size() != n.osz[1]) fail("conv bias must be [1, O, 1, 1]");
          y = add(y, constant(b.data(), shapen({1, n.osz[1], 1, 1}), ty));
        }
        return activation(y, n.act, n.alpha);
      }
      case Op::Add: return add(tensor(n.in[0], ty, true), tensor(n.in[1], ty, true));
      case Op::Sub: return sub(tensor(n.in[0], ty, true), tensor(n.in[1], ty, true));
      case Op::Mul: return mul(tensor(n.in[0], ty, true), tensor(n.in[1], ty, true));
      case Op::Div: return div(tensor(n.in[0], ty, true), tensor(n.in[1], ty, true));
      case Op::Scale: {
        MPSGraphTensor* x = tensor(n.in[0], ty);
        MPSGraphTensor* y = x;
        if (n.s != 1.f) y = mul(y, scalar(n.s, ty));
        if (n.bias != 0.f) y = add(y, scalar(n.bias, ty));
        if (y == x) y = [graph identityWithTensor:y name:nil];
        return y;
      }
      case Op::Exp: return [graph exponentWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Abs: return [graph absoluteWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Sign: return [graph signWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Log: return [graph logarithmWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Floor: return [graph floorWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Sin: return [graph sinWithTensor:tensor(n.in[0], ty) name:nil];
      case Op::Round: return [graph rintWithTensor:tensor(n.in[0], ty) name:nil];  // halves to even, as the IR asks
      case Op::Clip:
        return [graph clampWithTensor:tensor(n.in[0], ty) minValueTensor:scalar(n.s, ty) maxValueTensor:scalar(n.bias, ty) name:nil];
      case Op::LRelu: return activation(tensor(n.in[0], ty), Act::LRelu, n.alpha);
      case Op::Gelu: {
        MPSGraphTensor* x = tensor(n.in[0], ty);
        MPSGraphTensor* e = [graph erfWithTensor:mul(x, scalar(0.70710678118654752440, ty)) name:nil];
        return mul(mul(x, scalar(0.5, ty)), add(e, scalar(1.0, ty)));
      }
      case Op::Gemm: {
        MPSGraphTensor* y = matmul(gemm_operand(n.in[0], n.ta, ty), gemm_operand(n.in[1], n.tb, ty));
        if (n.alpha != 1.f) y = mul(y, scalar(n.alpha, ty));
        if (n.nin == 3) y = add(y, tensor(n.in[2], ty, true));
        return activation(y, n.act, 0.f);
      }
      case Op::ReduceMax: return [graph reductionMaximumWithTensor:tensor(n.in[0], ty) axis:3 name:nil];
      case Op::ReduceSum: return [graph reductionSumWithTensor:tensor(n.in[0], ty) axis:3 name:nil];
      case Op::Slice: return slice(tensor(n.in[0], ty), int(n.axis), n.offset, n.osz[n.axis]);
      case Op::Join:
        return [graph concatTensor:tensor(n.in[0], ty) withTensor:tensor(n.in[1], ty) dimension:NSInteger(n.axis) name:nil];
      case Op::Pad:
        return [graph padTensor:tensor(n.in[0], ty)
                withPaddingMode:MPSGraphPaddingModeConstant
                    leftPadding:shapen({0, 0, 0, n.before})
                   rightPadding:shapen({0, 0, 0, n.after})
                  constantValue:0.0
                           name:nil];
      case Op::Norm: {
        MPSGraphTensor* x = tensor(n.in[0], ty);
        const u32 C = n.osz[1];
        const std::vector<float> ga = const_dense(n.in[1]), be = const_dense(n.in[2]);
        if (ga.size() != C || be.size() != C) fail("norm: gamma / beta must be [1, C, 1, 1]");
        NSArray<NSNumber*>* axes = @[ @(n.axis) ];
        MPSGraphTensor* gt = constant(ga.data(), shapen({1, C, 1, 1}), ty);
        MPSGraphTensor* bt = constant(be.data(), shapen({1, C, 1, 1}), ty);
        MPSGraphTensor* m = [graph meanOfTensor:x axes:axes name:nil];
        if (o_.native_norm) {
          MPSGraphTensor* v = [graph varianceOfTensor:x meanTensor:m axes:axes name:nil];
          return [graph normalizationWithTensor:x meanTensor:m varianceTensor:v gammaTensor:gt betaTensor:bt epsilon:n.eps name:nil];
        }
        MPSGraphTensor* d = sub(x, m);
        MPSGraphTensor* v = [graph meanOfTensor:mul(d, d) axes:axes name:nil];
        MPSGraphTensor* sd = [graph squareRootWithTensor:add(v, scalar(n.eps, ty)) name:nil];
        return add(mul(div(d, sd), gt), bt);
      }
      case Op::Gru: return gru(n, ty);
    }
    fail("unsupported op");
  }

  // Bidirectional GRU, PyTorch semantics (see ir.hpp): gates ordered z, r, n; reset gate applied after the recurrent
  // linear map.  MPSGraph's GRU operation with resetAfter = YES computes
  //   z = s(h R^T + x W^T + b), r = s(...), c = (h R^T + b2) r, o = tanh(c + x W^T + b), h' = z h + (1 - z) o
  // with gate order [z, r, o], so b = (b_iz + b_hz, b_ir + b_hr, b_in) and b2 = b_hn.
  MPSGraphTensor* gru(const Node& n, MPSDataType ty) {
    const long long T = n.in[0].sz[1], I = n.in[0].sz[3], H = n.osz[3];
    const std::vector<float> w = const_dense(n.in[1]), r = const_dense(n.in[2]), b = const_dense(n.in[3]);
    if (!o_.gru_unroll) {
      ++n_native_gru;
      std::vector<float> bias(size_t(6 * H)), b2(size_t(2 * H));
      for (int d = 0; d < 2; ++d) {
        const float* B = b.data() + size_t(d) * size_t(6 * H);
        for (long long i = 0; i < 2 * H; ++i) bias[size_t(d * 3 * H + i)] = B[i] + B[3 * H + i];
        for (long long i = 0; i < H; ++i) {
          bias[size_t(d * 3 * H + 2 * H + i)] = B[2 * H + i];
          b2[size_t(d * H + i)] = B[5 * H + i];
        }
      }
      MPSGraphGRUDescriptor* d = [MPSGraphGRUDescriptor descriptor];
      d.bidirectional = YES;
      d.resetAfter = YES;
      d.resetGateFirst = NO;
      d.flipZ = NO;
      d.training = NO;
      MPSGraphTensor* src = reshape(tensor(n.in[0], ty), shapen({T, 1, I}));
      NSArray<MPSGraphTensor*>* res = [graph GRUWithSourceTensor:src
                                                 recurrentWeight:constant(r.data(), shapen({2, 3 * H, H}), ty)
                                                     inputWeight:constant(w.data(), shapen({6 * H, I}), ty)
                                                            bias:constant(bias.data(), shapen({6 * H}), ty)
                                                       initState:nil
                                                            mask:nil
                                                   secondaryBias:constant(b2.data(), shapen({2 * H}), ty)
                                                      descriptor:d
                                                            name:nil];
      if (res.count < 1) fail("GRU returned no tensor");
      return reshape(res[0], shapen({T, 2, 1, H}));  // [T, 1, 2H]: forward then backward
    }
    MPSGraphTensor* x = reshape(tensor(n.in[0], ty), shapen({T, I}));
    NSMutableArray<MPSGraphTensor*>* dirs = [NSMutableArray array];
    for (int d = 0; d < 2; ++d) {
      const float* W = w.data() + size_t(d) * size_t(3 * H * I);
      const float* R = r.data() + size_t(d) * size_t(3 * H * H);
      const float* B = b.data() + size_t(d) * size_t(6 * H);
      std::vector<float> Wt(size_t(3 * H * I)), Rt(size_t(3 * H * H));  // transposed: [I, 3H], [H, 3H]
      for (long long o = 0; o < 3 * H; ++o) {
        for (long long c = 0; c < I; ++c) Wt[size_t(c * 3 * H + o)] = W[o * I + c];
        for (long long c = 0; c < H; ++c) Rt[size_t(c * 3 * H + o)] = R[o * H + c];
      }
      // gi[T, 3H] = x W^T + b_ih for all time steps at once
      MPSGraphTensor* gi = add(matmul(x, constant(Wt.data(), shapen({I, 3 * H}), ty)), constant(B, shapen({1, 3 * H}), ty));
      MPSGraphTensor* Rc = constant(Rt.data(), shapen({H, 3 * H}), ty);
      MPSGraphTensor* bh = constant(B + 3 * H, shapen({1, 3 * H}), ty);
      MPSGraphTensor* h = [graph constantWithScalar:0.0 shape:shapen({1, H}) dataType:ty];
      std::vector<MPSGraphTensor*> ys(static_cast<size_t>(T), nil);
      for (long long s = 0; s < T; ++s) {
        const long long t = d ? T - 1 - s : s;
        MPSGraphTensor* g = slice(gi, 0, t, 1);
        MPSGraphTensor* gh = add(matmul(h, Rc), bh);
        MPSGraphTensor* zr = [graph sigmoidWithTensor:add(slice(g, 1, 0, 2 * H), slice(gh, 1, 0, 2 * H)) name:nil];
        MPSGraphTensor* z = slice(zr, 1, 0, H);
        MPSGraphTensor* rr = slice(zr, 1, H, H);
        MPSGraphTensor* nn = [graph tanhWithTensor:add(slice(g, 1, 2 * H, H), mul(rr, slice(gh, 1, 2 * H, H))) name:nil];
        h = add(nn, mul(z, sub(h, nn)));  // (1 - z) n + z h
        ys[size_t(t)] = h;
      }
      NSMutableArray<MPSGraphTensor*>* arr = [NSMutableArray arrayWithCapacity:NSUInteger(T)];
      for (MPSGraphTensor* y : ys) [arr addObject:y];
      [dirs addObject:reshape([graph concatTensors:arr dimension:0 name:nil], shapen({T, 1, H}))];
    }
    return reshape([graph concatTensors:dirs dimension:1 name:nil], shapen({T, 2, 1, H}));
  }
};

// A compiled graph with shared buffers for every runtime input.
class Engine {
 public:
  std::string name;
  double graph_ms = 0, compile_ms = 0;  // IR -> MPSGraph, compileWithDevice
  std::vector<size_t> in_elems;
  size_t out_elems = 0, n_nodes = 0;
  int n_gather_views = 0, n_native_gru = 0;
  double ms_run = 0, ms_read = 0;  // last run(): runWithMTLCommandQueue (waits for the GPU), readBytes of the result

  Engine(Context& cx, const Graph& g, const Options& o, const std::string& nm) : name(nm), cx_(cx), io_(o.io) {
    @autoreleasepool {
      const double t0 = wall_ms();
      GraphBuilder gb(g, o);
      n_nodes = g.nodes.size();
      n_gather_views = gb.n_gather_views;
      n_native_gru = gb.n_native_gru;
      out_elems = g.outs.at(0).n();
      NSMutableDictionary<MPSGraphTensor*, MPSGraphShapedType*>* feeds = [NSMutableDictionary dictionary];
      for (size_t i = 0; i < gb.placeholders.size(); ++i) {
        const u32* s = gb.in_shapes[i].data();
        feeds[gb.placeholders[i]] = [[MPSGraphShapedType alloc] initWithShape:GraphBuilder::shape4(s) dataType:MPSDataTypeFloat32];
        in_elems.push_back(size_t(s[0]) * s[1] * s[2] * s[3]);
      }
      const double t1 = wall_ms();
      graph_ms = t1 - t0;
      MPSGraphCompilationDescriptor* cd = [MPSGraphCompilationDescriptor new];
      if (o.opt_level >= 0) cd.optimizationLevel = o.opt_level == 0 ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
      cd.waitForCompilationCompletion = YES;
      exe_ = [gb.graph compileWithDevice:cx.gdev feeds:feeds targetTensors:@[ gb.out ] targetOperations:nil compilationDescriptor:cd];
      if (!exe_) throw std::runtime_error("metal: compileWithDevice failed for " + nm);
      compile_ms = wall_ms() - t1;
      // the executable takes its inputs in the order of feedTensors
      NSArray<MPSGraphTensor*>* ft = exe_.feedTensors;
      if (ft.count != gb.placeholders.size()) throw std::runtime_error("metal: feedTensors count differs from the runtime inputs of " + nm);
      order_.assign(gb.placeholders.size(), -1);
      for (NSUInteger k = 0; k < ft.count; ++k)
        for (size_t i = 0; i < gb.placeholders.size(); ++i)
          if (ft[k] == gb.placeholders[i]) order_[size_t(k)] = int(i);
      for (int v : order_)
        if (v < 0) throw std::runtime_error("metal: could not map feedTensors of " + nm);
      shapes_ = [NSMutableArray array];
      bufs_ = [NSMutableArray array];
      data_ = [NSMutableArray array];
      for (size_t i = 0; i < in_elems.size(); ++i) {
        NSArray<NSNumber*>* s = GraphBuilder::shape4(gb.in_shapes[i].data());
        [shapes_ addObject:s];
        id<MTLBuffer> b = [cx.dev newBufferWithLength:in_elems[i] * 4 options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("metal: newBufferWithLength failed");
        std::memset([b contents], 0, in_elems[i] * 4);
        [bufs_ addObject:b];
        [data_ addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:s dataType:MPSDataTypeFloat32]];
      }
      out_.resize(out_elems);
    }
  }
  // host pointer of runtime input i (shared memory: writing here is the upload)
  float* in_host(int i) { return static_cast<float*>([bufs_[NSUInteger(i)] contents]); }
  void upload(int i, const float* p) { std::memcpy(in_host(i), p, in_elems[size_t(i)] * 4); }
  void zero_input(int i) { std::memset(in_host(i), 0, in_elems[size_t(i)] * 4); }
  float* out_host() { return out_.data(); }
  // runs the graph and waits for it; the output is in out_host() afterwards
  void run() {
    @autoreleasepool {
      const double t0 = wall_ms();
      NSArray<MPSGraphTensorData*>* res = [exe_ runWithMTLCommandQueue:cx_.queue inputsArray:inputs() resultsArray:nil executionDescriptor:nil];
      const double t1 = wall_ms();
      fetch(res);
      ms_run = t1 - t0;
      ms_read = wall_ms() - t1;
    }
  }
  // start without waiting; wait() blocks until the output is in out_host()
  void run_async() {
    @autoreleasepool {
      if (!sem_) sem_ = dispatch_semaphore_create(0);
      MPSGraphExecutableExecutionDescriptor* ed = [MPSGraphExecutableExecutionDescriptor new];
      dispatch_semaphore_t sem = sem_;
      Engine* self = this;
      ed.completionHandler = ^(NSArray<MPSGraphTensorData*>* results, NSError* error) {
        if (error) self->async_error_ = std::string([[error localizedDescription] UTF8String]);
        else self->fetch(results);
        dispatch_semaphore_signal(sem);
      };
      ed.waitUntilCompleted = NO;
      [exe_ runAsyncWithMTLCommandQueue:cx_.queue inputsArray:inputs() resultsArray:nil executionDescriptor:ed];
    }
  }
  void wait() {
    dispatch_semaphore_wait(sem_, DISPATCH_TIME_FOREVER);
    if (!async_error_.empty()) throw std::runtime_error("metal: asynchronous run of " + name + " failed: " + async_error_);
  }

 private:
  Context& cx_;
  int io_;
  MPSGraphExecutable* exe_ = nil;
  std::vector<int> order_;
  NSMutableArray<NSArray<NSNumber*>*>* shapes_ = nil;
  NSMutableArray<id<MTLBuffer>>* bufs_ = nil;
  NSMutableArray<MPSGraphTensorData*>* data_ = nil;
  std::vector<float> out_;
  dispatch_semaphore_t sem_ = nil;
  std::string async_error_;

  NSArray<MPSGraphTensorData*>* inputs() {
    NSMutableArray<MPSGraphTensorData*>* a = [NSMutableArray arrayWithCapacity:order_.size()];
    for (int i : order_) {
      if (io_ == 0) {
        NSData* d = [NSData dataWithBytes:in_host(i) length:in_elems[size_t(i)] * 4];
        [a addObject:[[MPSGraphTensorData alloc] initWithDevice:cx_.gdev data:d shape:shapes_[NSUInteger(i)] dataType:MPSDataTypeFloat32]];
      } else {
        [a addObject:data_[NSUInteger(i)]];
      }
    }
    return a;
  }
  void fetch(NSArray<MPSGraphTensorData*>* res) {
    if (res.count != 1) throw std::runtime_error("metal: " + name + " returned " + std::to_string(res.count) + " results");
    [[res[0] mpsndarray] readBytes:out_.data() strideBytes:nil];
  }
};

}  // namespace rvcn::metal
