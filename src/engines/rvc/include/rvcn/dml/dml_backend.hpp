// rvc-native: DirectML backend for dml::Graph (ir.hpp).  Windows only.
// DirectML is used as a library of tensor operators only: every node of the graph becomes one
// IDMLOperator (IDMLDevice::CreateOperator), the whole graph is compiled once
// (IDMLDevice1::CompileGraph) and then run as
//   upload inputs -> one RecordDispatch -> read the output back.
// No ONNX, no ONNX Runtime.  Clean-room; written against DirectML.h (microsoft/DirectX-Headers, MIT).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "dml_api.hpp"
#include "ir.hpp"

namespace rvcn::dml {

inline void chk(HRESULT hr, const char* what) {
  if (FAILED(hr)) {
    char b[160];
    std::snprintf(b, sizeof b, "%s failed (HRESULT 0x%08lx)", what, static_cast<unsigned long>(hr));
    throw std::runtime_error(b);
  }
}
template <class T>
void release(T*& p) {
  if (p) p->Release();
  p = nullptr;
}
inline double qpc_ms() {
  static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
  LARGE_INTEGER c;
  QueryPerformanceCounter(&c);
  return double(c.QuadPart) * 1000.0 / double(f.QuadPart);
}

// IDMLDispatchable::GetBindingProperties returns a struct by value.  With the MSVC ABI the hidden
// return pointer follows `this`; GCC-style member calls order it differently, so call the vtable
// slot through an explicit C signature (same remedy as mingw's WIDL_EXPLICIT_AGGREGATE_RETURNS).
// Slot: IUnknown 3 + IDMLObject 4 + IDMLDeviceChild 1 = index 8.
inline DML_BINDING_PROPERTIES binding_properties(IDMLDispatchable* d) {
  using Fn = DML_BINDING_PROPERTIES* (STDMETHODCALLTYPE*)(IDMLDispatchable*, DML_BINDING_PROPERTIES*);
  void** vtbl = *reinterpret_cast<void***>(d);
  DML_BINDING_PROPERTIES r{};
  reinterpret_cast<Fn>(vtbl[8])(d, &r);
  return r;
}

// ------------------------------------------------------------------------------------------------
// D3D12 + DirectML device on one adapter
// ------------------------------------------------------------------------------------------------
struct Device {
  ID3D12Device* d3d = nullptr;
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  ID3D12Fence* fence = nullptr;
  HANDLE event = nullptr;
  UINT64 fence_value = 0;
  IDMLDevice1* dml = nullptr;
  IDMLCommandRecorder* recorder = nullptr;
  std::string adapter_name, dll_path;
  unsigned max_feature_level = 0;
  double dedicated_mib = 0;
  IDXGIAdapter3* adapter3 = nullptr;

  // video memory currently used by this process on the adapter (local segment group), MiB; < 0 if unavailable
  double video_mem_mib() const {
    DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
    if (!adapter3 || FAILED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mi))) return -1.0;
    return double(mi.CurrentUsage) / 1048576.0;
  }

  // adapter: substring of the DXGI adapter description (e.g. "Radeon"); software adapters are skipped
  // index >= 0: instead of the name, take the index-th hardware adapter in DXGI enumeration order
  explicit Device(const std::string& adapter, int index = -1) {
    HMODULE mod = LoadLibraryA("DirectML.dll");
    if (!mod) throw std::runtime_error("DirectML.dll not found");
    char path[MAX_PATH] = {};
    GetModuleFileNameA(mod, path, MAX_PATH);
    dll_path = path;
    using Create1 = HRESULT(WINAPI*)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, DML_FEATURE_LEVEL, REFIID, void**);
    Create1 create1 = reinterpret_cast<Create1>(reinterpret_cast<void*>(GetProcAddress(mod, "DMLCreateDevice1")));
    if (!create1) throw std::runtime_error("DMLCreateDevice1 not exported by DirectML.dll");

    IDXGIFactory1* fac = nullptr;
    chk(CreateDXGIFactory1(IID_PPV_ARGS(&fac)), "CreateDXGIFactory1");
    IDXGIAdapter1* ad = nullptr;
    IDXGIAdapter1* pick = nullptr;
    int hw_seen = 0;
    for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
      DXGI_ADAPTER_DESC1 d;
      ad->GetDesc1(&d);
      char name[256] = {};
      WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, 255, nullptr, nullptr);
      const bool software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
      const bool match = index >= 0 ? (!software && hw_seen == index) : std::string(name).find(adapter) != std::string::npos;
      hw_seen += !software;
      if (!pick && !software && match) {
        pick = ad;
        adapter_name = name;
        dedicated_mib = double(d.DedicatedVideoMemory) / 1048576.0;
      } else {
        ad->Release();
      }
    }
    fac->Release();
    if (!pick) throw std::runtime_error(index >= 0 ? "no hardware DXGI adapter with index " + std::to_string(index) : "no DXGI adapter matches '" + adapter + "'");
    HRESULT hr = D3D12CreateDevice(pick, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d));
    pick->QueryInterface(IID_PPV_ARGS(&adapter3));
    pick->Release();
    chk(hr, "D3D12CreateDevice");
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    chk(d3d->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    chk(d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)), "CreateCommandAllocator");
    chk(d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&list)),
        "CreateCommandList");
    slot_alloc_[0] = alloc;
    slot_list_[0] = list;
    chk(d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    event = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    {
      const HRESULT hr_dml = create1(d3d, DML_CREATE_DEVICE_FLAG_NONE, DML_FEATURE_LEVEL_2_1, IID_PPV_ARGS(&dml));
      // DXGI_ERROR_UNSUPPORTED: the loaded DirectML.dll is older than the feature level asked for (the one in Windows 10 is)
      if (hr_dml == DXGI_ERROR_UNSUPPORTED)
        throw std::runtime_error(
            "DMLCreateDevice1 failed (HRESULT 0x887a0004): the DirectML.dll of this Windows is too old (" + dll_path +
            "). On Windows 10, put a newer DirectML.dll next to vcclient-server.exe (see \"Using a GPU\" in the README), "
            "or choose the CPU backend.");
      chk(hr_dml, "DMLCreateDevice1");
    }
    chk(dml->CreateCommandRecorder(IID_PPV_ARGS(&recorder)), "CreateCommandRecorder");
    DML_FEATURE_LEVEL req[] = {DML_FEATURE_LEVEL_2_1, DML_FEATURE_LEVEL_3_0, DML_FEATURE_LEVEL_3_1, DML_FEATURE_LEVEL_4_0,
                               DML_FEATURE_LEVEL_4_1, DML_FEATURE_LEVEL_5_0, DML_FEATURE_LEVEL_5_1, DML_FEATURE_LEVEL_5_2,
                               DML_FEATURE_LEVEL_6_0, DML_FEATURE_LEVEL_6_1, DML_FEATURE_LEVEL_6_2, DML_FEATURE_LEVEL_6_3,
                               DML_FEATURE_LEVEL_6_4};
    DML_FEATURE_QUERY_FEATURE_LEVELS q{UINT(sizeof(req) / sizeof(req[0])), req};
    DML_FEATURE_DATA_FEATURE_LEVELS fl{};
    if (SUCCEEDED(dml->CheckFeatureSupport(DML_FEATURE_FEATURE_LEVELS, sizeof(q), &q, sizeof(fl), &fl)))
      max_feature_level = unsigned(fl.MaxSupportedFeatureLevel);
    // The graphs use operators of feature level 5.1 (GELU).  With an older DirectML.dll (the one in older versions of
    // Windows 11) the device is created, and building the graph then fails in CreateOperator with E_INVALIDARG: say why here
    if (max_feature_level != 0 && max_feature_level < unsigned(DML_FEATURE_LEVEL_5_1)) {
      char b[32];
      std::snprintf(b, sizeof b, "%u.%u", max_feature_level >> 12, (max_feature_level >> 8) & 15u);
      throw std::runtime_error("the DirectML.dll of this Windows is too old (" + dll_path + "): it supports DirectML feature level " + b +
                               ", and 5.1 or later is needed. Put a newer DirectML.dll next to vcclient-server.exe (see \"Using a GPU\" in "
                               "the README), or choose the CPU backend.");
    }
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() {
    release(adapter3);
    release(recorder);
    release(dml);
    if (event) CloseHandle(event);
    release(fence);
    for (int i = 0; i < kSlots; ++i) {
      release(slot_list_[i]);
      release(slot_alloc_[i]);
    }
    release(queue);
    release(d3d);
  }

  ID3D12Resource* buffer(UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size < 256 ? 256 : size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ID3D12Resource* r = nullptr;
    chk(d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&r)),
        "CreateCommittedResource");
    return r;
  }
  void transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    list->ResourceBarrier(1, &b);
  }
  // closes and submits the command list, waits for the GPU, and reopens the list
  void submit_wait(bool spin = false) { wait(submit(), spin); }
  // closes and submits the open command list without waiting; returns the fence value that marks its completion.
  // Recording continues on another list (kSlots allocator/list pairs are rotated; a slot is reused only after
  // its previous submission has completed).
  UINT64 submit() {
    chk(list->Close(), "CommandList::Close");
    ID3D12CommandList* l[] = {list};
    queue->ExecuteCommandLists(1, l);
    ++fence_value;
    chk(queue->Signal(fence, fence_value), "Signal");
    slot_fence_[cur_] = fence_value;
    rotate();
    return fence_value;
  }
  // Moves on to the next slot that is not pending (a list that is replayed keeps its slot for good).
  void rotate() {
    int next = cur_, tried = 0;
    do {
      if (++tried > kSlots) throw std::runtime_error("command list slots exhausted");
      next = (next + 1) % kSlots;
    } while (slot_pending(next));
    cur_ = next;
    if (!slot_alloc_[cur_]) {
      chk(d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slot_alloc_[cur_])), "CreateCommandAllocator");
      chk(d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slot_alloc_[cur_], nullptr, IID_PPV_ARGS(&slot_list_[cur_])),
          "CreateCommandList");
    } else {
      wait(slot_fence_[cur_], false);
      chk(slot_alloc_[cur_]->Reset(), "CommandAllocator::Reset");
      chk(slot_list_[cur_]->Reset(slot_alloc_[cur_], nullptr), "CommandList::Reset");
    }
    alloc = slot_alloc_[cur_];
    list = slot_list_[cur_];
  }
  // Pre-recording: finish() closes the open list and keeps it pending (recording continues on another list);
  // execute_pending() submits all pending lists in order and returns the fence value of their completion.
  // Command lists do not depend on the contents of the upload buffers, so they can be recorded ahead of time
  // (e.g. right after the previous call) and executed as soon as the next input has been written.
  void finish() {
    if (n_pending_ >= kSlots - 1) throw std::runtime_error("finish: too many pending command lists");
    chk(list->Close(), "CommandList::Close");
    pending_[n_pending_] = list;
    pending_slot_[n_pending_++] = cur_;
    rotate();
  }
  // keep = true leaves the lists pending, so the same closed lists can be executed again by the next call
  // (record once, replay every call); their slots stay reserved until drop_pending().
  UINT64 execute_pending(bool keep = false) {
    if (n_pending_ == 0) return fence_value;
    queue->ExecuteCommandLists(UINT(n_pending_), pending_);
    ++fence_value;
    chk(queue->Signal(fence, fence_value), "Signal");
    for (int i = 0; i < n_pending_; ++i) slot_fence_[pending_slot_[i]] = fence_value;
    if (!keep) n_pending_ = 0;
    return fence_value;
  }
  void drop_pending() { n_pending_ = 0; }
  int pending() const { return n_pending_; }
  bool slot_pending(int slot) const {
    for (int i = 0; i < n_pending_; ++i)
      if (pending_slot_[i] == slot) return true;
    return false;
  }
  void wait(UINT64 value, bool spin = false) {
    if (spin) {
      while (fence->GetCompletedValue() < value) _mm_pause();
    } else if (fence->GetCompletedValue() < value) {
      chk(fence->SetEventOnCompletion(value, event), "SetEventOnCompletion");
      WaitForSingleObject(event, INFINITE);
    }
    if (fence->GetCompletedValue() == UINT64_MAX) chk(d3d->GetDeviceRemovedReason(), "device removed");
    chk(dml->GetDeviceRemovedReason(), "DirectML device removed");
  }

  static constexpr int kSlots = 8;
  ID3D12CommandAllocator* slot_alloc_[kSlots] = {};
  ID3D12GraphicsCommandList* slot_list_[kSlots] = {};
  UINT64 slot_fence_[kSlots] = {};
  int cur_ = 0;
  ID3D12CommandList* pending_[kSlots] = {};
  int pending_slot_[kSlots] = {};
  int n_pending_ = 0;
};

// ------------------------------------------------------------------------------------------------
// Graph -> DirectML operators and edges
// ------------------------------------------------------------------------------------------------
struct Emitted {
  struct In {
    bool owned;     // DML_TENSOR_FLAG_OWNED_BY_DML: bound at initialisation only
    bool fixed;     // constant bound as an ordinary input (uploaded once into its own buffer)
    UINT64 bytes;   // tensor size in bytes (multiple of 4)
    UINT64 offset;  // offset in the constant blob (owned), the fixed blob, or the input buffer (runtime)
    UINT elems;
  };
  DML_TENSOR_DATA_TYPE dt;
  std::vector<In> inputs;
  std::vector<uint8_t> blob;  // owned constants, already in `dt`
  std::vector<uint8_t> fblob; // fixed constants, already in `dt`
  UINT64 in_bytes = 0;        // runtime input buffer size
  std::vector<IDMLOperator*> ops;
  std::vector<DML_INPUT_GRAPH_EDGE_DESC> e_in;
  std::vector<DML_INTERMEDIATE_GRAPH_EDGE_DESC> e_mid;
  std::vector<DML_OUTPUT_GRAPH_EDGE_DESC> e_out;
  UINT out_elems = 0;

  Emitted(IDMLDevice* dev, const Graph& g, bool fp16)
      : dt(fp16 ? DML_TENSOR_DATA_TYPE_FLOAT16 : DML_TENSOR_DATA_TYPE_FLOAT32), dev_(dev) {
    if (g.outs.size() != 1) throw std::runtime_error("exactly one graph output is supported");
    const double t_start = qpc_ms();
    {  // the two constant blobs are sized once (growing them tensor by tensor would copy the weights several times)
      UINT64 nb = 0, nf = 0;
      for (const auto& gi : g.inputs)
        if (gi.owned || gi.fixed) {
          UINT64& n = gi.owned ? nb : nf;
          n = align(n, 256) + align(UINT64(gi.n()) * elem(), 4);
        }
      blob.reserve(size_t(nb));
      fblob.reserve(size_t(nf));
    }
    for (const auto& gi : g.inputs) {
      In in{};
      in.owned = gi.owned;
      in.fixed = gi.fixed;
      in.elems = gi.n();
      in.bytes = align(UINT64(in.elems) * elem(), 4);
      if (gi.owned || gi.fixed) {
        std::vector<uint8_t>& bl = gi.owned ? blob : fblob;
        in.offset = align(bl.size(), 256);
        const float* data = g.cdata.data() + gi.offset;
        if (!fp16) {  // appended directly (not zero-filled first): in.bytes == elems * 4
          bl.resize(size_t(in.offset), 0);
          const uint8_t* d = reinterpret_cast<const uint8_t*>(data);
          bl.insert(bl.end(), d, d + size_t(in.elems) * 4);
        } else {
          bl.resize(size_t(in.offset + in.bytes), 0);
          uint16_t* h = reinterpret_cast<uint16_t*>(bl.data() + in.offset);
          for (UINT i = 0; i < in.elems; ++i) h[i] = uint16_t(_cvtss_sh(data[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
      } else {
        in.offset = align(in_bytes, 256);
        in_bytes = in.offset + in.bytes;
      }
      inputs.push_back(in);
    }
    ms_consts = qpc_ms() - t_start;
    for (const Node& n : g.nodes) emit(n);
    e_out.push_back({UINT(g.outs[0].node), 0, 0, nullptr});
    out_elems = g.outs[0].n();
    ms_ops = qpc_ms() - t_start - ms_consts;
  }
  double ms_consts = 0, ms_ops = 0;  // copying the constants into the blobs; creating the operators
  Emitted(const Emitted&) = delete;
  Emitted& operator=(const Emitted&) = delete;
  ~Emitted() {
    for (auto*& o : ops) release(o);
  }
  UINT elem() const { return dt == DML_TENSOR_DATA_TYPE_FLOAT16 ? 2 : 4; }
  static UINT64 align(UINT64 v, UINT64 a) { return (v + a - 1) / a * a; }

 private:
  IDMLDevice* dev_;
  struct TD {
    DML_BUFFER_TENSOR_DESC b{};
    DML_TENSOR_DESC t{};
    UINT sz[4], st[4];
    TD() = default;
    TD(const TD&) = delete;
    TD& operator=(const TD&) = delete;
  };
  void fill(TD& d, const u32* sz, const u32* st = nullptr, bool owned = false) {
    for (int i = 0; i < 4; ++i) {
      d.sz[i] = sz[i];
      d.st[i] = st ? st[i] : 0;
    }
    // minimum implied size, rounded up to 4 bytes (the rule of DMLCalcBufferTensorSize in the DirectML docs)
    UINT64 n;
    if (!st) {
      n = UINT64(sz[0]) * sz[1] * sz[2] * sz[3];
    } else {
      n = 1;
      for (int i = 0; i < 4; ++i) n += UINT64(sz[i] - 1) * st[i];
    }
    d.b.DataType = dt;
    d.b.Flags = owned ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE;
    d.b.DimensionCount = 4;
    d.b.Sizes = d.sz;
    d.b.Strides = st ? d.st : nullptr;
    d.b.TotalTensorSizeInBytes = align(n * elem(), 4);
    d.b.GuaranteedBaseOffsetAlignment = 0;
    d.t.Type = DML_TENSOR_TYPE_BUFFER;
    d.t.Desc = &d.b;
  }
  void fill(TD& d, const X& x) { fill(d, x.sz, x.has_st ? x.st : nullptr, x.owned); }
  struct Fused {
    DML_OPERATOR_DESC od{};
    DML_ACTIVATION_LEAKY_RELU_OPERATOR_DESC l{};
    DML_ACTIVATION_TANH_OPERATOR_DESC t{};
    DML_ACTIVATION_SIGMOID_OPERATOR_DESC s{};
    DML_ACTIVATION_RELU_OPERATOR_DESC r{};
    bool on = true;
    Fused(Act a, float alpha) {
      l.Alpha = alpha;
      switch (a) {
        case Act::LRelu: od = {DML_OPERATOR_ACTIVATION_LEAKY_RELU, &l}; break;
        case Act::Tanh: od = {DML_OPERATOR_ACTIVATION_TANH, &t}; break;
        case Act::Sigmoid: od = {DML_OPERATOR_ACTIVATION_SIGMOID, &s}; break;
        case Act::Relu: od = {DML_OPERATOR_ACTIVATION_RELU, &r}; break;
        default: on = false;
      }
    }
    Fused(const Fused&) = delete;
    const DML_OPERATOR_DESC* ptr() const { return on ? &od : nullptr; }
  };
  void create(DML_OPERATOR_TYPE type, const void* desc, const Node& n) {
    const DML_OPERATOR_DESC od{type, desc};
    IDMLOperator* op = nullptr;
    HRESULT hr = dev_->CreateOperator(&od, IID_PPV_ARGS(&op));
    if (FAILED(hr)) {
      char b[160];
      std::snprintf(b, sizeof b, "CreateOperator(DML type %d, ir op %d, node %d) failed (HRESULT 0x%08lx)", int(type), int(n.op),
                    int(ops.size()), static_cast<unsigned long>(hr));
      throw std::runtime_error(b);
    }
    const UINT me = UINT(ops.size());
    ops.push_back(op);
    // operator input slot i is n.in[i] (slots of optional inputs that are not given stay unconnected)
    for (int i = 0; i < n.nin; ++i) {
      const X& x = n.in[i];
      if (!x.valid) continue;
      if (x.node < 0) e_in.push_back({x.index, me, UINT(i), nullptr});
      else e_mid.push_back({UINT(x.node), 0, me, UINT(i), nullptr});
    }
  }
  void emit(const Node& n) {
    TD t0, t1, t2, t3, to;
    fill(t0, n.in[0]);
    if (n.nin > 1 && n.in[1].valid) fill(t1, n.in[1]);
    if (n.nin > 2 && n.in[2].valid) fill(t2, n.in[2]);
    if (n.nin > 3 && n.in[3].valid) fill(t3, n.in[3]);
    fill(to, n.osz);
    switch (n.op) {
      case Op::Conv: {
        const UINT strides[2] = {n.stride_h, n.stride}, dils[2] = {1, n.dil}, sp[2] = {n.pad_t, n.pad_l},
                   ep[2] = {n.pad_b, n.pad_r}, op[2] = {0, 0};
        Fused fa(n.act, n.alpha);
        DML_CONVOLUTION_OPERATOR_DESC d{};
        d.InputTensor = &t0.t;
        d.FilterTensor = &t1.t;
        d.BiasTensor = n.nin > 2 ? &t2.t : nullptr;
        d.OutputTensor = &to.t;
        d.Mode = DML_CONVOLUTION_MODE_CROSS_CORRELATION;
        d.Direction = n.transposed ? DML_CONVOLUTION_DIRECTION_BACKWARD : DML_CONVOLUTION_DIRECTION_FORWARD;
        d.DimensionCount = 2;
        d.Strides = strides;
        d.Dilations = dils;
        d.StartPadding = sp;
        d.EndPadding = ep;
        d.OutputPadding = op;
        d.GroupCount = n.groups;
        d.FusedActivation = fa.ptr();
        create(DML_OPERATOR_CONVOLUTION, &d, n);
        break;
      }
      case Op::Add: {
        DML_ELEMENT_WISE_ADD_OPERATOR_DESC d{&t0.t, &t1.t, &to.t};
        create(DML_OPERATOR_ELEMENT_WISE_ADD, &d, n);
        break;
      }
      case Op::Sub: {
        DML_ELEMENT_WISE_SUBTRACT_OPERATOR_DESC d{&t0.t, &t1.t, &to.t};
        create(DML_OPERATOR_ELEMENT_WISE_SUBTRACT, &d, n);
        break;
      }
      case Op::Mul: {
        DML_ELEMENT_WISE_MULTIPLY_OPERATOR_DESC d{&t0.t, &t1.t, &to.t};
        create(DML_OPERATOR_ELEMENT_WISE_MULTIPLY, &d, n);
        break;
      }
      case Op::Div: {
        DML_ELEMENT_WISE_DIVIDE_OPERATOR_DESC d{&t0.t, &t1.t, &to.t};
        create(DML_OPERATOR_ELEMENT_WISE_DIVIDE, &d, n);
        break;
      }
      case Op::Scale: {
        const DML_SCALE_BIAS sb{n.s, n.bias};
        DML_ELEMENT_WISE_IDENTITY_OPERATOR_DESC d{&t0.t, &to.t, &sb};
        create(DML_OPERATOR_ELEMENT_WISE_IDENTITY, &d, n);
        break;
      }
      case Op::Exp: {
        DML_ELEMENT_WISE_EXP_OPERATOR_DESC d{&t0.t, &to.t, nullptr};
        create(DML_OPERATOR_ELEMENT_WISE_EXP, &d, n);
        break;
      }
      case Op::Abs: {
        DML_ELEMENT_WISE_ABS_OPERATOR_DESC d{&t0.t, &to.t, nullptr};
        create(DML_OPERATOR_ELEMENT_WISE_ABS, &d, n);
        break;
      }
      case Op::Sign: {
        DML_ELEMENT_WISE_SIGN_OPERATOR_DESC d{&t0.t, &to.t};
        create(DML_OPERATOR_ELEMENT_WISE_SIGN, &d, n);
        break;
      }
      case Op::Log: {
        DML_ELEMENT_WISE_LOG_OPERATOR_DESC d{&t0.t, &to.t, nullptr};
        create(DML_OPERATOR_ELEMENT_WISE_LOG, &d, n);
        break;
      }
      case Op::Floor: {
        DML_ELEMENT_WISE_FLOOR_OPERATOR_DESC d{&t0.t, &to.t, nullptr};
        create(DML_OPERATOR_ELEMENT_WISE_FLOOR, &d, n);
        break;
      }
      case Op::Sin: {
        DML_ELEMENT_WISE_SIN_OPERATOR_DESC d{&t0.t, &to.t, nullptr};
        create(DML_OPERATOR_ELEMENT_WISE_SIN, &d, n);
        break;
      }
      case Op::Round: {
        DML_ELEMENT_WISE_ROUND_OPERATOR_DESC d{&t0.t, &to.t, DML_ROUNDING_MODE_HALVES_TO_NEAREST_EVEN};
        create(DML_OPERATOR_ELEMENT_WISE_ROUND, &d, n);
        break;
      }
      case Op::Clip: {
        DML_ELEMENT_WISE_CLIP_OPERATOR_DESC d{&t0.t, &to.t, nullptr, n.s, n.bias};
        create(DML_OPERATOR_ELEMENT_WISE_CLIP, &d, n);
        break;
      }
      case Op::LRelu: {
        DML_ACTIVATION_LEAKY_RELU_OPERATOR_DESC d{&t0.t, &to.t, n.alpha};
        create(DML_OPERATOR_ACTIVATION_LEAKY_RELU, &d, n);
        break;
      }
      case Op::Gemm: {
        DML_GEMM_OPERATOR_DESC d{};
        d.ATensor = &t0.t;
        d.BTensor = &t1.t;
        d.CTensor = n.nin > 2 ? &t2.t : nullptr;
        d.OutputTensor = &to.t;
        d.TransA = n.ta ? DML_MATRIX_TRANSFORM_TRANSPOSE : DML_MATRIX_TRANSFORM_NONE;
        d.TransB = n.tb ? DML_MATRIX_TRANSFORM_TRANSPOSE : DML_MATRIX_TRANSFORM_NONE;
        d.Alpha = n.alpha;
        d.Beta = 1.f;
        Fused fa(n.act, 0.f);
        d.FusedActivation = fa.ptr();
        create(DML_OPERATOR_GEMM, &d, n);
        break;
      }
      case Op::ReduceMax:
      case Op::ReduceSum: {
        const UINT axes[1] = {3};
        DML_REDUCE_OPERATOR_DESC d{n.op == Op::ReduceMax ? DML_REDUCE_FUNCTION_MAX : DML_REDUCE_FUNCTION_SUM, &t0.t, &to.t, 1,
                                   axes};
        create(DML_OPERATOR_REDUCE, &d, n);
        break;
      }
      case Op::Slice: {
        UINT off[4] = {0, 0, 0, 0};
        const UINT str[4] = {1, 1, 1, 1};
        off[n.axis] = n.offset;
        DML_SLICE_OPERATOR_DESC d{&t0.t, &to.t, 4, off, n.osz, str};
        create(DML_OPERATOR_SLICE, &d, n);
        break;
      }
      case Op::Join: {
        const DML_TENSOR_DESC in[2] = {t0.t, t1.t};
        DML_JOIN_OPERATOR_DESC d{2, in, &to.t, n.axis};
        create(DML_OPERATOR_JOIN, &d, n);
        break;
      }
      case Op::Pad: {
        const UINT sp[4] = {0, 0, 0, n.before}, ep[4] = {0, 0, 0, n.after};
        DML_PADDING_OPERATOR_DESC d{&t0.t, &to.t, DML_PADDING_MODE_CONSTANT, 0.f, 4, sp, ep};
        create(DML_OPERATOR_PADDING, &d, n);
        break;
      }
      case Op::Norm: {
        const UINT axes[1] = {n.axis};
        DML_MEAN_VARIANCE_NORMALIZATION1_OPERATOR_DESC d{};
        d.InputTensor = &t0.t;
        d.ScaleTensor = &t1.t;
        d.BiasTensor = &t2.t;
        d.OutputTensor = &to.t;
        d.AxisCount = 1;
        d.Axes = axes;
        d.NormalizeVariance = TRUE;
        d.Epsilon = n.eps;
        d.FusedActivation = nullptr;
        create(DML_OPERATOR_MEAN_VARIANCE_NORMALIZATION1, &d, n);
        break;
      }
      case Op::Gelu: {
        DML_ACTIVATION_GELU_OPERATOR_DESC d{&t0.t, &to.t};
        create(DML_OPERATOR_ACTIVATION_GELU, &d, n);
        break;
      }
      case Op::Gru: {
        // f = sigmoid, g = tanh, for the forward and then the backward direction
        DML_ACTIVATION_SIGMOID_OPERATOR_DESC sg{};
        DML_ACTIVATION_TANH_OPERATOR_DESC th{};
        const DML_OPERATOR_DESC acts[4] = {{DML_OPERATOR_ACTIVATION_SIGMOID, &sg}, {DML_OPERATOR_ACTIVATION_TANH, &th},
                                           {DML_OPERATOR_ACTIVATION_SIGMOID, &sg}, {DML_OPERATOR_ACTIVATION_TANH, &th}};
        DML_GRU_OPERATOR_DESC d{};
        d.InputTensor = &t0.t;
        d.WeightTensor = &t1.t;
        d.RecurrenceTensor = &t2.t;
        d.BiasTensor = &t3.t;
        d.HiddenInitTensor = nullptr;
        d.SequenceLengthsTensor = nullptr;
        d.OutputSequenceTensor = &to.t;
        d.OutputSingleTensor = nullptr;
        d.ActivationDescCount = 4;
        d.ActivationDescs = acts;
        d.Direction = DML_RECURRENT_NETWORK_DIRECTION_BIDIRECTIONAL;
        d.LinearBeforeReset = TRUE;
        create(DML_OPERATOR_GRU, &d, n);
        break;
      }
    }
  }
};

// ------------------------------------------------------------------------------------------------
// Compiled graph: resources, bindings, execution
// ------------------------------------------------------------------------------------------------
class Runner {
 public:
  double ms_compile = 0, ms_init = 0;           // CompileGraph / upload constants + initialise
  double gpu_ms[3] = {0, 0, 0};                 // last run: copy-in, dispatch, copy-out (GPU timestamps)
  UINT64 persistent_bytes = 0, temporary_bytes = 0, const_bytes = 0, fixed_bytes = 0;
  UINT n_nodes = 0;

  Runner(Device& dv, Emitted& g) : dv_(dv), elem_(g.elem()) {
    n_nodes = UINT(g.ops.size());
    const_bytes = g.blob.size();
    // ---- compile ----
    double t0 = qpc_ms();
    {
      std::vector<DML_OPERATOR_GRAPH_NODE_DESC> nd(g.ops.size());
      std::vector<DML_GRAPH_NODE_DESC> nodes(g.ops.size());
      for (size_t i = 0; i < g.ops.size(); ++i) {
        nd[i] = {g.ops[i], nullptr};
        nodes[i] = {DML_GRAPH_NODE_TYPE_OPERATOR, &nd[i]};
      }
      std::vector<DML_GRAPH_EDGE_DESC> ein(g.e_in.size()), emid(g.e_mid.size()), eout(g.e_out.size());
      for (size_t i = 0; i < ein.size(); ++i) ein[i] = {DML_GRAPH_EDGE_TYPE_INPUT, &g.e_in[i]};
      for (size_t i = 0; i < emid.size(); ++i) emid[i] = {DML_GRAPH_EDGE_TYPE_INTERMEDIATE, &g.e_mid[i]};
      for (size_t i = 0; i < eout.size(); ++i) eout[i] = {DML_GRAPH_EDGE_TYPE_OUTPUT, &g.e_out[i]};
      DML_GRAPH_DESC gd{};
      gd.InputCount = UINT(g.inputs.size());
      gd.OutputCount = 1;
      gd.NodeCount = UINT(nodes.size());
      gd.Nodes = nodes.data();
      gd.InputEdgeCount = UINT(ein.size());
      gd.InputEdges = ein.data();
      gd.OutputEdgeCount = UINT(eout.size());
      gd.OutputEdges = eout.data();
      gd.IntermediateEdgeCount = UINT(emid.size());
      gd.IntermediateEdges = emid.data();
      chk(dv.dml->CompileGraph(&gd, DML_EXECUTION_FLAG_NONE, IID_PPV_ARGS(&op_)), "IDMLDevice1::CompileGraph");
    }
    ms_compile = qpc_ms() - t0;
    t0 = qpc_ms();
    // ---- initialise (constants move into DirectML's persistent resource) ----
    IDMLCompiledOperator* ops[1] = {op_};
    IDMLOperatorInitializer* init = nullptr;
    chk(dv.dml->CreateOperatorInitializer(1, ops, IID_PPV_ARGS(&init)), "CreateOperatorInitializer");
    const DML_BINDING_PROPERTIES pi = binding_properties(init), pe = binding_properties(op_);
    persistent_bytes = pe.PersistentResourceSize;
    temporary_bytes = pe.TemporaryResourceSize;
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = pi.RequiredDescriptorCount + pe.RequiredDescriptorCount + 1;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    chk(dv.d3d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)), "CreateDescriptorHeap");
    const UINT inc = dv.d3d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_CPU_DESCRIPTOR_HANDLE cpu0 = heap_->GetCPUDescriptorHandleForHeapStart();
    const D3D12_GPU_DESCRIPTOR_HANDLE gpu0 = heap_->GetGPUDescriptorHandleForHeapStart();
    const D3D12_RESOURCE_FLAGS UA = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const D3D12_RESOURCE_STATES S_UA = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    ID3D12Resource* c_up = nullptr;
    ID3D12Resource* c_gpu = nullptr;
    ID3D12Resource* init_tmp = nullptr;
    ID3D12Resource* f_up = nullptr;
    fixed_bytes = g.fblob.size();
    if (!g.fblob.empty()) {
      f_up = dv.buffer(g.fblob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* p = nullptr;
      chk(f_up->Map(0, nullptr, &p), "Map(fixed)");
      std::memcpy(p, g.fblob.data(), g.fblob.size());
      f_up->Unmap(0, nullptr);
      fixed_ = dv.buffer(g.fblob.size(), D3D12_HEAP_TYPE_DEFAULT, UA, D3D12_RESOURCE_STATE_COPY_DEST);
      dv.list->CopyBufferRegion(fixed_, 0, f_up, 0, g.fblob.size());
      dv.transition(fixed_, D3D12_RESOURCE_STATE_COPY_DEST, S_UA);
    }
    if (!g.blob.empty()) {
      c_up = dv.buffer(g.blob.size(), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
      void* p = nullptr;
      chk(c_up->Map(0, nullptr, &p), "Map(constants)");
      std::memcpy(p, g.blob.data(), g.blob.size());
      c_up->Unmap(0, nullptr);
      c_gpu = dv.buffer(g.blob.size(), D3D12_HEAP_TYPE_DEFAULT, UA, D3D12_RESOURCE_STATE_COPY_DEST);
      dv.list->CopyBufferRegion(c_gpu, 0, c_up, 0, g.blob.size());
      dv.transition(c_gpu, D3D12_RESOURCE_STATE_COPY_DEST, S_UA);
    }
    if (pe.PersistentResourceSize) persistent_ = dv.buffer(pe.PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT, UA, S_UA);
    if (pi.TemporaryResourceSize) init_tmp = dv.buffer(pi.TemporaryResourceSize, D3D12_HEAP_TYPE_DEFAULT, UA, S_UA);
    {
      DML_BINDING_TABLE_DESC bt{init, cpu0, gpu0, pi.RequiredDescriptorCount};
      IDMLBindingTable* tab = nullptr;
      chk(dv.dml->CreateBindingTable(&bt, IID_PPV_ARGS(&tab)), "CreateBindingTable(init)");
      std::vector<DML_BUFFER_BINDING> bb(g.inputs.size());
      for (size_t i = 0; i < bb.size(); ++i)
        bb[i] = g.inputs[i].owned ? DML_BUFFER_BINDING{c_gpu, g.inputs[i].offset, g.inputs[i].bytes}
                                  : DML_BUFFER_BINDING{nullptr, 0, 0};
      const DML_BUFFER_ARRAY_BINDING arr{UINT(bb.size()), bb.data()};
      const DML_BINDING_DESC in{DML_BINDING_TYPE_BUFFER_ARRAY, &arr};
      tab->BindInputs(1, &in);
      if (init_tmp) {
        const DML_BUFFER_BINDING b{init_tmp, 0, pi.TemporaryResourceSize};
        const DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
        tab->BindTemporaryResource(&d);
      }
      if (persistent_) {
        const DML_BUFFER_BINDING b{persistent_, 0, pe.PersistentResourceSize};
        const DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
        tab->BindOutputs(1, &d);
      }
      ID3D12DescriptorHeap* hs[] = {heap_};
      dv.list->SetDescriptorHeaps(1, hs);
      dv.recorder->RecordDispatch(dv.list, init, tab);
      dv.submit_wait();
      tab->Release();
    }
    release(init_tmp);
    release(c_gpu);
    release(c_up);
    release(f_up);
    init->Release();

    // ---- execution resources and bindings ----
    for (const auto& in : g.inputs)
      if (!in.owned && !in.fixed) rin_.push_back(in);
    in_bytes_ = g.in_bytes ? g.in_bytes : 256;
    out_elems_ = g.out_elems;
    out_bytes_ = Emitted::align(UINT64(out_elems_) * elem_, 4);
    up_ = dv.buffer(in_bytes_, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    in_ = dv.buffer(in_bytes_, D3D12_HEAP_TYPE_DEFAULT, UA, S_UA);
    out_ = dv.buffer(out_bytes_, D3D12_HEAP_TYPE_DEFAULT, UA, S_UA);
    rb_ = dv.buffer(out_bytes_, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ts_ = dv.buffer(256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (pe.TemporaryResourceSize) temp_ = dv.buffer(pe.TemporaryResourceSize, D3D12_HEAP_TYPE_DEFAULT, UA, S_UA);
    chk(up_->Map(0, nullptr, reinterpret_cast<void**>(&up_map_)), "Map(upload)");
    chk(rb_->Map(0, nullptr, reinterpret_cast<void**>(&rb_map_)), "Map(readback)");
    chk(ts_->Map(0, nullptr, reinterpret_cast<void**>(&ts_map_)), "Map(timestamps)");
    D3D12_QUERY_HEAP_DESC qd{};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = 4;
    if (SUCCEEDED(dv.d3d->CreateQueryHeap(&qd, IID_PPV_ARGS(&qheap_))) &&
        SUCCEEDED(dv.queue->GetTimestampFrequency(&ts_freq_)) && ts_freq_ > 0) {
      have_ts_ = true;
    }
    {
      DML_BINDING_TABLE_DESC bt{};
      bt.Dispatchable = op_;
      bt.CPUDescriptorHandle.ptr = cpu0.ptr + SIZE_T(pi.RequiredDescriptorCount) * inc;
      bt.GPUDescriptorHandle.ptr = gpu0.ptr + UINT64(pi.RequiredDescriptorCount) * inc;
      bt.SizeInDescriptors = pe.RequiredDescriptorCount;
      chk(dv.dml->CreateBindingTable(&bt, IID_PPV_ARGS(&table_)), "CreateBindingTable(exec)");
      std::vector<DML_BUFFER_BINDING> bb(g.inputs.size());
      std::vector<DML_BINDING_DESC> bd(g.inputs.size());
      for (size_t i = 0; i < bb.size(); ++i) {
        if (g.inputs[i].owned) {
          bd[i] = {DML_BINDING_TYPE_NONE, nullptr};
        } else if (g.inputs[i].fixed) {
          bb[i] = {fixed_, g.inputs[i].offset, g.inputs[i].bytes};
          bd[i] = {DML_BINDING_TYPE_BUFFER, &bb[i]};
        } else {
          bb[i] = {in_, g.inputs[i].offset, g.inputs[i].bytes};
          bd[i] = {DML_BINDING_TYPE_BUFFER, &bb[i]};
        }
      }
      table_->BindInputs(UINT(bd.size()), bd.data());
      if (temp_) {
        const DML_BUFFER_BINDING b{temp_, 0, pe.TemporaryResourceSize};
        const DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
        table_->BindTemporaryResource(&d);
      }
      if (persistent_) {
        const DML_BUFFER_BINDING b{persistent_, 0, pe.PersistentResourceSize};
        const DML_BINDING_DESC d{DML_BINDING_TYPE_BUFFER, &b};
        table_->BindPersistentResource(&d);
      }
      const DML_BUFFER_BINDING ob{out_, 0, out_bytes_};
      const DML_BINDING_DESC od{DML_BINDING_TYPE_BUFFER, &ob};
      table_->BindOutputs(1, &od);
    }
    ms_init = qpc_ms() - t0;
  }
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;
  ~Runner() {
    release(table_);
    release(qheap_);
    release(temp_);
    release(ts_);
    release(rb_);
    release(out_);
    release(in_);
    release(up_);
    release(persistent_);
    release(fixed_);
    release(heap_);
    release(op_);
  }

  size_t n_inputs() const { return rin_.size(); }
  UINT in_elems(size_t i) const { return rin_[i].elems; }
  UINT out_elems() const { return out_elems_; }
  bool fp16() const { return elem_ == 2; }
  bool have_timestamps() const { return have_ts_; }

  // copies runtime input i (fp32, NCHW order) into the mapped upload buffer, converting if the graph is fp16
  void set_input(size_t i, const float* src) {
    const size_t n = in_elems(i);
    uint8_t* dst = up_map_ + rin_[i].offset;
    if (elem_ == 4) {
      std::memcpy(dst, src, n * 4);
    } else {
      uint16_t* h = reinterpret_cast<uint16_t*>(dst);
      size_t k = 0;
      for (; k + 8 <= n; k += 8)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(h + k), _mm256_cvtps_ph(_mm256_loadu_ps(src + k), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      for (; k < n; ++k) h[k] = uint16_t(_cvtss_sh(src[k], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
  }
  float* input_map_f32(size_t i) { return elem_ == 4 ? reinterpret_cast<float*>(up_map_ + rin_[i].offset) : nullptr; }

  // upload -> dispatch -> read back, one command list, one wait
  void run(bool spin_wait) {
    record();
    dv_.submit_wait(spin_wait);
    collect();
  }
  // record() appends this graph's work to the open command list (several runners can share one submit);
  // collect() is called after Device::submit_wait.
  // src0: take runtime input 0 from that runner's output buffer on the GPU (same element type and size) instead
  // of the upload buffer; the source must be recorded earlier in the same list or already executed.
  // readback = false skips the copy of the output to the read-back buffer (get_output is then stale).
  // State feedback: after every dispatch, `elems` elements of the output starting at out_offset are copied on the
  // GPU into runtime input `input` (which is then no longer uploaded).  reset_state() makes the next record()
  // upload zeros into it instead.
  void set_feedback(size_t input, UINT out_offset, UINT elems) {
    if (elems != rin_[input].elems || out_offset + elems > out_elems_) throw std::runtime_error("set_feedback: size mismatch");
    fb_in_ = int(input);
    fb_off_ = out_offset;
    std::memset(up_map_ + rin_[input].offset, 0, size_t(elems) * elem_);
    fb_reset_ = true;
  }
  void reset_state() { fb_reset_ = true; }
  // Appends only the state clear to the open list (for callers that replay a pre-recorded list, which cannot change).
  void record_state_reset() {
    if (fb_in_ < 0) return;
    const Emitted::In& st = rin_[size_t(fb_in_)];
    dv_.transition(in_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    dv_.list->CopyBufferRegion(in_, st.offset, up_, st.offset, st.bytes);
    dv_.transition(in_, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fb_reset_ = false;
  }
  // Link: before every dispatch, runtime input `input` is filled on the GPU from `src`'s output buffer starting at
  // element src_offset (same element type).  `src` must be recorded earlier (same or an earlier submitted list).
  void add_link(size_t input, Runner* src, UINT src_offset) {
    if (src->elem_ != elem_ || src_offset + rin_[input].elems > src->out_elems_) throw std::runtime_error("add_link: mismatch");
    links_.push_back({input, src, src_offset});
  }
  void record(Runner* src0 = nullptr, bool readback = true) {
    ID3D12GraphicsCommandList* l = dv_.list;
    ID3D12DescriptorHeap* hs[] = {heap_};
    l->SetDescriptorHeaps(1, hs);
    const D3D12_RESOURCE_STATES S_UA = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    if (have_ts_) l->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    dv_.transition(in_, S_UA, D3D12_RESOURCE_STATE_COPY_DEST);
    if (fb_in_ < 0 || fb_reset_) {
      l->CopyBufferRegion(in_, 0, up_, 0, in_bytes_);
      fb_reset_ = false;
    } else {
      for (size_t i = 0; i < rin_.size(); ++i)
        if (int(i) != fb_in_) l->CopyBufferRegion(in_, rin_[i].offset, up_, rin_[i].offset, rin_[i].bytes);
    }
    if (src0) {
      if (src0->elem_ != elem_ || src0->out_elems_ != rin_[0].elems) throw std::runtime_error("record: GPU hand-off mismatch");
      dv_.transition(src0->out_, S_UA, D3D12_RESOURCE_STATE_COPY_SOURCE);
      l->CopyBufferRegion(in_, rin_[0].offset, src0->out_, 0, UINT64(rin_[0].elems) * elem_);
      dv_.transition(src0->out_, D3D12_RESOURCE_STATE_COPY_SOURCE, S_UA);
    }
    for (const Link& k : links_) {
      dv_.transition(k.src->out_, S_UA, D3D12_RESOURCE_STATE_COPY_SOURCE);
      l->CopyBufferRegion(in_, rin_[k.input].offset, k.src->out_, UINT64(k.src_offset) * elem_, UINT64(rin_[k.input].elems) * elem_);
      dv_.transition(k.src->out_, D3D12_RESOURCE_STATE_COPY_SOURCE, S_UA);
    }
    dv_.transition(in_, D3D12_RESOURCE_STATE_COPY_DEST, S_UA);
    if (have_ts_) l->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, 1);
    dv_.recorder->RecordDispatch(l, op_, table_);
    if (have_ts_) l->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    if (readback || fb_in_ >= 0) {
      dv_.transition(out_, S_UA, D3D12_RESOURCE_STATE_COPY_SOURCE);
      if (readback) l->CopyBufferRegion(rb_, 0, out_, 0, out_bytes_);
      if (fb_in_ >= 0) {
        dv_.transition(in_, S_UA, D3D12_RESOURCE_STATE_COPY_DEST);
        l->CopyBufferRegion(in_, rin_[size_t(fb_in_)].offset, out_, UINT64(fb_off_) * elem_, UINT64(rin_[size_t(fb_in_)].elems) * elem_);
        dv_.transition(in_, D3D12_RESOURCE_STATE_COPY_DEST, S_UA);
      }
      dv_.transition(out_, D3D12_RESOURCE_STATE_COPY_SOURCE, S_UA);
    }
    if (have_ts_) {
      l->EndQuery(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, 3);
      l->ResolveQueryData(qheap_, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, ts_, 0);
    }
  }
  void collect() {
    if (have_ts_) {
      const UINT64* t = reinterpret_cast<const UINT64*>(ts_map_);
      for (int i = 0; i < 3; ++i) gpu_ms[i] = double(t[i + 1] - t[i]) * 1000.0 / double(ts_freq_);
    }
  }
  // converts the read-back output to fp32
  void get_output(float* dst) const {
    if (elem_ == 4) {
      std::memcpy(dst, rb_map_, size_t(out_elems_) * 4);
    } else {
      const uint16_t* h = reinterpret_cast<const uint16_t*>(rb_map_);
      for (UINT i = 0; i < out_elems_; ++i) dst[i] = _cvtsh_ss(h[i]);
    }
  }

 private:
  Device& dv_;
  UINT elem_;
  IDMLCompiledOperator* op_ = nullptr;
  ID3D12DescriptorHeap* heap_ = nullptr;
  ID3D12Resource *persistent_ = nullptr, *fixed_ = nullptr, *temp_ = nullptr, *up_ = nullptr, *in_ = nullptr, *out_ = nullptr, *rb_ = nullptr,
                 *ts_ = nullptr;
  ID3D12QueryHeap* qheap_ = nullptr;
  IDMLBindingTable* table_ = nullptr;
  std::vector<Emitted::In> rin_;
  UINT64 in_bytes_ = 0, out_bytes_ = 0, ts_freq_ = 0;
  UINT out_elems_ = 0;
  uint8_t *up_map_ = nullptr, *rb_map_ = nullptr, *ts_map_ = nullptr;
  bool have_ts_ = false;
  struct Link {
    size_t input;
    Runner* src;
    UINT src_offset;
  };
  std::vector<Link> links_;
  int fb_in_ = -1;
  UINT fb_off_ = 0;
  bool fb_reset_ = false;
};

}  // namespace rvcn::dml
