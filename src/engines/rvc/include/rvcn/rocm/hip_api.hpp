// rvc-native: the HIP runtime (ROCm, AMD GPU) for the ROCm backend: the functions, the choice of the device, and the stream.  HIP is loaded at run time; nothing of ROCm is needed to build.
// Clean-room.
#pragma once
#include <dlfcn.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace rvcn::hiprt {

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class F>
void sym(void* lib, F& fn, const char* name) {
  fn = reinterpret_cast<F>(dlsym(lib, name));
  if (!fn) throw std::runtime_error(std::string("ROCm: function not found: ") + name);
}

// WSL2: the GPU is behind /dev/dxg; ROCm before 7.13 only looks there when it is told to.  Call before loading HIP.
inline void prepare_environment() {
  if (access("/dev/dxg", F_OK) == 0 && access("/dev/kfd", F_OK) != 0) setenv("HSA_ENABLE_DXG_DETECTION", "1", 0);
}

// Opens the first of `names` that can be loaded: by the loader's own search, in $ROCM_PATH/lib, in /opt/rocm/lib.
// Null, with the reasons in `errs`, if there is none.
inline void* open_library(const std::vector<std::string>& names, std::string& errs) {
  std::vector<std::string> dirs = {""};
  if (const char* r = std::getenv("ROCM_PATH"))
    if (*r) dirs.push_back(std::string(r) + "/lib/");
  dirs.push_back("/opt/rocm/lib/");
  for (const std::string& d : dirs)
    for (const std::string& n : names) {
      if (void* h = dlopen((d + n).c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
      const char* e = dlerror();
      errs += std::string(e ? e : "dlopen failed") + "; ";
    }
  return nullptr;
}

struct Api {
  int (*hipGetDeviceCount)(int*);
  int (*hipDeviceGetName)(char*, int, int);
  int (*hipDeviceTotalMem)(size_t*, int);
  int (*hipSetDevice)(int);
  int (*hipMalloc)(void**, size_t);
  int (*hipFree)(void*);
  int (*hipHostMalloc)(void**, size_t, unsigned);
  int (*hipHostFree)(void*);
  int (*hipMemcpyAsync)(void*, const void*, size_t, int kind, void* stream);
  int (*hipMemsetAsync)(void*, int, size_t, void* stream);
  int (*hipStreamCreate)(void**);
  int (*hipStreamDestroy)(void*);
  int (*hipStreamSynchronize)(void*);
  const char* (*hipGetErrorString)(int);
  void load_hip(void* lib) {
    sym(lib, hipGetDeviceCount, "hipGetDeviceCount");
    sym(lib, hipDeviceGetName, "hipDeviceGetName");
    sym(lib, hipDeviceTotalMem, "hipDeviceTotalMem");
    sym(lib, hipSetDevice, "hipSetDevice");
    sym(lib, hipMalloc, "hipMalloc");
    sym(lib, hipFree, "hipFree");
    sym(lib, hipHostMalloc, "hipHostMalloc");
    sym(lib, hipHostFree, "hipHostFree");
    sym(lib, hipMemcpyAsync, "hipMemcpyAsync");
    sym(lib, hipMemsetAsync, "hipMemsetAsync");
    sym(lib, hipStreamCreate, "hipStreamCreate");
    sym(lib, hipStreamDestroy, "hipStreamDestroy");
    sym(lib, hipStreamSynchronize, "hipStreamSynchronize");
    sym(lib, hipGetErrorString, "hipGetErrorString");
  }
  void ok(int e, const char* what) const {
    if (e != 0) throw std::runtime_error(std::string("HIP: ") + what + ": " + hipGetErrorString(e));
  }
};
enum { COPY_TO_DEVICE = 1, COPY_TO_HOST = 2, COPY_ON_DEVICE = 3 };  // hipMemcpyKind

// The device to use when none is given: the one with the most memory, leaving integrated GPUs ("AMD Radeon(TM)
// Graphics", "AMD Radeon 780M Graphics") out when there is another one (they report shared system memory).
// Throws when there is no GPU.
inline int default_device(const Api& a) {
  int n = 0;
  const int e = a.hipGetDeviceCount(&n);
  if (e != 0 || n < 1) throw std::runtime_error(std::string("ROCm finds no usable AMD GPU") + (e ? std::string(": ") + a.hipGetErrorString(e) : ""));
  int best = 0;
  std::pair<int, size_t> best_rank{-1, 0};
  for (int i = 0; i < n; ++i) {
    char name[256] = "";
    size_t mem = 0;
    a.hipDeviceGetName(name, sizeof name, i);
    a.hipDeviceTotalMem(&mem, i);
    const std::string s = name;
    const bool integrated = s.size() >= 8 && s.compare(s.size() - 8, 8, "Graphics") == 0;
    const std::pair<int, size_t> rank{integrated ? 0 : 1, mem};
    if (rank > best_rank) {
      best_rank = rank;
      best = i;
    }
  }
  return best;
}

// One HIP stream, shared by the engines of all pipelines on the GPU.
struct Stream {
  const Api& a;
  int device;
  std::string device_name;
  void* stream = nullptr;
  Stream(const Api& api, int dev) : a(api), device(dev >= 0 ? dev : default_device(api)) {
    use();
    char name[256] = "";
    a.hipDeviceGetName(name, sizeof name, device);
    device_name = name;
    a.ok(a.hipStreamCreate(&stream), "hipStreamCreate");
  }
  ~Stream() {
    if (stream) a.hipStreamDestroy(stream);
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  void use() { a.ok(a.hipSetDevice(device), "hipSetDevice"); }  // the current device belongs to the thread
  void sync() { a.ok(a.hipStreamSynchronize(stream), "hipStreamSynchronize"); }
};

}  // namespace rvcn::hiprt
