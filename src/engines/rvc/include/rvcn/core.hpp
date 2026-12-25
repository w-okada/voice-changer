// rvc-native: core utilities (aligned arena, thread pool, SIMD math: AVX2 on x86-64, NEON on AArch64 via simd.hpp).
// Clean-room implementation. No third-party code.
#pragma once
#include "simd.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <pthread.h>
#include <sys/mman.h>
#if defined(__APPLE__)
// macOS: threads are placed by quality-of-service class (no CPU affinity).
#include <pthread/qos.h>
#else
#include <sched.h>
#endif
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define RVCN_INLINE inline __attribute__((always_inline))
#define RVCN_NOINLINE __attribute__((noinline))

namespace rvcn {

// ---------------------------------------------------------------------------
// Arena: every buffer used during inference is carved out here at construction.
// ---------------------------------------------------------------------------
class Arena {
  uint8_t* base_ = nullptr;
  size_t cap_ = 0, used_ = 0;
#if defined(_WIN32)
  size_t committed_ = 0;  // Windows has no overcommit: pages are committed as the arena grows
#endif

 public:
  // Reserves `capacity` bytes of address space (untouched pages cost nothing) and asks for
  // transparent huge pages: the packed weights (tens of MB) are streamed once per inference,
  // and 2 MB pages remove most TLB misses on that stream.
  explicit Arena(size_t capacity = size_t(1) << 30, bool huge = true) : cap_(capacity) {
#if defined(_WIN32)
    (void)huge;  // large pages need a privilege on Windows; not used
    void* p = VirtualAlloc(nullptr, cap_, MEM_RESERVE, PAGE_READWRITE);
    if (!p) throw std::bad_alloc();
    base_ = static_cast<uint8_t*>(p);
#else
#if defined(__APPLE__)
    // macOS: anonymous memory is reserved lazily by default; there is no transparent-huge-page request
    // (Apple silicon uses 16 KB pages).
    (void)huge;
    void* p = mmap(nullptr, cap_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    base_ = static_cast<uint8_t*>(p);
#else
    void* p = mmap(nullptr, cap_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    base_ = static_cast<uint8_t*>(p);
    if (huge) madvise(p, cap_, MADV_HUGEPAGE);
#endif
#endif
  }
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
#if defined(_WIN32)
  ~Arena() { VirtualFree(base_, 0, MEM_RELEASE); }
#else
  ~Arena() { munmap(base_, cap_); }
#endif
  void* raw(size_t bytes) {  // 64-byte aligned, zero-filled (fresh anonymous pages)
    size_t n = (bytes + 63) & ~size_t(63);
    if (n == 0) n = 64;
    if (used_ + n > cap_) throw std::bad_alloc();
    void* p = base_ + used_;
    used_ += n;
#if defined(_WIN32)
    if (used_ > committed_) {
      const size_t step = size_t(2) << 20;
      size_t want = (used_ + step - 1) & ~(step - 1);
      if (want > cap_) want = cap_;
      if (!VirtualAlloc(base_ + committed_, want - committed_, MEM_COMMIT, PAGE_READWRITE)) throw std::bad_alloc();
      committed_ = want;
    }
#endif
    return p;
  }
  float* floats(size_t n) { return static_cast<float*>(raw(n * sizeof(float))); }
  size_t bytes() const { return used_; }
  // Touch every page so that no page fault happens during inference.
  void prefault() {
    for (size_t o = 0; o < used_; o += 4096) {
      volatile uint8_t* q = base_ + o;
      *q = *q;
    }
  }
};

// Channels-last sequence [T][C] with `pad` zero rows before row 0 and after row T-1.
// Margins are zeroed at allocation and never written by any kernel.
struct Seq {
  float* p = nullptr;  // row 0
  int T = 0, C = 0, pad = 0;
  float* row(int t) const { return p + ptrdiff_t(t) * C; }
  static Seq make(Arena& a, int T, int C, int pad) {
    Seq s;
    s.T = T;
    s.C = C;
    s.pad = pad;
    s.p = a.floats(size_t(T + 2 * pad) * C) + size_t(pad) * C;
    return s;
  }
};

// ---------------------------------------------------------------------------
// Thread pool: N-1 workers + caller. Workers spin for `spin_us` after the last
// job and then sleep on a condition variable. No allocation per job.
// ---------------------------------------------------------------------------
class ThreadPool {
 public:
  using Fn = void (*)(void* ctx, int task, int tid);

  // cpus: optional list of logical CPUs; thread i (0 = caller) is pinned to cpus[i].
  explicit ThreadPool(int threads, std::vector<int> cpus = {}, int spin_us = 2000)
      : n_(threads < 1 ? 1 : threads), spin_us_(spin_us) {
#if defined(_WIN32)
    done_ = static_cast<Slot*>(_aligned_malloc(sizeof(Slot) * size_t(n_), 64));
#else
    done_ = static_cast<Slot*>(std::aligned_alloc(64, sizeof(Slot) * size_t(n_)));
#endif
    for (int i = 0; i < n_; ++i) new (&done_[i]) Slot();
    prefer_fast_cores();
    if (!cpus.empty()) pin_self(cpus[0]);
    for (int i = 1; i < n_; ++i) {
      const int cpu = size_t(i) < cpus.size() ? cpus[size_t(i)] : -1;
      workers_.emplace_back([this, i, cpu] {
        prefer_fast_cores();
        if (cpu >= 0) pin_self(cpu);
        loop(i);
      });
    }
  }
  ~ThreadPool() {
    stop_.store(true);
    epoch_.fetch_add(1);
    {
      std::lock_guard<std::mutex> g(m_);
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
#if defined(_WIN32)
    _aligned_free(done_);
#else
    std::free(done_);
#endif
  }
  int threads() const { return n_; }
  // How long a worker busy-waits for the next job before it sleeps.  May be changed between run() calls.
  void set_spin_us(int us) { spin_us_.store(us, std::memory_order_relaxed); }
  // false on macOS: the `cpus` list is ignored there.
  static constexpr bool affinity_supported() {
#if defined(__APPLE__)
    return false;
#else
    return true;
#endif
  }

  void run(Fn fn, void* ctx, int ntasks) {
    if (ntasks <= 0) return;
    if (n_ == 1 || ntasks == 1) {
      for (int i = 0; i < ntasks; ++i) fn(ctx, i, 0);
      return;
    }
    fn_ = fn;
    ctx_ = ctx;
    ntasks_ = ntasks;
    next_.store(0, std::memory_order_relaxed);
    const uint64_t e = epoch_.fetch_add(1) + 1;
    if (sleepers_.load() > 0) {
      {
        std::lock_guard<std::mutex> g(m_);
      }
      cv_.notify_all();
    }
    int i;
    while ((i = next_.fetch_add(1, std::memory_order_relaxed)) < ntasks) fn(ctx, i, 0);
    for (int w = 1; w < n_; ++w)
      while (done_[w].v.load(std::memory_order_acquire) != e) _mm_pause();
  }

  template <class F>
  void parallel(int ntasks, F&& f) {
    run([](void* c, int task, int tid) { (*static_cast<F*>(c))(task, tid); }, &f, ntasks);
  }

 private:
  struct alignas(64) Slot {
    std::atomic<uint64_t> v{0};
  };
  // macOS has no CPU affinity; the scheduler places threads by quality-of-service class.  The highest class
  // keeps the caller and the workers on the performance cores.  No-op elsewhere.
  static void prefer_fast_cores() {
#if defined(__APPLE__)
    // Environment override: RVCN_QOS=off (leave the inherited class), utility, background (efficiency cores only).
    const char* q = std::getenv("RVCN_QOS");
    if (q && std::strcmp(q, "off") == 0) return;
    qos_class_t c = QOS_CLASS_USER_INTERACTIVE;
    if (q && std::strcmp(q, "utility") == 0) c = QOS_CLASS_UTILITY;
    if (q && std::strcmp(q, "background") == 0) c = QOS_CLASS_BACKGROUND;
    pthread_set_qos_class_self_np(c, 0);
#endif
  }
  // Pins the calling thread to one logical CPU (ignored on macOS, see affinity_supported()).
  static void pin_self(int cpu) {
#if defined(_WIN32)
    if (cpu >= 0 && cpu < 64) SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
#elif defined(__APPLE__)
    (void)cpu;
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
  }
  void loop(int tid) {
    _mm_setcsr(_mm_getcsr() | 0x8040);  // FTZ | DAZ
    uint64_t seen = 0;
    for (;;) {
      uint64_t e;
      auto t0 = std::chrono::steady_clock::now();
      unsigned spins = 0;
      while ((e = epoch_.load(std::memory_order_acquire)) == seen) {
        _mm_pause();
        if ((++spins & 1023) == 0) {
          auto dt = std::chrono::steady_clock::now() - t0;
          if (dt > std::chrono::microseconds(spin_us_.load(std::memory_order_relaxed))) {
            std::unique_lock<std::mutex> lk(m_);
            sleepers_.fetch_add(1);
            cv_.wait(lk, [&] { return epoch_.load() != seen; });
            sleepers_.fetch_sub(1);
          }
        }
      }
      if (stop_.load()) return;
      seen = e;
      const int n = ntasks_;
      int i;
      while ((i = next_.fetch_add(1, std::memory_order_relaxed)) < n) fn_(ctx_, i, tid);
      done_[tid].v.store(e, std::memory_order_release);
    }
  }

  int n_;
  std::atomic<int> spin_us_;
  std::vector<std::thread> workers_;
  Fn fn_ = nullptr;
  void* ctx_ = nullptr;
  int ntasks_ = 0;
  alignas(64) std::atomic<uint64_t> epoch_{0};
  alignas(64) std::atomic<int> next_{0};
  alignas(64) std::atomic<int> sleepers_{0};
  std::atomic<bool> stop_{false};
  Slot* done_ = nullptr;
  std::mutex m_;
  std::condition_variable cv_;
};

// ---------------------------------------------------------------------------
// SIMD math, written with the AVX intrinsics; on AArch64 simd.hpp maps each of them to NEON
// (pairs of 128-bit registers), so the same polynomial evaluations run there.
// ---------------------------------------------------------------------------
namespace simd {

RVCN_INLINE __m256 exp(__m256 x) {
  x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
  x = _mm256_max_ps(x, _mm256_set1_ps(-87.5f));
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500e-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  __m256i e = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
  return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(e, 23)));
}

RVCN_INLINE __m256 sigmoid(__m256 x) {
  __m256 one = _mm256_set1_ps(1.0f);
  return _mm256_div_ps(one, _mm256_add_ps(one, exp(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

RVCN_INLINE __m256 tanh(__m256 x) {
  const __m256 sign = _mm256_set1_ps(-0.0f);
  __m256 ax = _mm256_andnot_ps(sign, x);
  // large |x|: (1 - e^{-2|x|}) / (1 + e^{-2|x|})
  __m256 t = exp(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
  __m256 one = _mm256_set1_ps(1.0f);
  __m256 big = _mm256_div_ps(_mm256_sub_ps(one, t), _mm256_add_ps(one, t));
  // small |x| < 0.625: x + x^3 P(x^2)
  __m256 z = _mm256_mul_ps(ax, ax);
  __m256 p = _mm256_set1_ps(-5.70498872745e-3f);
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.06390887954e-2f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-5.37397155531e-2f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.33314422036e-1f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-3.33332819422e-1f));
  __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(p, z), ax, ax);
  __m256 r = _mm256_blendv_ps(big, small, _mm256_cmp_ps(ax, _mm256_set1_ps(0.625f), _CMP_LT_OQ));
  return _mm256_or_ps(r, _mm256_and_ps(sign, x));
}

// sin(y) for |y| up to a few hundred (three-part Cody-Waite reduction by pi).
RVCN_INLINE __m256 sin(__m256 y) {
  __m256 j = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(0.318309886183790672f)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  y = _mm256_fnmadd_ps(j, _mm256_set1_ps(3.140625f), y);
  y = _mm256_fnmadd_ps(j, _mm256_set1_ps(9.67502593994140625e-4f), y);
  y = _mm256_fnmadd_ps(j, _mm256_set1_ps(1.509957990978376432e-7f), y);
  __m256 z = _mm256_mul_ps(y, y);
  __m256 p = _mm256_set1_ps(1.6059043836821613e-10f);
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-2.505210838544172e-8f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.7557319223985893e-6f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-1.984126984126984e-4f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(8.333333333333333e-3f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-1.6666666666666666e-1f));
  __m256 r = _mm256_fmadd_ps(_mm256_mul_ps(p, z), y, y);
  __m256i odd = _mm256_slli_epi32(_mm256_cvtps_epi32(j), 31);
  return _mm256_xor_ps(r, _mm256_castsi256_ps(odd));
}

RVCN_INLINE __m256 lrelu(__m256 x, __m256 slope) { return _mm256_max_ps(x, _mm256_mul_ps(x, slope)); }

RVCN_INLINE float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_add_ps(a, _mm_movehl_ps(a, a));
  a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
  return _mm_cvtss_f32(a);
}

// fp16 -> fp32 bulk conversion (F16C; FCVTL on AArch64).
inline void half_to_float(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
  for (; i < n; ++i) dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(src[i])));
}
inline void float_to_half(const float* src, uint16_t* dst, size_t n) {
  for (size_t i = 0; i < n; ++i)
    dst[i] = uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(src[i]), _MM_FROUND_TO_NEAREST_INT)));
}

}  // namespace simd

struct ScopedDenormalsOff {
  unsigned old;
  ScopedDenormalsOff() : old(_mm_getcsr()) { _mm_setcsr(old | 0x8040); }
  ~ScopedDenormalsOff() { _mm_setcsr(old); }
};

inline double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace rvcn
