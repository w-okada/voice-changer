// Counts every heap allocation of the process by interposing the C allocator entry points
// (the executable's definitions take precedence over glibc's; libstdc++'s operator new
// calls malloc, so C++ allocations are counted too).  glibc only.
#if !defined(__GLIBC__)
// Other C libraries: allocation counting is not available (reported as 0 = not measured).
#include <cstdint>
uint64_t rvcn_alloc_count() { return 0; }
uint64_t rvcn_alloc_bytes() { return 0; }
#else
#include <atomic>
#include <cstddef>
#include <cstdint>

extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void* __libc_memalign(size_t, size_t);
void __libc_free(void*);
}

static std::atomic<uint64_t> g_allocs{0};
static std::atomic<uint64_t> g_bytes{0};

uint64_t rvcn_alloc_count() { return g_allocs.load(std::memory_order_relaxed); }
uint64_t rvcn_alloc_bytes() { return g_bytes.load(std::memory_order_relaxed); }

static inline void note(size_t n) {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  g_bytes.fetch_add(n, std::memory_order_relaxed);
}

extern "C" {
void* malloc(size_t n) {
  note(n);
  return __libc_malloc(n);
}
void* calloc(size_t a, size_t b) {
  note(a * b);
  return __libc_calloc(a, b);
}
void* realloc(void* p, size_t n) {
  note(n);
  return __libc_realloc(p, n);
}
void* memalign(size_t al, size_t n) {
  note(n);
  return __libc_memalign(al, n);
}
void* aligned_alloc(size_t al, size_t n) {
  note(n);
  return __libc_memalign(al, n);
}
int posix_memalign(void** out, size_t al, size_t n) {
  note(n);
  void* p = __libc_memalign(al, n);
  if (!p) return 12;
  *out = p;
  return 0;
}
void free(void* p) { __libc_free(p); }
}

#endif
