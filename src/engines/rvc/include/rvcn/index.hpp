// rvc-native: feature index search ("index" / "retrieval" of RVC) and the unvoiced-frame protection.
//
// What the official RVC (MIT) does, re-implemented from its behaviour (no code copied, no faiss dependency):
//   realtime (infer/rtrvc.py RVC.infer):  HuBERT features feats[Th+1][768] (last frame repeated once)
//       q      = feats[skip_head // 2 :]                      only the frames that reach the output are searched
//       score, ix = index.search(q, k = 8)                    faiss IndexIVFFlat, L2: score = SQUARED distance
//       w      = (1 / score)^2, normalised over the 8 hits    i.e. the inverse 4th power of the distance
//       feats[skip_head // 2 :] = index_rate * sum_k w_k * big_npy[ix_k] + (1 - index_rate) * q
//     then the features are repeated x2 to 100 frames/s.  The realtime code has no "protect".
//   offline (infer/vc/pipeline.py):  the same search over all frames, and afterwards, only when protect < 0.5 and the
//     model uses F0, per 100 Hz frame:  feats = feats * p + feats0 * (1 - p)  with  p = 1 where pitchf >= 1 (voiced)
//     and p = protect where pitchf < 1 (unvoiced); feats0 = the features before the index mix.  Without an index
//     feats == feats0, so protect changes nothing.
//   index file (train/train_index.py): faiss.index_factory(768, "IVF{n},Flat"), n = min(16 * sqrt(N), N / 39),
//     nprobe = 1 (stored in the file); more than 200000 training vectors are first reduced to 10000 k-means centres.
//
// Deliberate differences from the official code:
//   - a hit at distance exactly 0 (the query is an index vector): the official weights become inf / NaN; here the
//     result is that vector (the limit of the weighting).
//   - fewer than 8 vectors in the probed lists: the official realtime code skips the index for the whole call when
//     any frame has a missing hit, the offline code gives the missing hits weight 0.  Here: weight 0 (per frame),
//     and a frame without any hit keeps its original feature.
//   - protect is also applied in the streaming pipeline (offline definition, on the frames that were searched).
//     "Unvoiced" is decided from the RMVPE estimate itself (0 Hz).  The F0 the realtime synthesizer gets cannot be used:
//     its unvoiced frames are filled in by interpolation, so consonants between vowels would never be protected.
//
// File format (faiss/impl/index_write.cpp, faiss is MIT; little endian):
//   "IwFl" | d:i32 | ntotal:i64 | i64 | i64 | is_trained:u8 | metric:i32 | nlist:u64 | nprobe:u64
//   quantizer: "IxF2" | d:i32 | ntotal:i64 | i64 | i64 | is_trained:u8 | metric:i32 | n_floats:u64 | centroids
//   direct map: type:u8 | n:u64 | i64[n]            (type 0 = none is what RVC writes; type 1 = array is skipped)
//   lists: "ilar" | nlist:u64 | code_size:u64 | "full" + u64 n + sizes[n]  or  "sprs" + u64 n + (list, size) pairs
//          then for every non-empty list: codes[size * code_size] | ids:i64[size]
// Everything read from the file is bounds-checked against the file size before any allocation.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "core.hpp"

namespace rvcn {

class FeatureIndex {
 public:
  static constexpr int D = 768, K = 8;
  size_t ntotal = 0, nlist = 0, nprobe = 1;
  size_t max_list = 0;      // vectors in the largest list
  size_t file_bytes = 0;
  double load_ms = 0;

  struct Hit {
    float dist[K];           // squared L2, ascending; unused entries: +inf
    const float* vec[K];     // null: no hit
    int64_t id[K];           // -1: no hit
    int n = 0;
  };

  // header_only: validate the header and the list table against the file size, load nothing (search() must not be
  // called; memory_bytes() tells what a full load will hold).
  explicit FeatureIndex(const std::string& path, bool header_only = false) {
    const double t0 = now_ms();
    Reader r(path);
    file_bytes = r.size;
    char cc[4];
    r.read(cc, 4);
    if (std::memcmp(cc, "IwFl", 4) != 0)
      throw std::runtime_error("index: unsupported index type '" + printable(cc) +
                               "' (only faiss IVF Flat, type 'IwFl', as written by RVC training, is supported)");
    int64_t nt = 0;
    read_header(r, nt, "index");
    const uint64_t nl = r.u64(), np = r.u64();
    if (nl < 1 || nl > (uint64_t(1) << 24)) throw std::runtime_error("index: invalid number of lists");
    if (np < 1) throw std::runtime_error("index: invalid nprobe");
    nlist = size_t(nl);
    nprobe = size_t(std::min<uint64_t>(np, nl));
    ntotal = size_t(nt);
    // coarse quantizer: a flat L2 index holding the nlist centroids
    r.read(cc, 4);
    if (std::memcmp(cc, "IxF2", 4) != 0)
      throw std::runtime_error("index: unsupported coarse quantizer '" + printable(cc) + "' (expected a flat L2 index, 'IxF2')");
    int64_t qn = 0;
    read_header(r, qn, "index quantizer");
    const uint64_t nfl = r.u64();
    if (uint64_t(qn) != nl || nfl != nl * uint64_t(D)) throw std::runtime_error("index: the quantizer does not hold one centroid per list");
    r.need(nfl * 4);
    if (header_only) {
      r.skip(nfl * 4);
    } else {
      cent_.alloc(size_t(nfl));
      r.read(cent_.p, size_t(nfl) * 4);
    }
    // direct map
    const uint8_t dm = r.u8();
    const uint64_t dmn = r.u64();
    if (dm > 1) throw std::runtime_error("index: unsupported direct map type");
    if (dmn > r.remaining() / 8) throw std::runtime_error("index: truncated file (direct map)");
    r.skip(dmn * 8);
    // inverted lists
    r.read(cc, 4);
    if (std::memcmp(cc, "ilar", 4) != 0) throw std::runtime_error("index: unsupported inverted list type '" + printable(cc) + "'");
    const uint64_t nl2 = r.u64(), code = r.u64();
    if (nl2 != nl || code != uint64_t(D) * 4) throw std::runtime_error("index: unexpected inverted list layout (not 768 fp32 values per vector)");
    r.read(cc, 4);
    const uint64_t ns = r.u64();
    std::vector<uint64_t> sizes(nlist, 0);
    if (std::memcmp(cc, "full", 4) == 0) {
      if (ns != nl) throw std::runtime_error("index: invalid list size table");
      r.need(ns * 8);
      r.read(sizes.data(), size_t(ns) * 8);
    } else if (std::memcmp(cc, "sprs", 4) == 0) {
      if (ns % 2 != 0 || ns / 2 > nl) throw std::runtime_error("index: invalid sparse list size table");
      r.need(ns * 8);
      for (uint64_t i = 0; i < ns / 2; ++i) {
        const uint64_t li = r.u64(), sz = r.u64();
        if (li >= nl) throw std::runtime_error("index: invalid sparse list size table");
        sizes[size_t(li)] = sz;
      }
    } else {
      throw std::runtime_error("index: unknown list size encoding");
    }
    const uint64_t per = uint64_t(D) * 4 + 8, cap = r.remaining() / per;
    uint64_t sum = 0;
    for (uint64_t s : sizes) {
      if (s > cap || sum + s > cap) throw std::runtime_error("index: truncated file (the lists do not fit in the file)");
      sum += s;
    }
    if (sum != uint64_t(nt)) throw std::runtime_error("index: the list sizes do not add up to the number of vectors");
    if (sum == 0) throw std::runtime_error("index: the index holds no vectors (a 'trained_*.index' file? use the 'added_*.index' file)");
    off_.resize(nlist + 1);
    off_[0] = 0;
    for (size_t i = 0; i < nlist; ++i) {
      off_[i + 1] = off_[i] + size_t(sizes[i]);
      max_list = std::max(max_list, size_t(sizes[i]));
    }
    if (header_only) {
      est_bytes_ = (nlist + ntotal) * size_t(D) * 4 + ntotal * 8 + (nlist + 1) * sizeof(size_t) + nlist * 4;
      load_ms = now_ms() - t0;
      return;
    }
    vec_.alloc(ntotal * size_t(D));
    ids_.resize(ntotal);
    for (size_t i = 0; i < nlist; ++i) {
      const size_t n = size_t(sizes[i]);
      if (!n) continue;
      r.read(vec_.p + off_[i] * size_t(D), n * size_t(D) * 4);
      r.read(ids_.data() + off_[i], n * 8);
    }
    for (int64_t id : ids_)
      if (id < 0 || uint64_t(id) >= uint64_t(nt)) throw std::runtime_error("index: vector id out of range");
    if (!all_finite(cent_.p, nlist * size_t(D)) || !all_finite(vec_.p, ntotal * size_t(D)))
      throw std::runtime_error("index: the file holds non-finite values");
    cnorm_.resize(nlist);
    for (size_t i = 0; i < nlist; ++i) cnorm_[i] = dot(cent_.p + i * size_t(D), cent_.p + i * size_t(D));
    load_ms = now_ms() - t0;
  }

  size_t memory_bytes() const {
    return est_bytes_ ? est_bytes_ : (cent_.n + vec_.n) * 4 + ids_.size() * 8 + off_.size() * sizeof(size_t) + cnorm_.size() * 4;
  }
  const float* centroids() const { return cent_.p; }

  // Scratch for up to `max_queries` queries per call (no allocation in search()).
  void prepare(int max_queries) {
    if (max_queries <= maxq_) return;
    maxq_ = max_queries;
    coarse_.assign(size_t(maxq_) * nlist, 0.f);
    probe_.assign(size_t(maxq_) * nprobe, 0);
  }

  // q: nq x 768 (row major).  hits: nq entries.  Exact within the probed lists.
  void search(const float* q, int nq, ThreadPool& pool, Hit* hits) {
    if (nq <= 0) return;
    if (nq > maxq_) throw std::runtime_error("index: more queries than prepared");
    // 1) coarse: ||c||^2 - 2 q.c for every (query, centroid); centroid ranges in parallel
    const int chunks = int(std::min<size_t>(nlist, size_t(pool.threads()) * 4));
    pool.parallel(chunks, [&](int task, int) {
      const size_t a = nlist * size_t(task) / size_t(chunks), b = nlist * size_t(task + 1) / size_t(chunks);
      for (size_t c = a; c < b; ++c) {
        const float* cv = cent_.p + c * size_t(D);
        const float cn = cnorm_[c];
        for (int i = 0; i < nq; ++i) coarse_[size_t(i) * nlist + c] = cn - 2.f * dot(q + size_t(i) * D, cv);
      }
    });
    // 2) per query: the nprobe nearest lists (near-ties re-ranked with the exact distance), then an exact scan
    pool.parallel(nq, [&](int i, int) {
      const float* qi = q + size_t(i) * D;
      const float* cs = coarse_.data() + size_t(i) * nlist;
      uint32_t* pr = probe_.data() + size_t(i) * nprobe;
      select_lists(qi, cs, pr);
      Hit& h = hits[i];
      h.n = 0;
      for (int k = 0; k < K; ++k) {
        h.dist[k] = std::numeric_limits<float>::infinity();
        h.vec[k] = nullptr;
        h.id[k] = -1;
      }
      for (size_t p = 0; p < nprobe; ++p) {
        const size_t l = pr[p];
        for (size_t j = off_[l]; j < off_[l + 1]; ++j) {
          const float* v = vec_.p + j * size_t(D);
          const float d = l2sqr(qi, v);
          if (h.n == K && !(d < h.dist[K - 1])) continue;
          int k = h.n < K ? h.n++ : K - 1;
          for (; k > 0 && d < h.dist[k - 1]; --k) {
            h.dist[k] = h.dist[k - 1];
            h.vec[k] = h.vec[k - 1];
            h.id[k] = h.id[k - 1];
          }
          h.dist[k] = d;
          h.vec[k] = v;
          h.id[k] = ids_[j];
        }
      }
    });
  }

  // Official weighting of the hits: out = sum_k w_k * vec_k, w_k = (1 / dist_k)^2 normalised.  false: no hit.
  static bool weighted(const Hit& h, float* out) {
    if (h.n == 0) return false;
    if (h.dist[0] <= 0.f) {  // exact match (see the header comment)
      std::memcpy(out, h.vec[0], sizeof(float) * D);
      return true;
    }
    float w[K] = {};
    for (int k = 0; k < h.n; ++k) {
      const float inv = 1.f / h.dist[k];
      w[k] = inv * inv;
    }
    // numpy sums 8 fp32 values pairwise
    const float sum = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
    if (!(sum > 0.f) || !std::isfinite(sum)) {  // weights under- or overflowed: fall back to the nearest hit
      std::memcpy(out, h.vec[0], sizeof(float) * D);
      return true;
    }
    for (int k = 0; k < h.n; ++k) w[k] /= sum;
    for (int c = 0; c < D; c += 8) {
      __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(h.vec[0] + c), _mm256_set1_ps(w[0]));
      for (int k = 1; k < h.n; ++k) acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(h.vec[k] + c), _mm256_set1_ps(w[k])));
      _mm256_storeu_ps(out + c, acc);
    }
    return true;
  }

  static float dot(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < D; i += 32) {
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
      s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
      s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  }
  static float l2sqr(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < D; i += 32) {
      const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
      const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
      const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
      const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
      s0 = _mm256_fmadd_ps(d0, d0, s0);
      s1 = _mm256_fmadd_ps(d1, d1, s1);
      s2 = _mm256_fmadd_ps(d2, d2, s2);
      s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    return hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  }

 private:
  static float hsum(__m256 v) {
    alignas(32) float t[8];
    _mm256_store_ps(t, v);
    return ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
  }
  static std::string printable(const char* cc) {
    std::string s;
    for (int i = 0; i < 4; ++i) s += (cc[i] >= 33 && cc[i] < 127) ? cc[i] : '?';
    return s;
  }
  static bool all_finite(const float* p, size_t n) {  // n is a multiple of 768
    __m256 acc = _mm256_setzero_ps();
    const __m256 zero = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(p + i), zero));  // inf * 0 = NaN
    const float s = hsum(acc);
    return s == 0.f;
  }

  struct Reader {
    FILE* f = nullptr;
    uint64_t size = 0, pos = 0;
    explicit Reader(const std::string& path) {
      f = std::fopen(path.c_str(), "rb");
      if (!f) throw std::runtime_error("index: cannot open " + path);
#if defined(_WIN32)
      _fseeki64(f, 0, SEEK_END);
      const long long e = _ftelli64(f);
      _fseeki64(f, 0, SEEK_SET);
#else
      fseeko(f, 0, SEEK_END);
      const long long e = ftello(f);
      fseeko(f, 0, SEEK_SET);
#endif
      if (e < 0) {
        std::fclose(f);
        throw std::runtime_error("index: cannot read " + path);
      }
      size = uint64_t(e);
    }
    ~Reader() {
      if (f) std::fclose(f);
    }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    uint64_t remaining() const { return size - pos; }
    void need(uint64_t n) const {
      if (n > size - pos) throw std::runtime_error("index: truncated file");
    }
    void read(void* dst, size_t n) {
      need(n);
      if (n && std::fread(dst, 1, n, f) != n) throw std::runtime_error("index: read error");
      pos += n;
    }
    void skip(uint64_t n) {
      need(n);
#if defined(_WIN32)
      if (_fseeki64(f, static_cast<long long>(n), SEEK_CUR) != 0) throw std::runtime_error("index: read error");
#else
      if (fseeko(f, static_cast<off_t>(n), SEEK_CUR) != 0) throw std::runtime_error("index: read error");
#endif
      pos += n;
    }
    uint8_t u8() {
      uint8_t v;
      read(&v, 1);
      return v;
    }
    uint64_t u64() {
      uint64_t v;
      read(&v, 8);
      return v;
    }
  };

  // d | ntotal | 2 x i64 | is_trained | metric
  static void read_header(Reader& r, int64_t& ntotal_out, const char* what) {
    int32_t d = 0, metric = 0;
    int64_t dummy[2];
    r.read(&d, 4);
    r.read(&ntotal_out, 8);
    r.read(dummy, 16);
    (void)r.u8();
    r.read(&metric, 4);
    if (d != D) throw std::runtime_error(std::string(what) + ": the vector dimension is " + std::to_string(d) + ", expected 768 (an RVC v1 index has 256)");
    if (metric != 1) throw std::runtime_error(std::string(what) + ": only the L2 metric is supported");
    if (ntotal_out < 0 || uint64_t(ntotal_out) > r.size / (uint64_t(D) * 4))
      throw std::runtime_error(std::string(what) + ": the number of vectors does not fit in the file");
  }

  struct Aligned {
    float* p = nullptr;
    size_t n = 0;
    void alloc(size_t count) {
      n = count;
      const size_t bytes = (count * 4 + 63) / 64 * 64;
#if defined(_WIN32)
      p = static_cast<float*>(_aligned_malloc(bytes ? bytes : 64, 64));
#else
      p = static_cast<float*>(std::aligned_alloc(64, bytes ? bytes : 64));
#endif
      if (!p) throw std::bad_alloc();
    }
    Aligned() = default;
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    ~Aligned() {
#if defined(_WIN32)
      _aligned_free(p);
#else
      std::free(p);
#endif
    }
  };

  // nprobe lists with the smallest distance.  The coarse values come from the ||c||^2 - 2 q.c form; lists whose value
  // is within rounding of the boundary are compared again with the directly computed distance.
  void select_lists(const float* q, const float* cs, uint32_t* out) const {
    if (nprobe == 1) {
      size_t best = 0;
      for (size_t c = 1; c < nlist; ++c)
        if (cs[c] < cs[best]) best = c;
      const float limit = cs[best] + 1e-4f * (std::fabs(cs[best]) + cnorm_[best] + 1.f);
      float bd = std::numeric_limits<float>::infinity();
      size_t bi = best;
      for (size_t c = 0; c < nlist; ++c) {
        if (cs[c] > limit) continue;
        const float d = l2sqr(q, cent_.p + c * size_t(D));
        if (d < bd) {
          bd = d;
          bi = c;
        }
      }
      out[0] = uint32_t(bi);
      return;
    }
    // general case: insertion into a sorted list of nprobe entries (nprobe is small)
    size_t n = 0;
    for (size_t c = 0; c < nlist; ++c) {
      if (n == nprobe && !(cs[c] < cs[out[n - 1]])) continue;
      size_t k = n < nprobe ? n++ : nprobe - 1;
      for (; k > 0 && cs[c] < cs[out[k - 1]]; --k) out[k] = out[k - 1];
      out[k] = uint32_t(c);
    }
  }

  Aligned cent_, vec_;
  std::vector<float> cnorm_, coarse_;
  std::vector<size_t> off_;
  std::vector<int64_t> ids_;
  std::vector<uint32_t> probe_;
  int maxq_ = 0;
  size_t est_bytes_ = 0;  // header_only
};

// Index mix + protect on the synthesizer input ("phone": T frames of 768 values at 100 frames/s, frame t = HuBERT
// frame min((t + shift) / 2, Th - 1); shift is 0 except for the causal HuBERT, whose frames lie on a fixed grid of
// the stream).  ratio and protect may change between calls.
class IndexMixer {
 public:
  std::shared_ptr<FeatureIndex> index;
  float ratio = 0.f;     // 0: off (apply() does nothing)
  float protect = 0.5f;  // >= 0.5: off
  double ms_last = 0;    // time of the last apply()
  int queries_last = 0;

  bool active() const { return index && ratio > 0.f; }

  // T: phone frames, Th: HuBERT frames, skip_head: first synthesizer frame that reaches the output.
  // extra: queries to leave room for beyond those of shift 0 (apply() with a shift may need one more).
  void prepare(int T, int Th, int skip_head, int extra = 0) {
    T_ = T;
    Th_ = Th;
    skip_ = skip_head;
    s0_ = skip_head / 2;
    nq_ = 0;
    for (int s = s0_; s < Th_ && 2 * s < T_; ++s) ++nq_;
    if (2 * s0_ >= T_ || nq_ == 0) nq_ = 0;
    cap_ = nq_ + extra;
    q_.assign(size_t(std::max(cap_, 1)) * FeatureIndex::D, 0.f);
    mix_.assign(q_.size(), 0.f);
    hits_.resize(size_t(std::max(cap_, 1)));
    voiced_.assign(size_t(std::max(T_, 0)), 0);
    if (index) index->prepare(cap_);
  }

  // Records which frames of this call are voiced.  f0_raw: the n RMVPE estimates (0 = unvoiced) before interpolation.
  // shift > 0: rolling F0, the same bookkeeping as the F0 cache (move by `shift` frames, then the frames [3, n - 1) of the
  // new estimate become the newest ones; fresh > 0: its last `fresh` frames before the final one instead); shift == 0: the estimate covers the window, frame 0 first.
  template <class F>
  void set_voicing(const F* f0_raw, int n, int shift, int fresh = 0) {
    const int T = int(voiced_.size());
    if (shift <= 0) {
      for (int t = 0; t < T && t < n; ++t) voiced_[size_t(t)] = f0_raw[t] > F(0);
      return;
    }
    const int k = fresh > 0 ? fresh : n - 4;
    for (int t = 0; t < T; ++t) {  // ascending: reads are never behind writes
      const int src = t - (T - k);
      if (src >= 0) voiced_[size_t(t)] = f0_raw[n - 1 - k + src] > F(0);
      else voiced_[size_t(t)] = t + shift < T ? voiced_[size_t(t + shift)] : 0;
    }
  }
  // Forgets the frames of earlier calls (stream reset, or audio skipped by the noise gate): unvoiced, like the cleared F0 cache.
  void reset_voicing() { std::fill(voiced_.begin(), voiced_.end(), uint8_t(0)); }
  const std::vector<uint8_t>& voicing() const { return voiced_; }  // [T]

  // phone: [T][768] (channel_major = false) or [768][T] (true), modified in place.
  // has_f0: false for models without F0 (no protect); otherwise set_voicing() has been called for this window.
  void apply(float* phone, bool channel_major, bool has_f0, ThreadPool& pool) {
    apply(phone, channel_major, has_f0, pool, 0, Th_);
  }
  // The same for phone frame t = HuBERT frame min((t + shift) / 2, Th - 1), shift 0 or 1.
  void apply(float* phone, bool channel_major, bool has_f0, ThreadPool& pool, int shift, int Th) {
    ms_last = 0;
    queries_last = 0;
    if (!active() || T_ < 1) return;
    const int s0 = (skip_ + shift) / 2;
    const int nq = std::min(std::min((T_ - 1 + shift) / 2, Th - 1) - s0 + 1, cap_);
    if (nq < 1) return;
    const double t0 = now_ms();
    const int D = FeatureIndex::D;
    const size_t T = size_t(T_);
    for (int i = 0; i < nq; ++i) {
      const size_t t = size_t(std::max(2 * (s0 + i) - shift, 0));
      float* q = q_.data() + size_t(i) * D;
      if (channel_major)
        for (int c = 0; c < D; ++c) q[c] = phone[size_t(c) * T + t];
      else
        std::memcpy(q, phone + t * D, sizeof(float) * D);
    }
    index->search(q_.data(), nq, pool, hits_.data());
    const float r = ratio, r1 = float(1.0 - double(ratio));
    for (int i = 0; i < nq; ++i) {
      const float* q = q_.data() + size_t(i) * D;
      float* m = mix_.data() + size_t(i) * D;
      if (!FeatureIndex::weighted(hits_[size_t(i)], m)) {
        std::memcpy(m, q, sizeof(float) * D);
        continue;
      }
      const __m256 vr = _mm256_set1_ps(r), vr1 = _mm256_set1_ps(r1);
      for (int c = 0; c < D; c += 8)
        _mm256_storeu_ps(m + c, _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(m + c), vr), _mm256_mul_ps(vr1, _mm256_loadu_ps(q + c))));
    }
    const bool prot = has_f0 && protect < 0.5f;
    for (int t = std::max(2 * s0 - shift, 0); t < T_; ++t) {
      const int i = std::min((t + shift) / 2, Th - 1) - s0;
      if (i < 0 || i >= nq) continue;
      const float* m = mix_.data() + size_t(i) * D;
      const float* q = q_.data() + size_t(i) * D;
      const float p = prot && !voiced_[size_t(t)] ? protect : 1.f;
      const float p1 = 1.f - p;
      if (channel_major) {
        if (p == 1.f)
          for (int c = 0; c < D; ++c) phone[size_t(c) * T + size_t(t)] = m[c];
        else
          for (int c = 0; c < D; ++c) phone[size_t(c) * T + size_t(t)] = m[c] * p + q[c] * p1;
      } else {
        float* o = phone + size_t(t) * D;
        if (p == 1.f)
          std::memcpy(o, m, sizeof(float) * D);
        else
          for (int c = 0; c < D; ++c) o[c] = m[c] * p + q[c] * p1;
      }
    }
    queries_last = nq;
    ms_last = now_ms() - t0;
  }

  const FeatureIndex::Hit* last_hits() const { return hits_.data(); }
  const float* last_queries() const { return q_.data(); }
  int queries() const { return nq_; }
  int first_frame() const { return s0_; }

 private:
  int T_ = 0, Th_ = 0, skip_ = 0, s0_ = 0, nq_ = 0, cap_ = 0;
  std::vector<float> q_, mix_;
  std::vector<FeatureIndex::Hit> hits_;
  std::vector<uint8_t> voiced_;  // [T]: 1 = voiced
};

}  // namespace rvcn
