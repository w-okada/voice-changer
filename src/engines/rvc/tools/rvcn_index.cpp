// rvc-native: feature index tool (reader / search check / search timing).
//   rvcn_index --index X.index                              header and list statistics
//   rvcn_index --index X.index --queries q.f32 --out DIR    search nq x 768 queries: ids.i64, dist.f32 (nq x 8), mixed.f32
//       [--rate R]   mixed = R * weighted + (1 - R) * query (default 1)
//   rvcn_index --index X.index --queries q.f32 --bench N [--nq 6] [--threads 1 --pin 0,2,..]
//       timing of blocks of nq consecutive queries (as one streaming call searches them)
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "rvcn/index.hpp"

using namespace rvcn;

static long status_kb(const char* key) {
  long v = 0;
#if defined(__linux__)
  if (FILE* f = std::fopen("/proc/self/status", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, f))
      if (std::strncmp(line, key, std::strlen(key)) == 0) v = std::atol(line + std::strlen(key));
    std::fclose(f);
  }
#else
  (void)key;
#endif
  return v;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) {
      std::fprintf(stderr, "bad argument %s\n", argv[i]);
      return 2;
    }
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  if (!a.count("index")) {
    std::fprintf(stderr, "usage: rvcn_index --index X.index [--queries q.f32 (--out DIR [--rate R] | --bench N [--nq 6] [--threads N --pin a,b,..])]\n");
    return 2;
  }
  try {
    const long rss0 = status_kb("VmRSS:");
    FeatureIndex ix(a["index"]);
    std::printf("index: %zu vectors, %zu lists (largest %zu, mean %.1f), nprobe %zu, file %.1f MB | load %.1f ms, memory %.1f MB, rss +%.1f MB\n",
                ix.ntotal, ix.nlist, ix.max_list, double(ix.ntotal) / double(ix.nlist), ix.nprobe, double(ix.file_bytes) / 1e6, ix.load_ms,
                double(ix.memory_bytes()) / 1048576.0, double(status_kb("VmRSS:") - rss0) / 1024.0);
    if (!a.count("queries")) return 0;
    std::ifstream f(a["queries"], std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + a["queries"]);
    const size_t bytes = size_t(f.tellg());
    f.seekg(0);
    const int nq = int(bytes / (768 * 4));
    std::vector<float> q(size_t(nq) * 768);
    f.read(reinterpret_cast<char*>(q.data()), std::streamsize(q.size() * 4));
    const int threads = a.count("threads") ? std::atoi(a["threads"].c_str()) : 1;
    std::vector<int> cpus;
    if (a.count("pin")) {
      const std::string& s = a["pin"];
      for (size_t p = 0; p < s.size();) {
        size_t e = s.find(',', p);
        if (e == std::string::npos) e = s.size();
        cpus.push_back(std::atoi(s.substr(p, e - p).c_str()));
        p = e + 1;
      }
    }
    ThreadPool pool(threads, cpus, 20000);
    if (a.count("bench")) {
      const int iters = std::atoi(a["bench"].c_str()), per = a.count("nq") ? std::atoi(a["nq"].c_str()) : 6;
      if (per < 1 || per > nq) throw std::runtime_error("--nq out of range");
      ix.prepare(per);
      std::vector<FeatureIndex::Hit> hits;
      hits.resize(size_t(per));
      std::vector<float> mixed(768);
      std::vector<double> ms;
      volatile float sink = 0;
      int pos = 0;
      for (int i = 0; i < iters + 10; ++i) {
        if (pos + per > nq) pos = 0;
        const double t0 = now_ms();
        ix.search(q.data() + size_t(pos) * 768, per, pool, hits.data());
        for (int j = 0; j < per; ++j)
          if (FeatureIndex::weighted(hits[size_t(j)], mixed.data())) sink = sink + mixed[0];
        const double t1 = now_ms();
        if (i >= 10) ms.push_back(t1 - t0);
        pos += per;
      }
      std::sort(ms.begin(), ms.end());
      double sum = 0;
      for (double v : ms) sum += v;
      std::printf("RESULT index_search vectors=%zu lists=%zu nprobe=%zu queries_per_call=%d threads=%d iters=%d | ms mean=%.3f p50=%.3f p99=%.3f max=%.3f\n",
                  ix.ntotal, ix.nlist, ix.nprobe, per, threads, iters, sum / double(ms.size()), ms[ms.size() / 2],
                  ms[std::min(ms.size() - 1, ms.size() * 99 / 100)], ms.back());
      return 0;
    }
    const std::string od = a.count("out") ? a["out"] : ".";
    const float rate = a.count("rate") ? float(std::atof(a["rate"].c_str())) : 1.f;
    ix.prepare(nq);
    std::vector<FeatureIndex::Hit> hits(static_cast<size_t>(nq));
    ix.search(q.data(), nq, pool, hits.data());
    std::ofstream fi(od + "/ids.i64", std::ios::binary), fd(od + "/dist.f32", std::ios::binary), fm(od + "/mixed.f32", std::ios::binary);
    std::vector<float> m(768);
    for (int i = 0; i < nq; ++i) {
      const FeatureIndex::Hit& h = hits[size_t(i)];
      fi.write(reinterpret_cast<const char*>(h.id), sizeof h.id);
      fd.write(reinterpret_cast<const char*>(h.dist), sizeof h.dist);
      const float* qi = q.data() + size_t(i) * 768;
      if (!FeatureIndex::weighted(h, m.data())) std::memcpy(m.data(), qi, 768 * 4);
      else
        for (int c = 0; c < 768; ++c) m[size_t(c)] = m[size_t(c)] * rate + float(1.0 - double(rate)) * qi[c];
      fm.write(reinterpret_cast<const char*>(m.data()), 768 * 4);
    }
    std::printf("searched %d queries\n", nq);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
