// rvc-native: checks the incremental computation of the causal HuBERT (rvcn::CausalHubert, lite mode 2).
// The features of a file are computed three times: everything in one feed(), in blocks (the way a stream does), and
// in pieces of irregular length.  All three must agree up to rounding, and a second run after reset() must be
// bit-identical.  Also prints the time per block.
//   rvcn_causal_check --causal contentvec_causal.pt --wav in.wav
//     [--block 1280]          16 kHz samples per feed() of the block run
//     [--seconds 0]           use only the first N seconds (0: the whole file)
//     [--threads 4] [--fp32]  fp32 weight storage (default: fp16)
//     [--out feats.f32]       features of the one-call run, raw float32 [frames][768]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "audio_in.hpp"
#include "rvcn/causal_hubert.hpp"

using namespace rvcn;

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) return 2;
    k = k.substr(2);
    if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  auto geti = [&](const char* k, int d) { return a.count(k) ? std::atoi(a[k].c_str()) : d; };
  if (!a.count("causal") || !a.count("wav")) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_causal_check.cpp\n");
    return 2;
  }
  try {
    std::vector<float> wav = rvcn_tools::read_audio(a["wav"]);
    if (geti("seconds", 0) > 0) wav.resize(std::min(wav.size(), size_t(geti("seconds", 0)) * 16000));
    const int n = int(wav.size()), block = geti("block", 1280);
    const int frames = n >= 400 ? (n - 400) / 320 + 1 : 0;
    if (frames < 1 || block < 1) throw std::runtime_error("input too short / invalid --block");
    ThreadPool pool(geti("threads", 4));
    pth::Checkpoint ck(a["causal"]);
    CausalHubertOptions o;
    o.block_samples = block;
    o.keep_frames = frames;
    o.half = !a.count("fp32");
    const double t0 = now_ms();
    CausalHubert h(ck, o, pool);
    std::printf("causal hubert: left context %d frames, %.1f MB, built in %.0f ms | %d samples -> %d frames\n", h.left,
                double(h.arena_bytes()) / 1048576.0, now_ms() - t0, n, frames);
    const size_t N = size_t(frames) * CausalHubert::kD;
    auto take = [&](std::vector<float>& v) {
      if (h.frames() != frames) throw std::runtime_error("unexpected number of frames");
      v.resize(N);
      for (int i = 0; i < frames; ++i) std::memcpy(v.data() + size_t(i) * CausalHubert::kD, h.frame(i), sizeof(float) * CausalHubert::kD);
    };
    std::vector<float> one, blk, blk2, irr;
    h.feed(wav.data(), n);
    take(one);
    h.reset();
    std::vector<double> ms;
    for (int p = 0; p < n; p += block) {
      const double t = now_ms();
      h.feed(wav.data() + p, std::min(block, n - p));
      ms.push_back(now_ms() - t);
    }
    take(blk);
    for (double& v : h.prof) v = 0;
    h.reset();
    for (int p = 0; p < n; p += block) h.feed(wav.data() + p, std::min(block, n - p));
    take(blk2);
    const double prof_n = double(ms.size());
    double prof[5];
    for (int i = 0; i < 5; ++i) prof[i] = h.prof[i] / prof_n;
    h.reset();
    static const int primes[] = {1, 2, 3, 5, 7, 11, 13, 17, 97, 251, 331, 1009, 1279, 2003, 4099, 7919};
    for (int p = 0, k = 0; p < n; ++k) {
      const int m = std::min(primes[k % 16], n - p);
      h.feed(wav.data() + p, m);
      p += m;
    }
    take(irr);
    auto cmp = [&](const char* name, const std::vector<float>& x, const std::vector<float>& y) {
      double worst = 0, cs = 0, sq = 0;
      size_t same = 0;
      for (int i = 0; i < frames; ++i) {
        double d = 0, xx = 0, yy = 0;
        for (int c = 0; c < CausalHubert::kD; ++c) {
          const size_t j = size_t(i) * CausalHubert::kD + size_t(c);
          worst = std::max(worst, double(std::fabs(x[j] - y[j])));
          d += double(x[j]) * y[j];
          xx += double(x[j]) * x[j];
          yy += double(y[j]) * y[j];
          sq += double(x[j] - y[j]) * (x[j] - y[j]);
          same += x[j] == y[j];
        }
        cs += d / std::sqrt(xx * yy + 1e-30);
      }
      std::printf("%-34s max |diff| %.3e  rms diff %.3e  mean cosine %.9f  bit-identical %zu / %zu\n", name, worst, std::sqrt(sq / double(N)),
                  cs / frames, same, N);
      return worst;
    };
    double rms = 0;
    for (float v : one) rms += double(v) * v;
    std::printf("feature rms %.4f\n", std::sqrt(rms / double(N)));
    const double d1 = cmp("blocks vs one call", blk, one);
    const double d2 = cmp("irregular pieces vs one call", irr, one);
    const double d3 = cmp("blocks again after reset vs blocks", blk2, blk);
    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (size_t i = 1; i < ms.size(); ++i) sum += ms[i - 1];
    std::printf("block of %d samples: mean %.3f p50 %.3f max %.3f ms | conv %.3f proj %.3f pos %.3f attention %.3f ffn %.3f\n", block,
                ms.size() > 1 ? sum / double(ms.size() - 1) : ms[0], ms[ms.size() / 2], ms.back(), prof[0], prof[1], prof[2], prof[3], prof[4]);
    if (a.count("out")) {
      std::FILE* f = std::fopen(a["out"].c_str(), "wb");
      if (!f || std::fwrite(one.data(), 4, N, f) != N) throw std::runtime_error("cannot write " + a["out"]);
      std::fclose(f);
    }
    const bool ok = d1 < 2e-3 && d2 < 2e-3 && d3 == 0.0;
    std::printf(ok ? "OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
