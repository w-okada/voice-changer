// rvc-native: checks SynthOptions::skip_tail of the CPU engine.  Two pipelines with the same seed convert the same
// windows, one with skip_tail = 0 (everything computed) and one with skip_tail = N; the samples the second one
// returns must be bit-identical to the same samples of the first.  Also prints the time of the synthesizer.
//   rvcn_tail_check --synth X.pth --hubert hubert_base.pt [--rmvpe rmvpe.pt] --wav in.wav
//     [--skip-tail 4]         frames (10 ms) at the end that are context only
//     [--chunk-ms 80 --context-ms 400 --tail-ms 60]   window = context + chunk + tail; output = chunk + tail
//     [--chunks 50] [--threads 4] [--seed N] [--fp16]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "audio_in.hpp"
#include "rvcn/pipeline.hpp"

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
  if (!a.count("synth") || !a.count("hubert") || !a.count("wav")) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_tail_check.cpp\n");
    return 2;
  }
  try {
    const int chunk_ms = geti("chunk-ms", 80), context_ms = geti("context-ms", 400), tail_ms = geti("tail-ms", 60);
    const int skip_tail = geti("skip-tail", 4), chunks = geti("chunks", 50);
    const std::vector<float> wav = rvcn_tools::read_audio(a["wav"]);
    ThreadPool pool(geti("threads", 4));
    PipelineOptions o;
    o.window_samples = (context_ms + chunk_ms + tail_ms) * 16;
    o.block_samples = chunk_ms * 16;
    o.half_synth = a.count("fp16") > 0;
    if (a.count("seed")) o.seed = std::strtoull(a["seed"].c_str(), nullptr, 10);
    const std::string rmvpe = a.count("rmvpe") ? a["rmvpe"] : "";
    // the window gives T frames; the output starts (chunk + tail) before its end
    const int hubert_frames = (o.window_samples - 400) / 320 + 1;
    const int T = std::min(o.window_samples / 160, 2 * (hubert_frames + 1));
    o.skip_head = T - (chunk_ms + tail_ms) / 10;
    Pipeline full(a["synth"], a["hubert"], rmvpe, o, pool);
    o.skip_tail = skip_tail;
    Pipeline cut(a["synth"], a["hubert"], rmvpe, o, pool);
    const size_t n = size_t(cut.out_samples), B = size_t(o.block_samples);
    std::printf("TAIL_CHECK sr=%d has_f0=%d refinegan=%d frames=%d skip_head=%d skip_tail=%d out_samples full=%d cut=%d\n", full.sr, full.has_f0 ? 1 : 0,
                full.synth().refine ? 1 : 0, full.T, o.skip_head, skip_tail, full.out_samples, cut.out_samples);
    uint64_t mf = 0, mc = 0;
    for (int i = P_SRC; i < P_COUNT; ++i) {
      mf += full.synth().macs[i];
      mc += cut.synth().macs[i];
    }
    std::printf("  decoder multiply-accumulates per call: full %.1f M, cut %.1f M (%.1f %%)\n", double(mf) * 1e-6, double(mc) * 1e-6,
                mf ? 100.0 * double(mc) / double(mf) : 0.0);
    std::vector<float> of(size_t(full.out_samples) + 16), oc(n + 16);
    size_t diff = 0, total = 0;
    double sig = 0, err = 0, tf = 0, tc = 0;
    int done = 0;
    for (; done < chunks && size_t(done + 1) * B <= wav.size(); ++done) {
      const float* blk = wav.data() + size_t(done) * B;
      full.process_block(blk, of.data());
      cut.process_block(blk, oc.data());
      tf += full.ms_synth;
      tc += cut.ms_synth;
      for (size_t k = 0; k < n; ++k) {
        diff += std::memcmp(&of[k], &oc[k], 4) != 0;
        sig += double(of[k]) * of[k];
        err += double(of[k] - oc[k]) * (of[k] - oc[k]);
      }
      total += n;
    }
    if (done == 0) throw std::runtime_error("the input is shorter than one chunk");
    std::printf("  chunks=%d samples compared=%zu different=%zu SNR=%.2f dB | synth mean: full %.3f ms, cut %.3f ms\n", done, total, diff,
                err > 0 ? 10 * std::log10(sig / err) : 999.0, tf / done, tc / done);
    // RefineGAN draws its decoder noise inside the synthesizer with its own generator state, so two instances agree
    // only statistically; the check is meaningful for HiFi-GAN.
    if (full.synth().refine) {
      std::printf("SKIP (RefineGAN: not comparable sample by sample)\n");
      return 0;
    }
    std::printf(diff == 0 ? "OK\n" : "FAILED\n");
    return diff == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
