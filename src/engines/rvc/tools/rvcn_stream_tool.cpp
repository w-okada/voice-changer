// rvc-native: exercises the core API (rvcn_stream_*) on any backend; C API only (links librvcn).
//   rvcn_stream_tool --backends
//   rvcn_stream_tool --backend cpu|tensorrt|directml|metal|rocm --synth X.pth --hubert hubert_base.pt [--rmvpe rmvpe.pt] --wav in.wav
//     --wav: PCM16 mono WAV or raw float32 (.f32); the samples are taken to be at --in-rate
//     [--in-rate HZ --out-rate HZ]   sample rates of the input / output (default: 16000 / the rate of the model)
//     [--chunk-sec 0.08 --context-sec 0.4 --crossfade-sec 0.05 --sola-sec 0.01] [--f0 rolling|full]
//     [--lite-mode 0|1|2]     rvcn_stream_config.lite_mode (0: original)
//     [--causal-hubert X.pt]  causal HuBERT file (lite mode 2 on the cpu backend)
//     [--pitch-shift st] [--speaker-id N]
//     [--threads 4 --pin 0,2,4,6] [--device N] [--precision default|fp32|fp16] [--cache DIR] [--seed N]
//     [--index X.index --index-ratio 0..1 --protect 0..0.5]   feature index (faiss IVF Flat file)
//     [--highpass HZ] [--lowpass HZ] [--gate-db DB] [--level-match RATE]   noise control (rvcn_stream_set_noise): each
//                             option turns its step on
//     [--index-switch C:R:P]  after C chunks of input call rvcn_stream_set_index(R, P) (change while running)
//     [--chunks N]            convert the first N chunks of the file (default: all whole chunks of the file)
//     [--split chunk|all|prime|random|N]   how the input is cut into rvcn_stream_process calls: one chunk per call
//                             (default), everything in one call, lengths cycling through primes, random lengths
//                             (1..3 chunks, fixed seed), or N samples per call.  The output must not depend on it.
//     [--out-cap N]           room given for output per call (default: what rvcn_stream_output_bound says)
//     [--flush]               call rvcn_stream_flush at the end and append what it returns
//     [--out out.f32]         raw float32 output (output rate, mono)
//     [--ref ref.f32]         SNR of the output against a raw float32 file (e.g. the CPU backend's output)
//     [--iters N --warmup W --period-ms P]   speed: N calls of one chunk (looping over the file), continuous or one per P ms
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "audio_in.hpp"
#include "rvcn/rvcn.h"

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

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
  std::printf("rvcn ABI %d | backends:", rvcn_abi_version());
  for (int b = 0; b < RVCN_BACKEND_COUNT; ++b) {
    char why[600];
    const int ok = rvcn_backend_status(b, why, sizeof why);
    std::printf(" %s=%s", rvcn_backend_name(b), ok ? "available" : "unavailable");
    if (!ok && a.count("backends")) std::printf(" (%s)", why);
  }
  std::printf("\n");
  if (a.count("backends")) return 0;
  if (!a.count("synth") || !a.count("hubert") || !a.count("wav")) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_stream_tool.cpp\n");
    return 2;
  }
  rvcn_stream_config c;
  rvcn_stream_config_init(&c);
  const std::string bn = a.count("backend") ? a["backend"] : "cpu";
  c.backend = -1;
  for (int b = 0; b < RVCN_BACKEND_COUNT; ++b)
    if (bn == rvcn_backend_name(b)) c.backend = b;
  c.synth_path = a["synth"].c_str();
  c.hubert_path = a["hubert"].c_str();
  c.rmvpe_path = a.count("rmvpe") ? a["rmvpe"].c_str() : nullptr;
  c.cache_dir = a.count("cache") ? a["cache"].c_str() : nullptr;
  auto getd = [&](const char* k, double d) { return a.count(k) ? std::atof(a[k].c_str()) : d; };
  c.in_sample_rate = geti("in-rate", 0);
  c.out_sample_rate = geti("out-rate", 0);
  c.chunk_sec = getd("chunk-sec", 0.08);
  c.context_sec = getd("context-sec", 0.4);
  c.crossfade_sec = getd("crossfade-sec", 0.05);
  c.sola_sec = getd("sola-sec", 0.01);
  c.f0_mode = a.count("f0") && a["f0"] == "full" ? RVCN_F0_FULL : RVCN_F0_ROLLING;
  c.lite_mode = geti("lite-mode", RVCN_LITE_MODE_ORIGINAL);
  c.causal_hubert_path = a.count("causal-hubert") ? a["causal-hubert"].c_str() : nullptr;
  c.threads = geti("threads", 4);
  c.device = geti("device", -1);
  c.speaker_id = geti("speaker-id", 0);
  c.pitch_shift = float(getd("pitch-shift", 0.0));
  c.seed = a.count("seed") ? std::strtoull(a["seed"].c_str(), nullptr, 10) : 0;
  c.index_path = a.count("index") ? a["index"].c_str() : nullptr;
  c.index_ratio = float(getd("index-ratio", 0.0));
  if (a.count("protect")) c.protect = float(std::atof(a["protect"].c_str()));
  const std::string pr = a.count("precision") ? a["precision"] : "default";
  c.precision = pr == "fp32" ? RVCN_PRECISION_FP32 : pr == "fp16" ? RVCN_PRECISION_FP16 : RVCN_PRECISION_DEFAULT;
  std::vector<int32_t> cpus;
  if (a.count("pin")) {
    const std::string& s = a["pin"];
    for (size_t p = 0; p < s.size();) {
      cpus.push_back(std::atoi(s.c_str() + p));
      p = s.find(',', p);
      if (p == std::string::npos) break;
      ++p;
    }
    if (int(cpus.size()) >= c.threads) {
      c.cpus = cpus.data();
      c.n_cpus = c.threads;
    }
  }
  std::vector<float> wav;
  try {
    wav = rvcn_tools::read_audio(a["wav"]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  rvcn_stream* s = nullptr;
  const double t0 = now_ms();
  int rc = rvcn_stream_create(&c, &s);
  if (rc != RVCN_OK) {
    std::fprintf(stderr, "create failed (rc=%d): %s\n", rc, rvcn_last_error(nullptr));
    return 1;
  }
  rvcn_stream_info info;
  rvcn_stream_get_info(s, &info);
  std::printf("STREAM backend=%s model_rate=%d in_rate=%d out_rate=%d has_f0=%d speakers=%d chunk_in=%d chunk_out=%d window=%d\n"
              "  chunk_sec=%.2f context_sec=%.2f crossfade_sec=%.2f sola_sec=%.2f lite_mode=%d causal_hubert=%d join_crossfade_sec=%.2f latency_sec=%.6f "
              "(resample in %.6f out %.6f) speaker_needs_rebuild=%d | create %.0f ms\n  %s\n",
              rvcn_backend_name(info.backend), info.model_sample_rate, info.in_sample_rate, info.out_sample_rate, info.has_f0, info.n_speakers,
              info.chunk_in_samples, info.chunk_out_samples, info.window_samples, info.chunk_sec, info.context_sec, info.crossfade_sec,
              info.sola_sec, info.lite_mode, info.causal_hubert, info.join_crossfade_sec, info.latency_sec, info.resample_delay_in_sec, info.resample_delay_out_sec, info.speaker_needs_rebuild, now_ms() - t0,
              info.description);
  if (info.index_loaded)
    std::printf("INDEX vectors=%lld lists=%lld memory=%.1f MB load=%.1f ms queries_per_call=%d ratio=%.2f protect=%.2f\n", (long long)info.index_vectors,
                (long long)info.index_lists, double(info.index_bytes) / 1048576.0, info.index_load_ms, info.index_queries, c.index_ratio, c.protect);
  if (a.count("highpass") || a.count("lowpass") || a.count("gate-db") || a.count("level-match")) {
    rvcn_noise_config nz;
    rvcn_noise_config_init(&nz);
    if ((nz.highpass = a.count("highpass") ? 1 : 0)) nz.highpass_hz = float(std::atof(a["highpass"].c_str()));
    if ((nz.lowpass = a.count("lowpass") ? 1 : 0)) nz.lowpass_hz = float(std::atof(a["lowpass"].c_str()));
    if ((nz.gate = a.count("gate-db") ? 1 : 0)) nz.gate_db = float(std::atof(a["gate-db"].c_str()));
    if ((nz.level_match = a.count("level-match") ? 1 : 0)) nz.level_match_rate = float(std::atof(a["level-match"].c_str()));
    if (rvcn_stream_set_noise(s, &nz) != RVCN_OK) {
      std::fprintf(stderr, "set_noise failed: %s\n", rvcn_last_error(nullptr));
      return 1;
    }
    std::printf("NOISE highpass=%d (%.0f Hz) lowpass=%d (%.0f Hz) gate=%d (%.1f dB) level_match=%d (rate %.2f)\n", nz.highpass, nz.highpass_hz,
                nz.lowpass, nz.lowpass_hz, nz.gate, nz.gate_db, nz.level_match, nz.level_match_rate);
  }
  size_t switch_at = size_t(-1);
  float switch_ratio = 0.f, switch_protect = 0.5f;
  if (a.count("index-switch")) {
    unsigned long long b = 0;
    if (std::sscanf(a["index-switch"].c_str(), "%llu:%f:%f", &b, &switch_ratio, &switch_protect) != 3) {
      std::fprintf(stderr, "--index-switch expects C:R:P\n");
      return 1;
    }
    switch_at = size_t(b);
  }
  // chunk length on the input side as an exact fraction: chunk_sec * in_rate
  const double chunk_in_exact = info.chunk_sec * info.in_sample_rate;
  const size_t bi = size_t(info.chunk_in_samples), bo = size_t(info.chunk_out_samples);
  size_t nb = size_t(double(wav.size()) / chunk_in_exact);
  if (a.count("chunks")) nb = std::min(nb, size_t(geti("chunks", 0)));
  const size_t n_total = size_t(std::floor(double(nb) * chunk_in_exact + 1e-6));
  const std::string split = a.count("split") ? a["split"] : "chunk";
  static const size_t primes[] = {1, 2, 3, 5, 7, 11, 13, 17, 97, 251, 331, 1009, 1279, 2003, 4099, 7919};
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  std::vector<float> out;
  out.reserve(size_t(double(n_total) * info.out_sample_rate / info.in_sample_rate) + 2 * bo + 4096);
  std::vector<float> obuf;
  size_t calls = 0, max_n = 0, empty_calls = 0;
  double max_call_ms = 0;
  const int out_cap_opt = geti("out-cap", -1);
  bool switched = false;
  for (size_t pos = 0; pos < n_total;) {
    size_t n;
    if (split == "chunk") n = size_t(std::floor(double(calls + 1) * chunk_in_exact + 1e-6)) - pos;
    else if (split == "all") n = n_total;
    else if (split == "prime") n = primes[calls % (sizeof primes / sizeof primes[0])];
    else if (split == "random") {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      n = 1 + size_t((rng >> 33) % (3 * bi));
    } else n = size_t(std::max(1, std::atoi(split.c_str())));
    n = std::min(n, n_total - pos);
    if (!switched && switch_at != size_t(-1) && pos >= size_t(std::floor(double(switch_at) * chunk_in_exact + 1e-6))) {
      rc = rvcn_stream_set_index(s, switch_ratio, switch_protect);
      std::printf("INDEX switch at chunk %zu: ratio=%.2f protect=%.2f rc=%d\n", switch_at, switch_ratio, switch_protect, rc);
      switched = true;
    }
    const int64_t bound = out_cap_opt >= 0 ? out_cap_opt : rvcn_stream_output_bound(s, int64_t(n));
    obuf.resize(size_t(bound));
    int32_t got = 0;
    const double tc = now_ms();
    rc = rvcn_stream_process(s, wav.data() + pos, int32_t(n), obuf.data(), int32_t(bound), &got);
    max_call_ms = std::max(max_call_ms, now_ms() - tc);
    if (rc != RVCN_OK) {
      std::fprintf(stderr, "process failed (rc=%d): %s\n", rc, rvcn_last_error(nullptr));
      return 1;
    }
    out.insert(out.end(), obuf.begin(), obuf.begin() + got);
    pos += n;
    ++calls;
    max_n = std::max(max_n, n);
    empty_calls += got == 0;
  }
  rvcn_stream_position ps;
  rvcn_stream_get_position(s, &ps);
  // whatever did not fit (only with --out-cap): fetch with calls without input
  obuf.resize(bo + 16);
  while (ps.pending_output > 0) {
    int32_t got = 0;
    rvcn_stream_process(s, nullptr, 0, obuf.data(), int32_t(obuf.size()), &got);
    out.insert(out.end(), obuf.begin(), obuf.begin() + got);
    rvcn_stream_get_position(s, &ps);
  }
  std::printf("POSITION input=%lld output=%lld chunks=%lld input_end=%lld buffered_input=%lld pending_output=%lld\n", (long long)ps.input_samples,
              (long long)ps.output_samples, (long long)ps.chunks, (long long)ps.input_end, (long long)ps.buffered_input, (long long)ps.pending_output);
  if (a.count("flush")) {
    size_t flushed = 0;
    for (;;) {
      int32_t got = 0;
      rc = rvcn_stream_flush(s, obuf.data(), int32_t(obuf.size()), &got);
      if (rc != RVCN_OK || got == 0) break;
      out.insert(out.end(), obuf.begin(), obuf.begin() + got);
      flushed += size_t(got);
    }
    rvcn_stream_get_position(s, &ps);
    std::printf("FLUSH rc=%d samples=%zu | input=%lld output=%lld chunks=%lld\n", rc, flushed, (long long)ps.input_samples, (long long)ps.output_samples,
                (long long)ps.chunks);
  }
  {
    rvcn_noise_state ns;
    rvcn_stream_get_noise_state(s, &ns);
    if (ns.gated_chunks) std::printf("GATE chunks not converted=%lld of %lld\n", (long long)ns.gated_chunks, (long long)ps.chunks);
  }
  double peak = 0;
  long bad = 0;
  for (float v : out) {
    bad += !std::isfinite(v);
    peak = std::max(peak, double(std::fabs(v)));
  }
  std::printf("CONVERT chunks=%zu split=%s calls=%zu (longest input %zu samples, longest call %.2f ms, calls without output %zu) out=%zu samples = %.3f s "
              "peak=%.4f non_finite=%ld\n",
              nb, split.c_str(), calls, max_n, max_call_ms, empty_calls, out.size(), double(out.size()) / info.out_sample_rate, peak, bad);
  if (a.count("out")) {
    std::FILE* f = std::fopen(a["out"].c_str(), "wb");
    if (!f || std::fwrite(out.data(), 4, out.size(), f) != out.size()) {
      std::fprintf(stderr, "cannot write %s\n", a["out"].c_str());
      return 1;
    }
    std::fclose(f);
  }
  if (a.count("ref")) {
    std::FILE* f = std::fopen(a["ref"].c_str(), "rb");
    std::vector<float> ref(out.size());
    const size_t n = f ? std::fread(ref.data(), 4, ref.size(), f) : 0;
    if (f) std::fclose(f);
    if (n != out.size()) {
      std::fprintf(stderr, "reference has %zu samples, expected %zu\n", n, out.size());
      return 1;
    }
    double sig = 0, err = 0, worst = 1e9;
    size_t identical = 0;
    for (size_t b0 = 0; b0 < out.size(); b0 += bo) {
      double s2 = 0, e2 = 0;
      for (size_t i = b0; i < std::min(out.size(), b0 + bo); ++i) {
        s2 += double(ref[i]) * ref[i];
        e2 += double(ref[i] - out[i]) * (ref[i] - out[i]);
        identical += ref[i] == out[i];
      }
      sig += s2;
      err += e2;
      if (s2 > 1e-6) worst = std::min(worst, e2 > 0 ? 10 * std::log10(s2 / e2) : 999.0);
    }
    std::printf("COMPARE vs %s: SNR %.2f dB (worst chunk %.2f dB), bit-identical samples %zu / %zu\n", a["ref"].c_str(),
                err > 0 ? 10 * std::log10(sig / err) : 999.0, worst, identical, out.size());
  }
  // API behaviour: reset, pitch, speaker
  rc = rvcn_stream_reset(s);
  rvcn_stream_get_position(s, &ps);
  const int rp = rvcn_stream_set_pitch_shift(s, 3.f), rp2 = rvcn_stream_set_pitch_shift(s, c.pitch_shift);
  const int rs = rvcn_stream_set_speaker_id(s, info.n_speakers > 1 ? 1 : 0);
  std::printf("API reset rc=%d (input=%lld pending=%lld) set_pitch_shift rc=%d/%d set_speaker_id(other) rc=%d%s%s\n", rc, (long long)ps.input_samples,
              (long long)ps.pending_output, rp, rp2, rs, rs ? " : " : "", rs ? rvcn_last_error(nullptr) : "");
  if (rs == RVCN_OK) rvcn_stream_set_speaker_id(s, c.speaker_id);
  const int iters = geti("iters", 0), warm = geti("warmup", 20);
  if (iters > 0 && nb > 0) {
    const double period = a.count("period-ms") ? std::atof(a["period-ms"].c_str()) : 0.0;
    std::vector<double> v, vi, vr;
    double stage[3] = {0, 0, 0};
    std::vector<float> o(bo + 16);
    size_t at = 0;
    auto next = std::chrono::steady_clock::now();
    long late = 0;
    for (int i = 0; i < warm + iters; ++i) {
      if (period > 0) {
        next += std::chrono::microseconds(long(period * 1000));
        std::this_thread::sleep_until(next);
      }
      const double t = now_ms();
      if (at + bi > n_total) at = 0;
      int32_t got = 0;
      rvcn_stream_process(s, wav.data() + at, int32_t(bi), o.data(), int32_t(o.size()), &got);
      at += bi;
      const double d = now_ms() - t;
      if (i < warm) continue;
      v.push_back(d);
      vi.push_back(rvcn_stream_index_ms(s));
      vr.push_back(rvcn_stream_resample_ms(s));
      rvcn_times tm;
      rvcn_stream_get_times(s, &tm);
      stage[0] += tm.hubert_ms;
      stage[1] += tm.f0_ms;
      stage[2] += tm.synth_ms;
      late += period > 0 && d > period;
    }
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    std::printf("SPEED period_ms=%.0f iters=%d | per call mean %.3f p50 %.3f p99 %.3f max %.3f ms | calls longer than the period %ld\n", period,
                iters, sum / double(v.size()), v[v.size() / 2], v[std::min(v.size() - 1, size_t(0.99 * double(v.size())))], v.back(), late);
    std::printf("SPEED stages (mean, as reported by the backend): hubert %.3f f0 %.3f synth %.3f ms\n", stage[0] / double(v.size()),
                stage[1] / double(v.size()), stage[2] / double(v.size()));
    if (info.resample_delay_in_sec > 0 || info.resample_delay_out_sec > 0) {
      std::sort(vr.begin(), vr.end());
      double sr = 0;
      for (double x : vr) sr += x;
      std::printf("SPEED sample-rate conversion inside the call: mean %.4f p50 %.4f p99 %.4f max %.4f ms\n", sr / double(vr.size()), vr[vr.size() / 2],
                  vr[std::min(vr.size() - 1, size_t(0.99 * double(vr.size())))], vr.back());
    }
    if (info.index_loaded) {
      std::sort(vi.begin(), vi.end());
      double si = 0;
      for (double x : vi) si += x;
      std::printf("SPEED index search + mix inside the call: mean %.3f p50 %.3f p99 %.3f max %.3f ms\n", si / double(vi.size()), vi[vi.size() / 2],
                  vi[std::min(vi.size() - 1, size_t(0.99 * double(vi.size())))], vi.back());
    }
  }
  rvcn_stream_destroy(s);
  std::printf("OK\n");
  return 0;
}
