// rvc-native: the sample-rate converter of the core API (include/rvcn/resample.hpp) on its own: characteristics,
// measured tone quality, independence from the call pattern, speed, and file conversion.
//   rvcn_resample --from HZ --to HZ [--zeros 64 --beta 10 --cutoff 0.95]   (default: what the core API uses for the pair)
//     [--in in.f32 --out out.f32]   convert a raw float32 file (the output starts with the filter delay, as in the stream)
//     [--brief]                     one summary line only
//   rvcn_resample --check           every rate the core API accepts can be converted (exit code 1 if not)
// Frequencies are given relative to fn = min(from, to) / 2 (the Nyquist frequency of the lower rate).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include "audio_in.hpp"
#include "rvcn/resample.hpp"

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static const double kPi = 3.14159265358979323846;

// Model rates 32 / 40 / 48 kHz, input and output rates 8000..192000 Hz.
static int check() {
  bool ok = true;
  auto want = [&](bool c, const char* what, int from, int to) {
    if (!c) std::printf("FAILED: %s (%d -> %d)\n", what, from, to), ok = false;
  };
  const rvcn::ResampleQuality normal;
  int pairs = 0, narrow = 0;
  auto pair = [&](int from, int to) {
    const rvcn::ResampleQuality q = rvcn::Resampler::default_quality(from, to);
    ++pairs;
    want(rvcn::Resampler::table_size(from, to, q.zeros) <= rvcn::Resampler::kMaxTable, "the table fits", from, to);
    if (q.zeros == normal.zeros) return;
    ++narrow;
    want(from % 100 != 0 || to % 100 != 0, "multiples of 100 Hz get the normal quality", from, to);
  };
  for (int rate = 8000; rate <= 192000; ++rate) {
    pair(rate, 16000);
    for (int model : {32000, 40000, 48000}) pair(model, rate);
  }
  std::printf("%d pairs, %d of them with the shorter filter\n", pairs, narrow);
  // the converters themselves: the longest tables, and the highest common rate
  struct Case { int from, to, zeros; };
  for (const Case& c : {Case{191999, 16000, 32}, Case{40000, 191999, 32}, Case{192000, 16000, 64}, Case{40000, 192000, 64}}) {
    try {
      const rvcn::Resampler r(c.from, c.to);
      const double delay = double(c.zeros) / std::min(c.from, c.to);
      want(std::fabs(r.delay_sec() - delay) <= 1.0 / c.from, "the delay is that of the expected filter", c.from, c.to);
      std::printf("%6d -> %6d | taps %4zu table %8.1f kB delay %.3f ms\n", c.from, c.to, r.taps(), double(r.table_bytes()) / 1000.0, r.delay_sec() * 1e3);
    } catch (const std::exception& e) {
      want(false, e.what(), c.from, c.to);
    }
  }
  std::printf("%s\n", ok ? "OK" : "NOT OK");
  return ok ? 0 : 1;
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
  if (a.count("check")) return check();
  if (!a.count("from") || !a.count("to")) {
    std::fprintf(stderr, "usage: see the head of tools/rvcn_resample.cpp\n");
    return 2;
  }
  const int from = std::atoi(a["from"].c_str()), to = std::atoi(a["to"].c_str());
  rvcn::ResampleQuality q = rvcn::Resampler::default_quality(from, to);
  if (a.count("zeros")) q.zeros = std::atoi(a["zeros"].c_str());
  if (a.count("beta")) q.beta = std::atof(a["beta"].c_str());
  if (a.count("cutoff")) q.cutoff = std::atof(a["cutoff"].c_str());
  try {
    const double tb = now_ms();
    rvcn::Resampler r(from, to, q);
    const double build_ms = now_ms() - tb;
    const bool brief = a.count("brief") != 0;
    if (a.count("in")) {
      std::vector<float> in = rvcn_tools::read_audio(a["in"]);
      std::vector<float> out(r.max_out(in.size()));
      const size_t n = r.process(in.data(), in.size(), out.data());
      std::FILE* f = std::fopen(a["out"].c_str(), "wb");
      if (!f || std::fwrite(out.data(), 4, n, f) != n) {
        std::fprintf(stderr, "cannot write %s\n", a["out"].c_str());
        return 1;
      }
      std::fclose(f);
      std::printf("FILE %d -> %d: %zu -> %zu samples, delay %.6f s\n", from, to, in.size(), n, r.delay_sec());
      return 0;
    }
    if (r.identity()) {
      std::printf("RESAMPLE %d -> %d: same rate, samples are copied (no filter, no delay)\n", from, to);
      return 0;
    }
    const double fn = 0.5 * std::min(from, to);
    if (!brief)
      std::printf("RESAMPLE %d -> %d | L=%zu M=%zu taps/phase=%zu table=%.1f kB build=%.2f ms | zeros=%d beta=%.1f cutoff=%.3f | delay %zu input samples = %.4f ms\n",
                  from, to, r.l(), r.m(), r.taps(), double(r.table_bytes()) / 1024.0, build_ms, q.zeros, q.beta, q.cutoff, r.half_taps(),
                  r.delay_sec() * 1e3);
    // ---- characteristics of the filter actually used (all phases together = the prototype at the rate from * L)
    const size_t L = r.l(), T = r.taps(), H = r.half_taps();
    const std::vector<float>& tab = r.table();
    auto gain_db = [&](double f_hz) {
      double re = 0, im = 0;
      const double w = 2 * kPi * f_hz / double(from);
      for (size_t p = 0; p < L; ++p) {
        const double frac = double(p) / double(L);
        for (size_t t = 0; t < T; ++t) {
          const double x = (double(t) - double(H) + 1.0) - frac;
          const double c = double(tab[p * T + t]);
          re += c * std::cos(w * x);
          im -= c * std::sin(w * x);
        }
      }
      return 20 * std::log10(std::max(1e-12, std::sqrt(re * re + im * im) / double(L)));
    };
    // The grid must stay affordable for large L: cap the work at about 4e8 terms.
    const double top = std::min(6.0, 0.5 * double(from) * double(L) / fn);
    size_t steps = 3000;
    while (steps > 300 && double(steps) * double(L) * double(T) > 4e8) steps /= 2;
    double ripple_08 = 0, ripple_085 = 0, e01 = 0, e1 = 0, e3 = 0, stop_at_fn = 0, worst_stop = -999, worst_105 = -999, worst_11 = -999, s60 = -1, s80 = -1;
    bool f01 = false, f1 = false, f3 = false;
    std::vector<std::pair<double, double>> curve;
    for (size_t i = 0; i <= steps; ++i) {
      const double x = top * double(i) / double(steps);  // relative to fn
      const double g = gain_db(x * fn);
      curve.push_back({x, g});
      if (x <= 0.8) ripple_08 = std::max(ripple_08, std::fabs(g));
      if (x <= 0.85) ripple_085 = std::max(ripple_085, std::fabs(g));
      if (!f01 && g < -0.1) f01 = true, e01 = x;
      if (!f1 && g < -1) f1 = true, e1 = x;
      if (!f3 && g < -3) f3 = true, e3 = x;
      if (x >= 1.0) worst_stop = std::max(worst_stop, g);
      if (x >= 1.05) worst_105 = std::max(worst_105, g);
      if (x >= 1.1) worst_11 = std::max(worst_11, g);
    }
    stop_at_fn = gain_db(fn);
    for (size_t i = curve.size(); i-- > 0;) {  // from the top: the lowest frequency above which the gain stays below the level
      if (s80 < 0 && curve[i].second > -80) s80 = i + 1 < curve.size() ? curve[i + 1].first : -1;
      if (s60 < 0 && curve[i].second > -60) s60 = i + 1 < curve.size() ? curve[i + 1].first : -1;
    }
    // ---- measured: tones through the converter, compared with the ideal delayed tone
    auto tone_snr = [&](double f_hz, double* level_db) {
      rvcn::Resampler rr(from, to, q);
      const size_t n = size_t(from) / 2;  // 0.5 s
      std::vector<float> in(n), out(rr.max_out(n));
      for (size_t i = 0; i < n; ++i) in[i] = float(0.5 * std::sin(2 * kPi * f_hz * double(i) / from));
      const size_t k = rr.process(in.data(), n, out.data());
      const double delay = rr.delay_sec();
      const size_t skip = size_t(2 * delay * to) + 16;
      double sig = 0, err = 0, pw = 0;
      for (size_t i = skip; i < k; ++i) {
        const double ideal = 0.5 * std::sin(2 * kPi * f_hz * (double(i) / to - delay));
        sig += ideal * ideal;
        err += (out[i] - ideal) * (out[i] - ideal);
        pw += double(out[i]) * out[i];
      }
      if (level_db) *level_db = 10 * std::log10(std::max(1e-30, pw / double(k - skip)) / 0.125);
      return 10 * std::log10(sig / std::max(1e-30, err));
    };
    // ---- independence from the call pattern
    bool split_ok = true;
    {
      const size_t n = size_t(from);
      std::vector<float> in(n);
      uint32_t s = 12345;
      for (float& v : in) {
        s = s * 1664525u + 1013904223u;
        v = float(int32_t(s)) / 2147483648.0f;
      }
      rvcn::Resampler r1(from, to, q), r2(from, to, q), r3(from, to, q);
      std::vector<float> o1(r1.max_out(n)), o2(o1.size() + 8), o3(o1.size() + 8);
      const size_t k1 = r1.process(in.data(), n, o1.data());
      size_t k2 = 0, k3 = 0;
      for (size_t i = 0; i < n; ++i) k2 += r2.process(&in[i], 1, o2.data() + k2);
      for (size_t i = 0, c = 0; i < n; ++c) {
        const size_t len = std::min(n - i, size_t(1 + (c * 7919) % 613));
        k3 += r3.process(&in[i], len, o3.data() + k3);
        i += len;
      }
      split_ok = k1 == k2 && k1 == k3 && k1 == r1.outputs_after(n) && std::memcmp(o1.data(), o2.data(), 4 * k1) == 0 &&
                 std::memcmp(o1.data(), o3.data(), 4 * k1) == 0;
    }
    // ---- speed: 80 ms pieces of noise, single thread
    double ms_per_80 = 0;
    {
      const size_t n = size_t(from) * 8 / 100;
      std::vector<float> in(n), out(r.max_out(n));
      uint32_t s = 777;
      for (float& v : in) {
        s = s * 1664525u + 1013904223u;
        v = float(int32_t(s)) / 2147483648.0f;
      }
      rvcn::Resampler rr(from, to, q);
      for (int i = 0; i < 50; ++i) rr.process(in.data(), n, out.data());
      const int reps = 500;
      const double t0 = now_ms();
      for (int i = 0; i < reps; ++i) rr.process(in.data(), n, out.data());
      ms_per_80 = (now_ms() - t0) / reps;
    }
    double lv = 0;
    const double snr_1k = tone_snr(1000.0, nullptr);
    const double snr_07 = tone_snr(0.7 * fn, nullptr);
    double alias_db = 0;  // downsampling: a tone 10 % above the output Nyquist; what is left of it is alias
    if (to < from) tone_snr(1.1 * fn, &alias_db);
    if (brief) {
      std::printf("%6d -> %6d | taps %4zu delay %.3f ms | ripple<=0.8fn %.4f dB | -0.1dB %.3f -1dB %.3f -3dB %.3f fn | at fn %.1f dB | worst >=fn %.1f, >=1.05fn %.1f, >=1.1fn %.1f dB | "
                  "-80dB from %.3f fn | tone SNR 1k %.1f, 0.7fn %.1f dB | split %s | %.4f ms / 80 ms\n",
                  from, to, T, r.delay_sec() * 1e3, ripple_08, e01, e1, e3, stop_at_fn, worst_stop, worst_105, worst_11, s80, snr_1k, snr_07,
                  split_ok ? "identical" : "DIFFERENT", ms_per_80);
      return split_ok ? 0 : 1;
    }
    std::printf("RESPONSE (fn = %.0f Hz) passband ripple: <=0.80 fn %.4f dB, <=0.85 fn %.4f dB | -0.1 dB at %.3f fn (%.0f Hz), -1 dB at %.3f fn, -3 dB at %.3f fn (%.0f Hz)\n",
                fn, ripple_08, ripple_085, e01, e01 * fn, e1, e3, e3 * fn);
    std::printf("RESPONSE stopband (alias / image rejection): at fn %.1f dB | worst >= fn %.1f dB, >= 1.05 fn %.1f dB, >= 1.10 fn %.1f dB | below -60 dB from %.3f fn, "
                "below -80 dB from %.3f fn (grid up to %.1f fn, %zu points)\n",
                stop_at_fn, worst_stop, worst_105, worst_11, s60, s80, top, steps + 1);
    std::printf("SWEEP gain [dB] at f/fn:");
    for (double x : {0.1, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0})
      if (x <= top) std::printf(" %.2f:%.2f", x, gain_db(x * fn));
    std::printf("\n");
    std::printf("TONES (measured through the converter, SNR against the ideal delayed tone):");
    for (double x : {0.02, 0.1, 0.3, 0.5, 0.7, 0.8}) std::printf(" %.0fHz:%.1fdB", x * fn, tone_snr(x * fn, &lv));
    std::printf(" | 1 kHz: %.1f dB\n", snr_1k);
    if (to < from) {
      std::printf("ALIAS (measured: level left of a tone above the output Nyquist, relative to the tone):");
      for (double x : {1.02, 1.05, 1.1, 1.2, 1.5, 1.9}) {
        if (x * fn >= 0.5 * from) break;
        tone_snr(x * fn, &lv);
        std::printf(" %.2ffn:%.1fdB", x, lv);
      }
      std::printf("\n");
    }
    std::printf("SPLIT 1 call / 1 sample per call / irregular lengths: %s (count = ceil(n*L/M): yes)\n", split_ok ? "bit-identical" : "DIFFERENT");
    std::printf("SPEED %.4f ms per 80 ms of input (single thread) = %.3f %% of real time\n", ms_per_80, ms_per_80 / 80.0 * 100.0);
    return split_ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
