// rvc-native: the chunk join of the core API (include/rvcn/sola.hpp) on its own, on synthetic signals (no model needed).
// Two renderings of the same sound that differ like two consecutive chunks do (another phase for a pulse train, other
// noise for breath) are joined many times.
//   LEVEL  mean level at the middle of the join relative to the level outside it (0 dB: no flutter)
//   ERROR  voiced: energy of (joined - previous chunk continued) in the join, relative to the signal
//   rvcn_sola [--check]     --check: exit code 1 unless the expected properties hold
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rvcn/pipeline.hpp"
#include "rvcn/sola.hpp"

static const double kPi = 3.14159265358979323846;
static const int kRate = 40000;

struct Result { double level_db, error_db; };

// f0 > 0: voiced (harmonics up to 4 kHz, 1/k), f0 = 0: noise
static Result run(double f0, int xf_ms, int sola_ms, bool correct) {
  const int xf = kRate * xf_ms / 1000, sola = kRate * sola_ms / 1000, trials = 100;
  std::vector<float> fade(size_t(xf), 0.f), prev(size_t(xf) + 8), next(size_t(xf + sola) + 8), out(size_t(xf), 0.f);
  for (int i = 0; i < xf; ++i) {
    const double s = std::sin(0.5 * kPi * (i + 0.5) / xf);
    fade[size_t(i)] = float(s * s);
  }
  rvcn::NormalRng rng;
  rng.seed(5);
  double mid = 0, ref = 0, err = 0, sig = 0;
  for (int t = 0; t < trials; ++t) {
    if (f0 > 0) {
      const double ph = double(t) / trials;  // phase difference between the two chunks, in periods
      auto wave = [&](double pos) {
        double v = 0;
        for (int k = 1; k * f0 < 4000; ++k) v += std::cos(2 * kPi * k * pos + 1.7 * k * k) / k;
        return float(0.1 * v);
      };
      for (int i = 0; i < xf; ++i) prev[size_t(i)] = wave(i * f0 / kRate);
      for (int i = 0; i < xf + sola; ++i) next[size_t(i)] = wave(i * f0 / kRate + ph);
    } else {
      rng.fill(prev.data(), size_t(xf));
      rng.fill(next.data(), size_t(xf + sola));
    }
    const rvcn::SolaJoin j = rvcn::sola_search(next.data(), prev.data(), xf, sola);
    rvcn::sola_mix(next.data() + j.offset, prev.data(), fade.data(), xf, correct ? j.rho : 1.f, out.data());
    for (int i = 0; i < xf; ++i) {
      const double o = out[size_t(i)], p = prev[size_t(i)];
      if (i >= xf * 2 / 5 && i < xf * 3 / 5) mid += o * o, ref += p * p;
      err += (o - p) * (o - p);
      sig += p * p;
    }
  }
  return {10 * std::log10(mid / ref), 10 * std::log10(std::max(1e-12, err / sig))};
}

int main(int argc, char** argv) {
  const bool check = argc > 1 && std::strcmp(argv[1], "--check") == 0;
  bool ok = true;
  auto want = [&](bool c, const char* what) {
    if (!c) std::printf("FAILED: %s\n", what), ok = false;
  };
  for (double f0 : {0.0, 70.0, 85.0, 110.0, 150.0, 220.0}) {
    for (int sola : {0, 10, 20}) {
      const Result plain = run(f0, 50, sola, false), fixed = run(f0, 50, sola, true);
      if (f0 > 0) std::printf("voiced %3.0f Hz", f0);
      else std::printf("noise        ");
      std::printf(" | search %2d ms | level: plain %6.2f dB, corrected %6.2f dB", sola, plain.level_db, fixed.level_db);
      if (f0 > 0) std::printf(" | error: plain %6.1f dB, corrected %6.1f dB", plain.error_db, fixed.error_db);
      std::printf("\n");
      if (f0 == 0) want(std::fabs(fixed.level_db) < 0.3 && plain.level_db < -2.0, "noise keeps its level across the join");
      if (f0 > 0 && sola >= 1000.0 / f0) want(std::fabs(fixed.level_db) < 0.1 && fixed.error_db < -20, "an aligned voiced join is transparent");
    }
  }
  // identical sides: bit-exact with the plain crossfade
  float a[4] = {0.3f, -0.2f, 0.5f, 0.1f}, w[4] = {0.1f, 0.4f, 0.6f, 0.9f}, o[4];
  rvcn::sola_mix(a, a, w, 4, 1.f, o);
  for (int i = 0; i < 4; ++i) want(o[i] == a[i] * w[i] + a[i] * (1.f - w[i]), "rho = 1 is the plain crossfade");
  // silence on either side must not be boosted or produce NaN
  float z[8] = {}, c[4] = {0.5f, 0.5f, 0.5f, 0.5f};
  for (const auto& [n, p] : {std::pair<const float*, const float*>{z, c}, {c, z}, {z, z}}) {
    const rvcn::SolaJoin j = rvcn::sola_search(n, p, 4, 0);
    want(j.rho == 1.f && j.offset == 0, "silence is not corrected");
  }
  // search and mix together, 10 ms crossfade and search
  {
    const int xf = kRate / 100, sola = kRate / 100;
    std::vector<float> fade(size_t(xf), 0.f), prev(size_t(xf), 0.f), next(size_t(xf + sola), 0.f), out(size_t(xf), 0.f);
    for (int i = 0; i < xf; ++i) {
      const double s = std::sin(0.5 * kPi * (i + 0.5) / xf);
      fade[size_t(i)] = float(s * s);
    }
    // the same waveform on both sides is not boosted, however quiet it is
    for (double level : {-20.0, -60.0, -70.0, -80.0}) {
      const double amp = std::sqrt(2.0) * std::pow(10.0, level / 20);
      for (int i = 0; i < xf + sola; ++i) next[size_t(i)] = float(amp * std::sin(2 * kPi * 200 * i / kRate));
      std::copy_n(next.begin(), xf, prev.begin());
      const rvcn::SolaJoin j = rvcn::sola_search(next.data(), prev.data(), xf, sola);
      rvcn::sola_mix(next.data() + j.offset, prev.data(), fade.data(), xf, j.rho, out.data());
      double eo = 0, ep = 0;
      for (int i = xf * 2 / 5; i < xf * 3 / 5; ++i) {
        eo += double(out[size_t(i)]) * out[size_t(i)];
        ep += double(prev[size_t(i)]) * prev[size_t(i)];
      }
      const double gain = 10 * std::log10(eo / ep);
      std::printf("same waveform, %3.0f dBFS | level at the middle %+.2f dB\n", level, gain);
      want(std::fabs(gain) < 0.05, "a quiet join of the same waveform is not boosted");
    }
    // the search ends on silence: the running energy has to leave no residue that counts as sound
    std::fill(prev.begin(), prev.end(), 0.1f);
    std::fill(next.begin(), next.end(), 0.f);
    std::fill_n(next.begin(), xf, -0.1f);
    const rvcn::SolaJoin j = rvcn::sola_search(next.data(), prev.data(), xf, sola);
    want(j.offset == sola && j.rho == 1.f, "a join into silence found by the search is not corrected");
  }
  if (check) std::printf("%s\n", ok ? "OK" : "NOT OK");
  return check && !ok ? 1 : 0;
}
