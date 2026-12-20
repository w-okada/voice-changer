// rvc-native tools: PCM16 mono WAV or raw .f32 reader, and small statistics helpers.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rvcn_tools {

inline std::vector<float> read_audio(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<char> b(size_t(f.tellg()));
  f.seekg(0);
  f.read(b.data(), std::streamsize(b.size()));
  std::vector<float> out;
  if (b.size() > 12 && std::memcmp(b.data(), "RIFF", 4) == 0) {
    size_t o = 12;
    int ch = 1, bits = 16;
    while (o + 8 <= b.size()) {
      uint32_t n;
      std::memcpy(&n, &b[o + 4], 4);
      if (std::memcmp(&b[o], "fmt ", 4) == 0) {
        uint16_t c, bp;
        std::memcpy(&c, &b[o + 10], 2);
        std::memcpy(&bp, &b[o + 22], 2);
        ch = c;
        bits = bp;
      } else if (std::memcmp(&b[o], "data", 4) == 0) {
        if (bits != 16 || ch != 1) throw std::runtime_error("wav: only PCM16 mono is supported");
        if (o + 8 + n > b.size()) n = uint32_t(b.size() - o - 8);
        out.resize(n / 2);
        for (size_t i = 0; i < out.size(); ++i) {
          int16_t s;
          std::memcpy(&s, &b[o + 8 + 2 * i], 2);
          out[i] = float(s) / 32768.0f;
        }
        return out;
      }
      o += 8 + size_t(n) + (n & 1);
    }
    throw std::runtime_error("wav: data chunk not found");
  }
  out.resize(b.size() / 4);
  std::memcpy(out.data(), b.data(), out.size() * 4);
  return out;
}

// accumulates signal and error energy
struct Snr {
  double s = 0, e = 0, mx = 0;
  void add(const float* ref, const float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      const double d = double(x[i]) - ref[i];
      s += double(ref[i]) * ref[i];
      e += d * d;
      mx = std::max(mx, std::fabs(d));
    }
  }
  double db() const { return e > 0 ? 10.0 * std::log10(s / e) : 999.0; }
};

// raw F0 comparison: voicing mismatches and cent error over frames voiced in both
struct F0Cmp {
  long frames = 0, voiced = 0, uv_mismatch = 0;
  double cent_sum = 0, cent_max = 0;
  void add(const double* ref, const double* x, int n) {
    for (int i = 0; i < n; ++i) {
      ++frames;
      if ((ref[i] > 0) != (x[i] > 0)) { ++uv_mismatch; continue; }
      if (ref[i] <= 0) continue;
      ++voiced;
      const double c = std::fabs(1200.0 * std::log2(x[i] / ref[i]));
      cent_sum += c;
      cent_max = std::max(cent_max, c);
    }
  }
};

}  // namespace rvcn_tools
