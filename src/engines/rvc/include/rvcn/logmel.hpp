// rvc-native: log-mel spectrogram shared by the pitch estimators (16 kHz, 1024-point Hann window, hop 160, 128 mels).
// Centred frames with reflected edges; |STFT| x filter bank, natural logarithm, floor 1e-5.  The filter bank follows the
// published definitions of librosa.filters.mel (HTK or Slaney scale, norm="slaney").
// The FFT is written for this project (no third-party FFT).  Clean-room: no code copied.
#pragma once
#include "nn.hpp"

namespace rvcn {

class LogMel {
 public:
  static constexpr int kMel = 128, kFft = 1024, kHop = 160;
  struct Config {
    double fmin = 30.0;         // lower edge of the first filter; the last one ends at 8000 Hz
    bool slaney_scale = false;  // false: HTK mel scale
    double power_eps = 0.0;     // added to |X|^2 before the square root
  };

  // samples: length of the input (> kFft / 2)
  void build(Arena& ar, int samples, const Config& c) {
    samples_ = samples;
    eps_ = c.power_eps;
    const int n2 = kFft / 2;
    win_ = ar.floats(kFft);
    for (int n = 0; n < kFft; ++n) win_[n] = float(0.5 - 0.5 * std::cos(2.0 * M_PI * n / kFft));
    tw_ = static_cast<double*>(ar.raw(sizeof(double) * size_t(n2)));  // e^{-2 pi i k / 512}, k < 256
    for (int k = 0; k < n2 / 2; ++k) {
      tw_[2 * k] = std::cos(2.0 * M_PI * k / n2);
      tw_[2 * k + 1] = -std::sin(2.0 * M_PI * k / n2);
    }
    tw2_ = static_cast<double*>(ar.raw(sizeof(double) * size_t(kFft + 2)));  // e^{-2 pi i k / 1024}, k <= 512
    for (int k = 0; k <= n2; ++k) {
      tw2_[2 * k] = std::cos(2.0 * M_PI * k / kFft);
      tw2_[2 * k + 1] = -std::sin(2.0 * M_PI * k / kFft);
    }
    rev_ = static_cast<int*>(ar.raw(sizeof(int) * size_t(n2)));
    for (int i = 0; i < n2; ++i) {
      int r = 0;
      for (int b = 0; b < 9; ++b) r |= ((i >> b) & 1) << (8 - b);
      rev_[i] = r;
    }
    const int nb = n2 + 1;
    const double m0 = hz2mel(c.fmin, c.slaney_scale), m1 = hz2mel(8000.0, c.slaney_scale);
    std::vector<double> pts(kMel + 2);
    for (int i = 0; i < kMel + 2; ++i) pts[size_t(i)] = mel2hz(m0 + (m1 - m0) * i / (kMel + 1), c.slaney_scale);
    mel_lo_ = static_cast<int*>(ar.raw(sizeof(int) * kMel));
    mel_n_ = static_cast<int*>(ar.raw(sizeof(int) * kMel));
    mel_w_ = ar.floats(size_t(kMel) * nb);
    for (int m = 0; m < kMel; ++m) {
      int lo = nb, hi = -1;
      for (int k = 0; k < nb; ++k) {
        const double f = 16000.0 * k / kFft;
        const double lower = (f - pts[size_t(m)]) / (pts[size_t(m) + 1] - pts[size_t(m)]);
        const double upper = (pts[size_t(m) + 2] - f) / (pts[size_t(m) + 2] - pts[size_t(m) + 1]);
        double v = lower < upper ? lower : upper;
        if (v < 0) v = 0;
        v *= 2.0 / (pts[size_t(m) + 2] - pts[size_t(m)]);
        mel_w_[size_t(m) * nb + k] = float(v);
        if (v > 0) {
          if (k < lo) lo = k;
          hi = k;
        }
      }
      mel_lo_[m] = lo <= hi ? lo : 0;
      mel_n_[m] = lo <= hi ? hi - lo + 1 : 0;
    }
  }

  // out: [frames][128], frames <= samples / 160 + 1
  void run(ThreadPool& pool, const float* wave, int frames, float* out) const {
    par_range(pool, frames, 4, [&](int a, int b) {
      for (int t = a; t < b; ++t) row(wave, t, out + size_t(t) * kMel);
    });
  }

  void row(const float* wave, int t, float* out) const {
    const int nb = kFft / 2 + 1;
    alignas(64) double z[kFft];
    alignas(64) float mag[kFft / 2 + 8];
    frame_mag(wave, t, z, mag);
    for (int m = 0; m < kMel; ++m) {
      const float* wv = mel_w_ + size_t(m) * nb + mel_lo_[m];
      const float* mg = mag + mel_lo_[m];
      float s = 0.f;
      for (int k = 0; k < mel_n_[m]; ++k) s += wv[k] * mg[k];
      out[m] = std::log(s < 1e-5f ? 1e-5f : s);
    }
  }

 private:
  // Slaney scale: linear below 1 kHz (200/3 Hz per mel), logarithmic above (27 mels per factor of 6.4)
  static double hz2mel(double f, bool slaney) {
    if (!slaney) return 2595.0 * std::log10(1.0 + f / 700.0);
    return f < 1000.0 ? f * 3.0 / 200.0 : 15.0 + std::log(f / 1000.0) * 27.0 / std::log(6.4);
  }
  static double mel2hz(double m, bool slaney) {
    if (!slaney) return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
    return m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * std::exp((m - 15.0) * std::log(6.4) / 27.0);
  }

  // |rfft| of one windowed frame (1024 real samples) through a 512-point complex FFT.
  void frame_mag(const float* wave, int frame, double* z, float* mag) const {
    const int n2 = kFft / 2;
    const int base = frame * kHop - n2;
    for (int n = 0; n < kFft; ++n) {
      int idx = base + n;
      if (idx < 0) idx = -idx;
      if (idx >= samples_) idx = 2 * (samples_ - 1) - idx;
      const double v = double(wave[idx]) * double(win_[n]);
      const int j = rev_[n >> 1];
      z[2 * j + (n & 1)] = v;  // z[j] = x[2m] + i x[2m+1], bit-reversed
    }
    for (int len = 2; len <= n2; len <<= 1) {
      const int half = len >> 1, step = n2 / len;
      for (int i = 0; i < n2; i += len)
        for (int k = 0; k < half; ++k) {
          const double wr = tw_[2 * k * step], wi = tw_[2 * k * step + 1];
          double* a = z + 2 * (i + k);
          double* b = z + 2 * (i + k + half);
          const double tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
          b[0] = a[0] - tr;
          b[1] = a[1] - ti;
          a[0] += tr;
          a[1] += ti;
        }
    }
    // X[k] = (Z[k] + conj(Z[N/2-k]))/2 + e^{-2 pi i k/N} * (Z[k] - conj(Z[N/2-k])) / (2i)
    for (int k = 0; k <= n2; ++k) {
      const int ka = k & (n2 - 1), kb = (n2 - k) & (n2 - 1);
      const double ar = z[2 * ka], ai = z[2 * ka + 1], br = z[2 * kb], bi = -z[2 * kb + 1];
      const double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);          // even part spectrum
      const double dr = 0.5 * (ar - br), di = 0.5 * (ai - bi);          // (Z - conj Z')/2
      const double orr = di, oi = -dr;                                  // divide by i
      const double wr = tw2_[2 * k], wi = tw2_[2 * k + 1];
      const double xr = er + orr * wr - oi * wi, xi = ei + orr * wi + oi * wr;
      mag[k] = float(std::sqrt(xr * xr + xi * xi + eps_));
    }
  }

  int samples_ = 0;
  double eps_ = 0.0;
  float *win_ = nullptr, *mel_w_ = nullptr;
  double *tw_ = nullptr, *tw2_ = nullptr;
  int *rev_ = nullptr, *mel_lo_ = nullptr, *mel_n_ = nullptr;
};

}  // namespace rvcn
