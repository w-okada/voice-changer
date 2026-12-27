// rvc-native: streaming sample-rate conversion (mono) for the core API (rvcn_stream_*).  Clean-room.
//
// Rational ratio L/M (L = to / gcd, M = from / gcd), polyphase FIR: a Kaiser-windowed sinc with one row of
// coefficients per output phase.  Properties the stream relies on:
//   - the result does not depend on how the input is split into calls: the position is kept in integers (input index +
//     phase / L) and every output is the same dot product over the same contiguous span of samples;
//   - after n input samples exactly ceil(n * L / M) output samples have been produced, so blocks whose length times L
//     is divisible by M (e.g. any multiple of 10 ms at rates that are multiples of 100) map to exact counts;
//   - causal, linear phase: the delay is exactly `half_taps()` input samples (delay_sec());
//   - equal rates: no filter at all, the samples are copied (bit-identical, no delay).
// When the rate goes down the cut-off follows the output Nyquist frequency and the filter gets longer by from / to.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace rvcn {

struct ResampleQuality {
  int zeros = 64;         // zero crossings of the sinc on each side (at the lower of the two rates)
  double beta = 10.0;     // Kaiser window parameter
  double cutoff = 0.95;   // -6 dB point relative to the lower Nyquist frequency
};

class Resampler {
 public:
  Resampler() = default;
  Resampler(int from, int to) { init(from, to); }
  Resampler(int from, int to, const ResampleQuality& q) { init(from, to, q); }

  static constexpr size_t kMaxTable = size_t(1) << 24;  // coefficients (64 MB)
  // Coefficients the pair needs (0: equal rates, no filter).
  static size_t table_size(int from, int to, int zeros) {
    const uint64_t g = gcd(uint64_t(from), uint64_t(to));
    const size_t l = size_t(uint64_t(to) / g), m = size_t(uint64_t(from) / g);
    return l == 1 && m == 1 ? 0 : l * 2 * half_for(l, m, zeros);
  }
  // The normal quality.  Nearly coprime rates (e.g. 191999 -> 16000) would need a table above the limit; they get a
  // filter of half the length with a narrower passband instead, which fits for every pair the core API accepts.
  static ResampleQuality default_quality(int from, int to) {
    ResampleQuality q;
    if (from > 0 && to > 0 && table_size(from, to, q.zeros) > kMaxTable) {
      q.zeros = 32;
      q.cutoff = 0.90;
    }
    return q;
  }

  void init(int from, int to) { init(from, to, default_quality(from, to)); }
  void init(int from, int to, const ResampleQuality& q) {
    if (from <= 0 || to <= 0) throw std::runtime_error("resampler: invalid sample rate");
    from_ = from;
    to_ = to;
    const uint64_t g = gcd(uint64_t(from), uint64_t(to));
    l_ = size_t(uint64_t(to) / g);
    m_ = size_t(uint64_t(from) / g);
    table_.clear();
    half_ = 0;
    taps_ = 0;
    if (identity()) {
      reset();
      return;
    }
    const double scale = m_ > l_ ? double(m_) / double(l_) : 1.0;
    half_ = half_for(l_, m_, q.zeros);
    taps_ = 2 * half_;
    if (l_ * taps_ > kMaxTable) throw std::runtime_error("resampler: this pair of sample rates needs a coefficient table of more than 64 MB");
    const double fc = q.cutoff / scale;  // relative to the input Nyquist frequency
    const double i0b = bessel_i0(q.beta);
    const double pi = 3.14159265358979323846;
    table_.assign(l_ * taps_, 0.f);
    std::vector<double> row(taps_);
    for (size_t p = 0; p < l_; ++p) {
      const double frac = double(p) / double(l_);
      double sum = 0;
      for (size_t t = 0; t < taps_; ++t) {
        // tap t multiplies the input sample at (t - half + 1) relative to the integer position; the output is at frac
        const double x = (double(t) - double(half_) + 1.0) - frac;
        const double r = x / double(half_);
        const double w = std::fabs(r) >= 1.0 ? 0.0 : bessel_i0(q.beta * std::sqrt(1.0 - r * r)) / i0b;
        const double s = std::fabs(x) < 1e-12 ? 1.0 : std::sin(pi * fc * x) / (pi * fc * x);
        row[t] = fc * s * w;
        sum += row[t];
      }
      for (size_t t = 0; t < taps_; ++t) table_[p * taps_ + t] = float(row[t] / sum);  // unity DC gain per phase
    }
    reset();
  }

  bool identity() const { return l_ == 1 && m_ == 1; }
  int from_rate() const { return from_; }
  int to_rate() const { return to_; }
  size_t l() const { return l_; }
  size_t m() const { return m_; }
  size_t taps() const { return taps_; }
  size_t half_taps() const { return half_; }
  const std::vector<float>& table() const { return table_; }  // [phase][tap]
  size_t table_bytes() const { return table_.size() * sizeof(float); }
  double delay_sec() const { return identity() ? 0.0 : double(half_) / double(from_); }

  // Output samples that exist after n_total input samples (counted from the last reset).
  uint64_t outputs_after(uint64_t n_total) const { return identity() ? n_total : (n_total * l_ + m_ - 1) / m_; }
  // The smallest input count after which at least n_out output samples exist (the inverse of outputs_after).
  uint64_t inputs_for(uint64_t n_out) const {
    if (identity() || n_out == 0) return n_out;
    return ((n_out - 1) * m_) / l_ + 1;
  }
  // Upper bound of the output produced by one call with n input samples.
  size_t max_out(size_t n) const { return identity() ? n : size_t((uint64_t(n) * l_) / m_ + 2); }

  void reset() {
    hist_.assign(taps_ > 0 ? taps_ - 1 : 0, 0.f);  // silent history: the first output is causal
    pos_ = 0;
    phase_ = 0;
  }

  // Makes room so that calls with up to n input samples do not allocate.
  void reserve(size_t n) { hist_.reserve((taps_ > 0 ? taps_ - 1 : 0) + n + 1); }

  // Consumes all n input samples and writes what can be produced to out (capacity >= max_out(n)); returns the count.
  size_t process(const float* in, size_t n, float* out) {
    if (identity()) {
      if (n) std::memcpy(out, in, sizeof(float) * n);
      return n;
    }
    hist_.insert(hist_.end(), in, in + n);
    const size_t have = hist_.size();
    const float* h = hist_.data();
    size_t k = 0;
    while (pos_ + taps_ <= have) {
      out[k++] = dot(h + pos_, table_.data() + phase_ * taps_, taps_);
      phase_ += m_;
      pos_ += phase_ / l_;
      phase_ %= l_;
    }
    const size_t drop = pos_ < have ? pos_ : have;
    if (drop) {
      std::memmove(hist_.data(), hist_.data() + drop, sizeof(float) * (have - drop));
      hist_.resize(have - drop);
      pos_ -= drop;
    }
    return k;
  }

 private:
  static uint64_t gcd(uint64_t a, uint64_t b) {
    while (b) {
      const uint64_t t = a % b;
      a = b;
      b = t;
    }
    return a;
  }
  static size_t half_for(size_t l, size_t m, int zeros) {
    return size_t(std::ceil(double(zeros) * (m > l ? double(m) / double(l) : 1.0)));
  }
  static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (double k = 1.0; term > 1e-13 * sum; k += 1.0) {
      term *= (x / (2.0 * k)) * (x / (2.0 * k));
      sum += term;
    }
    return sum;
  }
  // Fixed association (8 partial sums) so that the value does not depend on the call pattern or the compiler's
  // vectorisation choices; the compiler turns the inner loop into one 8-lane multiply-add.
  static float dot(const float* a, const float* b, size_t n) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
      for (size_t j = 0; j < 8; ++j) acc[j] += a[i + j] * b[i + j];
    float tail = 0.f;
    for (; i < n; ++i) tail += a[i] * b[i];
    return ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail;
  }

  int from_ = 1, to_ = 1;
  size_t l_ = 1, m_ = 1, taps_ = 0, half_ = 0;
  std::vector<float> table_;  // [phase][tap]
  std::vector<float> hist_;   // the most recent input, oldest first; always holds at least taps - 1 samples
  size_t pos_ = 0, phase_ = 0;
};

}  // namespace rvcn
