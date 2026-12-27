// rvc-native: joining consecutive chunks (SOLA + crossfade) for the core API (rvcn_stream_*).  Clean-room.
//
// Among the sola + 1 start positions the one whose first `xfade` samples correlate best with the tail kept from the
// previous chunk is chosen, then the two are crossfaded with sin^2 / cos^2 weights (they add up to 1).
//
// Weights that add up to 1 keep the level only when the two sides are the same waveform.  Breath and unvoiced
// consonants are generated from fresh noise in every chunk, so the two sides are unrelated there and a plain crossfade
// drops to -3 dB in the middle of every join: a flutter at the chunk rate.  The mix is therefore scaled by
//   1 / sqrt(w^2 + (1 - w)^2 + 2 rho w (1 - w)),   rho = normalised correlation at the join, clipped to 0..1
// which is exactly 1 for rho = 1 (aligned voiced speech is untouched) and equal-power for rho = 0.
#pragma once
#include <cmath>
#include <cstddef>

namespace rvcn {

struct SolaJoin {
  int offset = 0;    // chosen start position in `next`
  float rho = 1.f;   // correlation used for the level correction (1: none)
};

// Eight partial sums: the compiler turns the loop into vector code without being allowed to reorder float additions.
inline float sola_dot(const float* a, const float* b, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
  float tail = 0.f;
  for (; i < n; ++i) tail += a[i] * b[i];
  return ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail;
}

// next: at least sola + xfade samples of the new chunk; carry: `xfade` samples of the previous one.
inline SolaJoin sola_search(const float* next, const float* carry, int xfade, int sola) {
  SolaJoin j;
  const float ce = sola_dot(carry, carry, xfade);
  if (!(ce > 1e-9f)) return j;  // silence before the join: a plain fade-in
  float best = -3.4e38f, energy = sola_dot(next, next, xfade);
  for (int cand = 0; cand <= sola; ++cand) {
    const float score = sola_dot(next + cand, carry, xfade) / std::sqrt(energy * ce + 1e-8f);
    if (score > best) {
      best = score;
      j.offset = cand;
    }
    if (cand < sola) {
      energy += next[cand + xfade] * next[cand + xfade] - next[cand] * next[cand];
      if (energy < 0.f) energy = 0.f;
    }
  }
  // The score only ranks the candidates: its 1e-8 pulls it towards 0 for quiet sound, and `energy` carries the rounding
  // of the running update.  The level correction needs the correlation itself, computed anew at the chosen position.
  const float* seg = next + j.offset;
  const float e = sola_dot(seg, seg, xfade);
  // nothing to correct when the new side is silent (the level is meant to fall)
  if (e > 1e-9f) j.rho = float(sola_dot(seg, carry, xfade) / std::sqrt(double(e) * ce));
  j.rho = j.rho < 0.f ? 0.f : j.rho > 1.f ? 1.f : j.rho;
  return j;
}

// out[i] = crossfade of carry (falling) and seg (rising) with the weights fade[i] of the rising side.
inline void sola_mix(const float* seg, const float* carry, const float* fade, int xfade, float rho, float* out) {
  for (int i = 0; i < xfade; ++i) {
    const float w = fade[i], v = 1.f - w;
    // w^2 + v^2 + 2 rho w v, written so that rho = 1 gives exactly 1
    const float g = 1.f / std::sqrt(1.f - 2.f * (1.f - rho) * w * v);
    out[i] = (seg[i] * w + carry[i] * v) * g;
  }
}

}  // namespace rvcn
