// rvc-native: end-to-end RVC v2 realtime pipeline (HuBERT -> RMVPE F0 -> synthesizer).
// Clean-room implementation following the semantics of RVC.infer() in infer/rtrvc.py of the
// official RVC (MIT): formant shift 0, speaker id selectable.  No code copied.
//
//   window (16 kHz) --HuBERT--> feats[Th] --append last, nearest x2, cut to p_len--> phone[T]
//   optional index search (index.hpp): the frames from skip_head / 2 on are mixed with their nearest index vectors
//   (ratio > 0), and with protect < 0.5 unvoiced frames keep part of the original feature.  With ratio == 0 nothing
//   of this runs: same arithmetic, same output as without an index.
//   F0: Rolling = official: RMVPE on the last (5120*ceil((block+800)/5120) - 160) samples, unvoiced
//                 frames interpolated, pitch shift, coarse quantisation, 1024-frame caches shifted
//                 by block/160 and overwritten with frames [3, n-1) of the new estimate.
//       Full    = RMVPE on the whole window, same post-processing, first p_len frames (no cache).
//       The file given as rmvpe_path may also be an AstraF0 checkpoint (astraf0.hpp; recognised by its contents).  Rolling
//       then follows the official RVC of 2026-12-27: the last block + 1 s of audio (kept here when the window is
//       shorter), and the frames from skip_head on are overwritten.  Unlike there, unvoiced frames are interpolated over the
//       span RMVPE has, not over the whole second: a longer reach holds the last pitch through the pauses, and background
//       noise then becomes a voice.  The windows have to follow each other, as below.
//   synth(phone, pitch, pitchf, sid, skip_head, return_length = T - skip_head) -> audio tail (without its last
//   skip_tail frames when that option is set).
//
// Models without F0 (checkpoint "f0": 0, SynthesizerTrnMs768NSFsid_nono): RMVPE is neither loaded nor run and the
// synthesizer gets no pitch.  The output rate (32 / 40 / 48 kHz) comes from the model; every window / block /
// skip_head quantity of this class is in 16 kHz samples or 10 ms frames, and one frame yields sr / 100 samples.
//
// Causal HuBERT (PipelineOptions::causal_hubert, causal_hubert.hpp): the features are computed incrementally, so the
// windows given to process_window() must follow each other, each `block_samples` further than the one before (the
// streaming use; reset() starts over).  A HuBERT frame then belongs to a fixed 20 ms slot of the stream:
//   phone[t] = frame of the slot that holds t; the newest slots, whose frame is not complete yet, take the last one.
//
// Everything is allocated at construction; process_*() performs no dynamic allocation.
#pragma once
#include <fstream>
#include <memory>
#include "astraf0.hpp"
#include "causal_hubert.hpp"
#include "hubert.hpp"
#include "index.hpp"
#include "model.hpp"
#include "rmvpe.hpp"

namespace rvcn {

enum class F0Mode : int { Rolling = 0, Full = 1 };

struct PipelineOptions {
  int window_samples = 8640;  // 16 kHz samples per inference window
  int block_samples = 1280;   // new samples per call (cache shift of the rolling F0, streaming feed)
  int skip_head = 40;         // frames (10 ms) dropped at the head of the synthesizer output
  int skip_tail = 0;          // frames at the end that are right context only (SynthOptions::skip_tail)
  F0Mode f0_mode = F0Mode::Rolling;
  int speaker = 0;
  double pitch = 0.0;         // semitones
  bool half_hubert = true, half_rmvpe = true, half_synth = false;  // fp16 weight storage per stage
  bool causal_hubert = false;  // hubert_path is a causal HuBERT file (see the head of this file)
  uint64_t seed = 0x243F6A8885A308D3ull;
};

// xoshiro256++ and Box-Muller standard-normal generator (no allocation)
struct NormalRng {
  uint64_t s_[4];
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  void seed(uint64_t seed) {
    for (auto& v : s_) {  // splitmix64
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      v = z ^ (z >> 31);
    }
  }
  uint64_t next() {
    const uint64_t r = rotl(s_[0] + s_[3], 23) + s_[0];
    const uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
  }
  void fill(float* p, size_t n) {  // n rounded up to 8 (buffers have slack)
    alignas(32) float u1[8], u2[8], r[8];
    for (size_t i = 0; i < n; i += 8) {
      for (int k = 0; k < 4; ++k) {
        const uint64_t a = next();
        u1[k] = (float(uint32_t(a >> 40)) + 1.0f) * (1.0f / 16777216.0f);   // (0, 1]
        u2[k] = float(uint32_t(a) >> 8) * (1.0f / 16777216.0f);             // [0, 1)
        r[k] = r[k + 4] = std::sqrt(-2.0f * std::log(u1[k]));
        u2[k + 4] = u2[k] + 0.25f;  // sin(x + pi/2) = cos(x)
      }
      const __m256 ang = _mm256_mul_ps(_mm256_load_ps(u2), _mm256_set1_ps(6.283185307179586f));
      _mm256_storeu_ps(p + i, _mm256_mul_ps(_mm256_load_ps(r), simd::sin(ang)));
    }
  }
};

// AstraF0 as the pipelines use it (this one, and those of dml/pipeline_dml.hpp for the GPU backends, where it runs on the
// CPU as well: it takes less time than handing an RMVPE to the GPU): keeps the audio it needs beyond the window and
// returns the part of the estimate that is used.
class AstraTrack {
 public:
  int samples = 0;  // audio it runs on, up to the end of the window
  int frames = 0;   // frames infer() returns: the span over which unvoiced frames are interpolated
  int fresh = 0;    // rolling: frames of the cache a new estimate overwrites, [frames - 1 - fresh, frames - 1)

  // true: the file is an AstraF0 checkpoint.  They are small (4 MB); an RMVPE file (180 MB) is not read for this.
  static bool is_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() > std::streamoff(32 << 20)) return false;
    return AstraF0::matches(pth::Checkpoint(path));
  }
  // T: frames of the synthesizer
  AstraTrack(const std::string& path, const PipelineOptions& o, int T, ThreadPool& pool) : window_(o.window_samples), block_(o.block_samples) {
    const bool rolling = o.f0_mode == F0Mode::Rolling;
    samples = rolling ? o.block_samples + 16000 : o.window_samples;
    net_ = std::make_unique<AstraF0>(pth::Checkpoint(path), samples, pool);
    frames = net_->frames;
    fresh = std::min(T - o.skip_head, frames - 1);
    if (rolling)  // the frames RMVPE would give
      frames = std::min(frames, std::max(fresh + 1, 32 * ((o.block_samples + 800 - 1) / 5120 + 1)));
    wave_.assign(size_t(samples), 0.f);
    all_.assign(size_t(net_->frames), 0.0);
  }
  // Moves by one block, then the end is that of the window (everything the window covers is replaced).
  void feed(const float* window) {
    const int n = std::min(samples, window_);
    if (n < samples) std::memmove(wave_.data(), wave_.data() + block_, sizeof(float) * size_t(samples - block_));
    std::memcpy(wave_.data() + (samples - n), window + (window_ - n), sizeof(float) * size_t(n));
  }
  // f0: `frames` values in Hz, 0 = unvoiced
  void infer(const float* window, double* f0) {
    feed(window);
    net_->infer(wave_.data(), all_.data());
    std::memcpy(f0, all_.data() + (all_.size() - size_t(frames)), sizeof(double) * size_t(frames));
  }
  void reset() { std::fill(wave_.begin(), wave_.end(), 0.f); }
  size_t arena_bytes() const { return net_->arena_bytes(); }

 private:
  int window_, block_;
  std::unique_ptr<AstraF0> net_;
  std::vector<float> wave_;
  std::vector<double> all_;
};

class Pipeline {
 public:
  static constexpr int kCache = 1024;
  PipelineOptions opt;
  int T = 0;            // synthesizer frames (p_len)
  int hubert_frames = 0, f0_samples = 0, f0_frames = 0;
  int sr = 0, out_samples = 0;
  bool astra = false;         // F0 by AstraF0 instead of RMVPE
  bool has_f0 = true;         // false: model without F0, no RMVPE (f0_samples = f0_frames = 0, ms_f0 = 0)
  int samples_per_frame = 0;  // output samples per 10 ms frame (= sr / 100)
  double ms_hubert = 0, ms_f0 = 0, ms_synth = 0;  // last call
  double ms_index = 0;                            // last call: index search + mix (not part of the three above)
  double load_ms[3] = {};                         // hubert, rmvpe, synth (parse + build)
  IndexMixer mixer;                               // mixer.ratio / mixer.protect may be changed between calls

  Pipeline(const std::string& synth_path, const std::string& hubert_path, const std::string& rmvpe_path,
           const PipelineOptions& o, ThreadPool& pool)
      : opt(o), pool_(&pool) {
    if (o.window_samples < 400 || o.block_samples < 160 || o.block_samples > o.window_samples)
      throw std::runtime_error("pipeline: invalid window / block");
    pth::Limits opaque;
    opaque.allow_opaque = true;  // fairseq checkpoint only (inert placeholders; see pth::Limits)
    double t0 = now_ms();
    if (o.causal_hubert) {
      pth::Checkpoint ck(hubert_path, opaque);  // so that a regular HuBERT file is reported as what it is
      CausalHubertOptions ho;
      ho.block_samples = o.block_samples;
      ho.keep_frames = o.window_samples / 320 + 3;
      ho.half = o.half_hubert;
      causal_ = std::make_unique<CausalHubert>(ck, ho, pool);
      hubert_frames = (o.window_samples - 400) / 320 + 1;
    } else {
      pth::Checkpoint ck(hubert_path, opaque);
      HubertOptions ho;
      ho.samples = o.window_samples;
      ho.half = o.half_hubert;
      hubert_ = std::make_unique<Hubert>(ck, ho, pool);
      hubert_frames = hubert_->T;
    }
    T = o.window_samples / 160;
    if (T > 2 * (hubert_frames + 1)) T = 2 * (hubert_frames + 1);
    if (T > kCache) throw std::runtime_error("pipeline: window too long");
    if (o.skip_head < 0 || o.skip_head >= T) throw std::runtime_error("pipeline: invalid skip_head");
    if (o.skip_tail < 0 || o.skip_tail >= T - o.skip_head) throw std::runtime_error("pipeline: invalid skip_tail");
    double t1 = now_ms();
    load_ms[0] = t1 - t0;
    {
      pth::Checkpoint ck(synth_path);
      SynthOptions so;
      so.frames = T;
      so.skip_head = o.skip_head;
      so.skip_tail = o.skip_tail;
      so.speaker = o.speaker;
      so.half_enc = so.half_flow = so.half_dec = o.half_synth;
      synth_ = std::make_unique<Synth>(ck, so, pool);
    }
    double t2 = now_ms();
    load_ms[2] = t2 - t1;
    sr = synth_->sr;
    has_f0 = synth_->has_f0;
    samples_per_frame = synth_->upp;
    out_samples = synth_->out_samples();
    if (has_f0) {
      if (rmvpe_path.empty()) throw std::runtime_error("this model uses F0: an AstraF0 or RMVPE model (astraf0.pt / rmvpe.pt) is required");
      astra = AstraTrack::is_file(rmvpe_path);
      const bool rolling = o.f0_mode == F0Mode::Rolling;
      if (!rolling) {
        f0_samples = o.window_samples;
      } else {
        const int need = o.block_samples + 800;
        f0_samples = 5120 * ((need - 1) / 5120 + 1) - 160;
        if (f0_samples > o.window_samples) f0_samples = o.window_samples;  // official slice x[-n:] semantics
      }
      if (astra) {
        astra_ = std::make_unique<AstraTrack>(rmvpe_path, o, T, pool);
        f0_samples = astra_->samples;
        f0_frames = astra_->frames;
        f0_new_ = astra_->fresh;
      } else {
        pth::Checkpoint ck(rmvpe_path);  // plain state dict: strict allow-list
        RmvpeOptions ro;
        ro.samples = f0_samples;
        ro.half = o.half_rmvpe;
        rmvpe_ = std::make_unique<Rmvpe>(ck, ro, pool);
        f0_frames = rmvpe_->frames;
        f0_new_ = f0_frames - 4;
      }
      if (rolling && (f0_new_ < 1 || f0_new_ > kCache)) throw std::runtime_error("pipeline: invalid rolling F0 geometry");
      if (o.f0_mode == F0Mode::Full && f0_frames < T) throw std::runtime_error("pipeline: F0 shorter than window");
      load_ms[1] = now_ms() - t2;
    }
    // buffers
    win_ = ar_.floats(size_t(o.window_samples));
    phone_ = ar_.floats(size_t(T) * 768);
    f0_ = static_cast<double*>(ar_.raw(sizeof(double) * size_t(f0_frames)));
    cache_pitch_ = static_cast<int32_t*>(ar_.raw(sizeof(int32_t) * kCache));
    cache_pitchf_ = ar_.floats(kCache);
    pitch_ = static_cast<int32_t*>(ar_.raw(sizeof(int32_t) * size_t(f0_frames + T)));
    pitchf_ = ar_.floats(size_t(f0_frames + T));
    rnd_ = ar_.floats(size_t(synth_->rnd_frames()) * size_t(synth_->inter) + 8);
    noise_ = ar_.floats(synth_->self_noise() ? 8 : size_t(synth_->noise_samples()) + 8);
    std::memset(pitch_, 0, sizeof(int32_t) * size_t(f0_frames + T));
    std::memset(pitchf_, 0, sizeof(float) * size_t(f0_frames + T));
    last_pitch_ = pitch_;  // models without F0 keep these all-zero buffers (verification dumps)
    last_pitchf_ = pitchf_;
    ar_.prefault();
    rng_seed(o.seed);
    reset();
  }

  // Attaches (or with null: removes) a feature index.  Not to be called while process_*() runs.
  void set_index(std::shared_ptr<FeatureIndex> ix) {
    mixer.index = std::move(ix);
    mixer.prepare(T, hubert_frames, opt.skip_head, causal_ ? 1 : 0);
  }
  const float* phone() const { return phone_; }  // [T][768] of the last call (after the index mix)
  Synth& synth() { return *synth_; }
  Hubert& hubert() { return *hubert_; }  // not with causal_hubert
  Rmvpe& rmvpe() { return *rmvpe_; }  // only when has_f0 and not astra
  size_t arena_bytes() const {
    return ar_.bytes() + (hubert_ ? hubert_->arena_bytes() : causal_->arena_bytes()) + (rmvpe_ ? rmvpe_->arena_bytes() : 0) +
           (astra_ ? astra_->arena_bytes() : 0) +
           synth_->arena_bytes();
  }
  size_t rnd_floats() const { return size_t(synth_->rnd_frames()) * size_t(synth_->inter); }
  size_t noise_floats() const { return size_t(synth_->noise_samples()); }
  const int32_t* last_pitch() const { return last_pitch_; }
  const float* last_pitchf() const { return last_pitchf_; }
  const double* last_f0_raw() const { return f0_; }

  void set_pitch(double semitones) { opt.pitch = semitones; }
  void set_speaker(int sid) { synth_->set_speaker(sid); opt.speaker = sid; }
  // Clears the streaming window, the F0 caches and the history of the causal HuBERT.
  void reset() {
    if (causal_) causal_->reset();
    std::memset(win_, 0, sizeof(float) * size_t(opt.window_samples));
    if (astra_) astra_->reset();
    std::memset(cache_pitch_, 0, sizeof(int32_t) * kCache);
    std::memset(cache_pitchf_, 0, sizeof(float) * kCache);
    mixer.reset_voicing();
  }

  // A window that is not converted (the noise gate is closed).  The causal HuBERT still takes its audio: its features
  // depend on everything before them, and starting it afresh when the conversion comes back costs the first syllable.
  // Nothing else runs.
  void skip_window(const float* window) {
    const double t0 = now_ms();
    if (causal_) feed_causal(window);
    if (astra_) astra_->feed(window);
    ms_hubert = now_ms() - t0;
    ms_f0 = ms_synth = ms_index = 0;
  }
  // Before the first window converted after skip_window(): the F0 caches hold the pitch of the audio before the pause.
  void resume() {
    std::memset(cache_pitch_, 0, sizeof(int32_t) * kCache);
    std::memset(cache_pitchf_, 0, sizeof(float) * kCache);
    mixer.reset_voicing();
  }

  // Official get_f0_rmvpe post-processing + get_f0_post (coarse pitch), in the same precision:
  // interpolation and shift in fp64, mel quantisation in fp32.  f (Hz, 0 = unvoiced) is modified in place.
  static void post_f0(double* f, int n, double pitch_semitones, int32_t* pitch_out, float* pitchf_out) {
    // np.interp over the unvoiced indices (edge values held outside the voiced range)
    int prev = -1;
    for (int i = 0; i < n; ++i) {
      if (f[i] == 0.0) continue;  // indices > i are still untouched, so this tests the raw estimate
      if (prev < 0) {
        for (int j = 0; j < i; ++j) f[j] = f[i];
      } else if (i - prev > 1) {
        const double slope = (f[i] - f[prev]) / double(i - prev);
        for (int j = prev + 1; j < i; ++j) f[j] = slope * double(j - prev) + f[prev];
      }
      prev = i;
    }
    if (prev >= 0)
      for (int j = prev + 1; j < n; ++j) f[j] = f[prev];
    const double shift = std::pow(2.0, pitch_semitones / 12.0);
    const float mel_min = float(1127.0 * std::log(1.0 + 50.0 / 700.0));
    const float mel_rng = float(1127.0 * std::log(1.0 + 1100.0 / 700.0) - 1127.0 * std::log(1.0 + 50.0 / 700.0));
    for (int i = 0; i < n; ++i) {
      const float v = float(f[i] * shift);
      float m = 1127.0f * std::log(1.0f + v / 700.0f);
      if (m > 0.f) m = (m - mel_min) * 254.0f / mel_rng + 1.0f;
      if (m <= 1.f) m = 1.f;
      if (m > 255.f) m = 255.f;
      pitch_out[i] = int32_t(std::nearbyint(m));
      pitchf_out[i] = v;
    }
  }

  // Streaming form: appends `block_samples` new samples to the internal window and infers.
  void process_block(const float* block, float* out) {
    const size_t n = size_t(opt.window_samples), b = size_t(opt.block_samples);
    std::memmove(win_, win_ + b, sizeof(float) * (n - b));
    std::memcpy(win_ + (n - b), block, sizeof(float) * b);
    process_window(win_, out);
  }

  // window: `window_samples` floats.  out: `out_samples` floats at `sr`.
  // rnd / noise: optional externally supplied standard-normal noise (verification);
  // sizes rnd_floats() and noise_floats().
  void process_window(const float* window, float* out, const float* rnd = nullptr, const float* noise = nullptr) {
    double t0 = now_ms();
    int shift = 0, frames = hubert_frames;  // phone[t] = frame min((t + shift) / 2, frames - 1) of the window
    if (causal_) {
      const int W = opt.window_samples;
      feed_causal(window);
      const int64_t slot = (causal_->samples() - W) / 160;  // 10 ms slot of the stream at which the window starts
      const int64_t first = slot >> 1;
      shift = int(slot & 1);
      frames = int(causal_->frames() - first);
      for (int t = 0; t < T; ++t) {
        int s = (t + shift) / 2;
        if (s >= frames) s = frames - 1;
        std::memcpy(phone_ + size_t(t) * 768, causal_->frame(first + s), sizeof(float) * 768);
      }
    } else {
      hubert_->infer(window);
      const float* h = hubert_->output();
      for (int t = 0; t < T; ++t) {
        int s = t / 2;
        if (s >= hubert_frames) s = hubert_frames - 1;
        std::memcpy(phone_ + size_t(t) * 768, h + size_t(s) * 768, sizeof(float) * 768);
      }
    }
    double t1 = now_ms();
    ms_hubert = t1 - t0;
    if (has_f0) {
      if (astra) {
        astra_->infer(window, f0_);
      } else {
        rmvpe_->infer(window + (opt.window_samples - f0_samples), f0_);
      }
      if (mixer.index) mixer.set_voicing(f0_, f0_frames, opt.f0_mode == F0Mode::Rolling ? opt.block_samples / 160 : 0, f0_new_);
      post_f0();
      if (opt.f0_mode == F0Mode::Rolling) {
        const int shift = opt.block_samples / 160;
        std::memmove(cache_pitch_, cache_pitch_ + shift, sizeof(int32_t) * size_t(kCache - shift));
        std::memmove(cache_pitchf_, cache_pitchf_ + shift, sizeof(float) * size_t(kCache - shift));
        const int n = f0_new_, from = f0_frames - 1 - n;  // without the last frame, which is centred on the end of the input
        std::memcpy(cache_pitch_ + (kCache - n), pitch_ + from, sizeof(int32_t) * size_t(n));
        std::memcpy(cache_pitchf_ + (kCache - n), pitchf_ + from, sizeof(float) * size_t(n));
        last_pitch_ = cache_pitch_ + (kCache - T);
        last_pitchf_ = cache_pitchf_ + (kCache - T);
      } else {
        last_pitch_ = pitch_;
        last_pitchf_ = pitchf_;
      }
    }
    double t2 = now_ms();
    ms_f0 = t2 - t1;
    ms_index = 0;
    if (mixer.active()) {
      mixer.apply(phone_, false, has_f0, *pool_, shift, frames);
      t2 = now_ms();
      ms_index = t2 - (t1 + ms_f0);
    }
    if (!rnd) {
      fill_normal(rnd_, rnd_floats());
      rnd = rnd_;
    }
    if (!noise && has_f0 && !synth_->self_noise()) {
      fill_normal(noise_, noise_floats());
      noise = noise_;
    }
    synth_->infer(phone_, last_pitch_, last_pitchf_, rnd, noise, out);
    ms_synth = now_ms() - t2;
  }

 private:
  // the first window in full (the zeros before the stream included), then only what is new
  void feed_causal(const float* window) {
    const int W = opt.window_samples, B = opt.block_samples;
    if (causal_->samples() == 0) causal_->feed(window, W);
    else causal_->feed(window + (W - B), B);
  }
  void post_f0() { post_f0(f0_, f0_frames, opt.pitch, pitch_, pitchf_); }
  NormalRng rng_;
  void rng_seed(uint64_t seed) { rng_.seed(seed); }
  void fill_normal(float* p, size_t n) { rng_.fill(p, n); }

  ThreadPool* pool_ = nullptr;
  Arena ar_{size_t(64) << 20, false};
  std::unique_ptr<Hubert> hubert_;
  std::unique_ptr<CausalHubert> causal_;  // instead of hubert_
  std::unique_ptr<Rmvpe> rmvpe_;
  std::unique_ptr<AstraTrack> astra_;  // instead of rmvpe_
  int f0_new_ = 0;  // rolling: frames of the cache a new estimate overwrites
  std::unique_ptr<Synth> synth_;
  float *win_ = nullptr, *phone_ = nullptr, *cache_pitchf_ = nullptr, *pitchf_ = nullptr, *rnd_ = nullptr,
        *noise_ = nullptr;
  double* f0_ = nullptr;
  int32_t *cache_pitch_ = nullptr, *pitch_ = nullptr;
  const int32_t* last_pitch_ = nullptr;
  const float* last_pitchf_ = nullptr;
};

}  // namespace rvcn
