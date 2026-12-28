// rvc-native: streaming C API (rvcn_stream_*, rvcn_backend_*): one API for every backend.
//   - the core API: geometry (seconds -> window / chunk / skip_head), sample-rate conversion on both sides, collecting
//     chunks from input of any length, the streaming window, SOLA + crossfade, the output queue: here, shared by all
//     backends
//   - CPU backend: here (rvcn::Pipeline)
//   - TensorRT: loaded at run time from librvcn_trt.so (src/rvcn_trt_plugin.cpp)
//   - ROCm: loaded at run time from librvcn_rocm.so (src/rvcn_rocm_plugin.cpp)
//   - DirectML / Metal: compiled in when RVCN_WITH_DIRECTML / RVCN_WITH_METAL is defined
// Every entry point catches all exceptions.  Clean-room.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>
#include "rvcn/backend_iface.h"
#include "rvcn/pipeline.hpp"
#include "rvcn/resample.hpp"
#include "rvcn/rvcn.h"
#include "rvcn/sola.hpp"
#include "rvcn_internal.hpp"
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#ifdef RVCN_WITH_DIRECTML
extern "C" int rvcn_directml_create(const rvcn_backend_params*, rvcn_backend_instance*, char*, size_t);
#endif
#ifdef RVCN_WITH_METAL
extern "C" int rvcn_metal_create(const rvcn_backend_params*, rvcn_backend_instance*, char*, size_t);
#endif

namespace {

void seterr(const std::string& m) { rvcn_internal_set_err(m.c_str()); }

template <class F>
int guard(int code, F&& f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    seterr("out of memory");
  } catch (const std::exception& e) {
    seterr(e.what());
  } catch (...) {
    seterr("unknown exception");
  }
  return code;
}

// ---------------------------------------------------------------- CPU backend
struct CpuBackend {
  std::unique_ptr<rvcn::ThreadPool> pool;
  std::unique_ptr<rvcn::Pipeline> pipe;
  int spin_us = 0;
};

int cpu_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<CpuBackend*>(self);
  try {
    b->pipe->process_window(window, out);
    times[0] = b->pipe->ms_hubert;
    times[1] = b->pipe->ms_f0;
    times[2] = b->pipe->ms_synth;
    times[3] = b->pipe->ms_index;
    return RVCN_OK;
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return RVCN_ERR_RUNTIME;
}
int cpu_reset(void* self, char*, size_t) {
  auto* b = static_cast<CpuBackend*>(self);
  b->pool->set_spin_us(b->spin_us);
  b->pipe->reset();
  return RVCN_OK;
}
int cpu_skip(void* self, const float* window, double* times, char* err, size_t errn) {
  auto* b = static_cast<CpuBackend*>(self);
  try {
    // while nothing is converted the workers have little to do: they wait just long enough for the jobs of the causal
    // HuBERT to follow each other, instead of busy-waiting for the next chunk
    b->pool->set_spin_us(std::min(b->spin_us, 200));
    b->pipe->skip_window(window);
    times[0] = b->pipe->ms_hubert;
    times[1] = times[2] = times[3] = 0;
    return RVCN_OK;
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return RVCN_ERR_RUNTIME;
}
int cpu_resume(void* self, char*, size_t) {
  auto* b = static_cast<CpuBackend*>(self);
  b->pool->set_spin_us(b->spin_us);
  b->pipe->resume();
  return RVCN_OK;
}
int cpu_set_pitch(void* self, float st) {
  static_cast<CpuBackend*>(self)->pipe->set_pitch(st);
  return RVCN_OK;
}
int cpu_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  try {
    static_cast<CpuBackend*>(self)->pipe->set_speaker(sid);
    return RVCN_OK;
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return RVCN_ERR_ARG;
}
int cpu_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<CpuBackend*>(self);
  b->pipe->mixer.ratio = ratio;
  b->pipe->mixer.protect = protect;
  return RVCN_OK;
}
void cpu_destroy(void* self) { delete static_cast<CpuBackend*>(self); }

int cpu_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  try {
    auto b = std::make_unique<CpuBackend>();
    std::vector<int> cpus(p->cpus, p->cpus + (p->cpus ? p->n_cpus : 0));
    b->spin_us = p->spin_us < 0 ? 20000 : p->spin_us;
    b->pool = std::make_unique<rvcn::ThreadPool>(p->threads, cpus, b->spin_us);
    rvcn::PipelineOptions o;
    o.window_samples = p->window_samples;
    o.block_samples = p->block_samples;
    o.skip_head = p->skip_head_frames;
    o.skip_tail = p->skip_tail_frames;
    o.f0_mode = p->f0_mode == RVCN_F0_FULL ? rvcn::F0Mode::Full : rvcn::F0Mode::Rolling;
    o.speaker = p->speaker;
    o.pitch = p->pitch_semitones;
    // weight storage (arithmetic is always fp32)
    o.half_hubert = o.half_rmvpe = p->precision != RVCN_PRECISION_FP32;
    o.half_synth = p->precision == RVCN_PRECISION_FP16;
    if (p->seed) o.seed = p->seed;
    o.causal_hubert = p->causal_hubert_path != nullptr;
    b->pipe = std::make_unique<rvcn::Pipeline>(p->synth_path, o.causal_hubert ? p->causal_hubert_path : p->hubert_path,
                                               p->rmvpe_path ? p->rmvpe_path : "", o, *b->pool);
    if (p->index_path && *p->index_path) {
      auto ix = std::make_shared<rvcn::FeatureIndex>(p->index_path);
      out->index_loaded = 1;
      out->index_vectors = int64_t(ix->ntotal);
      out->index_lists = int64_t(ix->nlist);
      out->index_bytes = int64_t(ix->memory_bytes());
      out->index_load_ms = ix->load_ms;
      b->pipe->set_index(std::move(ix));
      b->pipe->mixer.ratio = p->index_ratio;
      b->pipe->mixer.protect = p->protect;
      out->index_queries = b->pipe->mixer.queries();
    }
    out->set_index = cpu_set_index;
    const rvcn::Pipeline& q = *b->pipe;
    out->sample_rate = q.sr;
    out->out_samples = q.out_samples;
    out->frames = q.T;
    out->has_f0 = q.has_f0 ? 1 : 0;
    out->n_speakers = b->pipe->synth().n_speakers;
    out->samples_per_frame = q.samples_per_frame;
    out->speaker_needs_rebuild = 0;
    std::snprintf(out->description, sizeof out->description, "cpu threads=%d arithmetic=fp32 weight-storage: hubert=%s %s=%s synth=%s%s%s",
                  p->threads, o.half_hubert ? "fp16" : "fp32", q.astra ? "astraf0" : "rmvpe", !q.has_f0 ? "-" : o.half_rmvpe && !q.astra ? "fp16" : "fp32", o.half_synth ? "fp16" : "fp32",
                  out->index_loaded ? " index=on" : "", o.causal_hubert ? " hubert=causal" : "");
    out->process_window = cpu_process;
    out->reset = cpu_reset;
    out->skip_window = cpu_skip;
    out->resume = cpu_resume;
    out->set_pitch = cpu_set_pitch;
    out->set_speaker = cpu_set_speaker;
    out->destroy = cpu_destroy;
    out->self = b.release();
    return RVCN_OK;
  } catch (const std::bad_alloc&) {
    std::snprintf(err, errn, "out of memory");
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return RVCN_ERR_LOAD;
}

// ---------------------------------------------------------------- run-time loaded backends
// TensorRT lives in librvcn_trt.so, ROCm in librvcn_rocm.so.  Search order: $RVCN_BACKEND_DIR, the directory of
// the module that contains this code (the executable when librvcn.a is linked statically, librvcn.so otherwise), then the
// dynamic loader's own search.
struct Plugin {
  const char* backend;  // name of the backend: tensorrt / rocm
  const char* file;
  const char* prefix;  // of the exported functions: <prefix>_iface_version, <prefix>_create and, if there is one, <prefix>_probe
  const char* needs;
  void* handle = nullptr;
  rvcn_backend_create_fn create = nullptr;
  std::string error;
};
std::mutex g_plugin_mutex;
Plugin g_trt{"tensorrt", "librvcn_trt.so", "rvcn_trt", "the TensorRT-RTX and CUDA runtime libraries"};
Plugin g_rocm{"rocm", "librvcn_rocm.so", "rvcn_rocm", "the HIP runtime of ROCm and an AMD GPU"};

// Returns a copy: the state may be rewritten by a later attempt on another thread.
Plugin load_plugin(Plugin& g) {
  std::lock_guard<std::mutex> lock(g_plugin_mutex);
  // A failed attempt is repeated on the next call: the runtime libraries the backend library needs may have been
  // made available in the meantime (loaded into the process by the application).
  if (g.create) return g;
  g.error.clear();
#if defined(_WIN32) || defined(__APPLE__)
  g.error = std::string("the ") + g.backend + " backend is not part of this build";
#else
  // TF32 off: TensorRT-RTX reads this variable when CUDA / TensorRT start, and a plan is tied to its value
  if (&g == &g_trt) setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
  std::vector<std::string> cand;
  if (const char* d = std::getenv("RVCN_BACKEND_DIR"))
    if (*d) cand.push_back(std::string(d) + "/" + g.file);
  Dl_info di{};
  if (dladdr(reinterpret_cast<void*>(&rvcn_stream_config_init), &di) && di.dli_fname) {
    std::string f = di.dli_fname;
    const size_t s = f.rfind('/');
    if (s != std::string::npos) cand.push_back(f.substr(0, s + 1) + g.file);
  }
  cand.push_back(g.file);
  std::string errs;
  const std::string prefix = g.prefix;
  for (const std::string& c : cand) {
    void* h = g.handle ? g.handle : dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h) {
      auto ver = reinterpret_cast<int (*)(void)>(dlsym(h, (prefix + "_iface_version").c_str()));
      auto cr = reinterpret_cast<rvcn_backend_create_fn>(dlsym(h, (prefix + "_create").c_str()));
      if (ver && cr && ver() == RVCN_BACKEND_IFACE_VERSION) {
        g.handle = h;
        // a library that loads its runtime itself says here whether it can work
        auto probe = reinterpret_cast<int (*)(char*, size_t)>(dlsym(h, (prefix + "_probe").c_str()));
        char why[1000] = "";
        if (!probe || probe(why, sizeof why) == RVCN_OK) {
          g.create = cr;
          return g;
        }
        g.error = std::string("the ") + g.backend + " backend cannot be used: " + why;
        return g;
      }
      errs += c + ": not a matching rvc-native " + g.backend + " backend library; ";
      dlclose(h);
    } else {
      const char* e = dlerror();
      errs += std::string(e ? e : c + ": dlopen failed") + "; ";
    }
  }
  g.error = std::string("the ") + g.backend + " backend library (" + g.file + ", which needs " + g.needs + ") could not be loaded: " + errs;
#endif
  return g;
}

// A backend library built before AstraF0 was supported has the same interface version, but it reads every rmvpe_path as
// RMVPE and fails on the first tensor of that network.  A library that knows AstraF0 never looks for it in such a file.
bool outdated_for_astraf0(const rvcn_backend_params& p, const char* err) {
  return p.rmvpe_path && std::strncmp(err, "missing tensor: unet.", 21) == 0 && rvcn::AstraTrack::is_file(p.rmvpe_path);
}

// 1: usable, 0: not (why)
int backend_status(int backend, std::string& why, rvcn_backend_create_fn* fn) {
  rvcn_backend_create_fn f = nullptr;
  switch (backend) {
    case RVCN_BACKEND_CPU:
      f = cpu_create;
      break;
    case RVCN_BACKEND_TENSORRT:
    case RVCN_BACKEND_ROCM: {
      const Plugin p = load_plugin(backend == RVCN_BACKEND_TENSORRT ? g_trt : g_rocm);
      if (!p.create) why = p.error;
      f = p.create;
      break;
    }
    case RVCN_BACKEND_DIRECTML:
#ifdef RVCN_WITH_DIRECTML
      f = rvcn_directml_create;
#else
      why = "the directml backend is not part of this build (Windows builds only)";
#endif
      break;
    case RVCN_BACKEND_METAL:
#ifdef RVCN_WITH_METAL
      f = rvcn_metal_create;
#else
      why = "the metal backend is not part of this build (macOS builds only)";
#endif
      break;
    default:
      why = "unknown backend id";
  }
  if (fn) *fn = f;
  return f ? 1 : 0;
}

}  // namespace

// One second-order section (transposed direct form II), state in double.
struct Biquad {
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
  void run(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      const double v = double(x[i]), y = b0 * v + z1;
      z1 = b1 * v - a1 * y + z2;
      z2 = b2 * v - a2 * y;
      x[i] = float(y);
    }
  }
};
// 4th-order Butterworth at 16 kHz as two sections (coefficients only: the state is kept).
void butterworth4(Biquad f[2], bool high, double hz) {
  const double w = 2.0 * 3.14159265358979323846 * hz / 16000.0, c = std::cos(w), sn = std::sin(w);
  const double q[2] = {0.54119610014619698, 1.30656296487637653};
  for (int i = 0; i < 2; ++i) {
    const double al = sn / (2.0 * q[i]), a0 = 1.0 + al;
    const double e = high ? (1.0 + c) * 0.5 : (1.0 - c) * 0.5;
    f[i].b0 = e / a0;
    f[i].b1 = (high ? -2.0 : 2.0) * e / a0;
    f[i].b2 = e / a0;
    f[i].a1 = -2.0 * c / a0;
    f[i].a2 = (1.0 - al) / a0;
  }
}

// ---------------------------------------------------------------- the stream
struct rvcn_stream {
  struct Mark {
    int64_t out_end;    // total output samples produced up to the end of this chunk
    int64_t input_end;  // input samples that completed this chunk
  };
  rvcn_backend_instance be{};
  rvcn_stream_info info{};
  rvcn_times times{};
  int window = 0, block = 0;           // 16 kHz samples
  int chunk = 0, xfade = 0, sola = 0;  // model-rate samples
  std::vector<float> win, model_out, carry, fade;
  float index_ratio = 0.f, protect = 0.5f;
  double index_ms = 0, resample_ms = 0;
  // sample-rate conversion and queues
  rvcn::Resampler rs_in, rs_out;
  std::vector<float> tmp16;  // one piece of converted input
  std::vector<float> blk;    // the chunk being collected (16 kHz)
  size_t fill = 0;
  std::vector<float> conv;   // one converted chunk at the model rate
  std::vector<float> oq;     // output queue (out rate): [oq_head, oq_tail)
  size_t oq_head = 0, oq_tail = 0;
  std::vector<Mark> marks;   // chunks whose output has not been written completely
  size_t mark_head = 0;
  int64_t mark_prev_end = 0;
  int64_t in_total = 0, out_produced = 0, out_written = 0, chunks = 0, input_end_written = 0, input_end_converted = 0;
  double rs_in_acc = 0;  // input conversion time since the last chunk
  bool flushed = false;  // nothing accepted since the last flush
  // noise control (rvcn_stream_set_noise)
  rvcn_noise_config nz{};
  Biquad hp[2], lp[2];
  int tail16 = 0;          // 16 kHz samples of the window the model output covers (chunk + crossfade + sola)
  int hold_chunks = 0;     // chunks the gate stays open after the last one above the threshold
  int hold_left = 0;
  bool converting = true;  // the last chunk was converted (false: the backend has to resume first)
  int64_t gated = 0;
  float level_db = -120.f;
  double env_in = 0, env_out = 0, gain = 1;  // level match: smoothed powers, the gain at the end of the last piece
  bool env_fresh = true;
  ~rvcn_stream() {
    if (be.self && be.destroy) be.destroy(be.self);
  }
};

namespace {

constexpr size_t kPiece = 256;  // input samples given to the input converter at a time

// seconds -> ms, accepting only multiples of 10 ms within [lo, hi] ms
bool sec_to_ms(double sec, int lo, int hi, int* ms) {
  if (!(sec == sec) || sec < -1.0 || sec > 1e6) return false;
  const double r = sec * 100.0;
  const double n = std::floor(r + 0.5);
  if (std::fabs(r - n) > 1e-4) return false;
  const int v = int(n) * 10;
  if (v < lo || v > hi) return false;
  *ms = v;
  return true;
}

bool rate_ok(int r) { return r == 0 || (r >= RVCN_MIN_SAMPLE_RATE && r <= RVCN_MAX_SAMPLE_RATE); }

// (Re)builds the converters and everything sized by the rates.  Throws; the stream is unchanged on failure.
void setup_rates(rvcn_stream* s, int in_rate, int out_rate) {
  const int model_rate = s->be.sample_rate;
  if (in_rate == 0) in_rate = 16000;
  if (out_rate == 0) out_rate = model_rate;
  rvcn::Resampler a(in_rate, 16000), b(model_rate, out_rate);
  a.reserve(kPiece);
  b.reserve(size_t(s->chunk));
  s->rs_in = std::move(a);
  s->rs_out = std::move(b);
  s->tmp16.assign(s->rs_in.max_out(kPiece), 0.f);
  const size_t per_chunk = s->rs_out.max_out(size_t(s->chunk));
  s->oq.assign(per_chunk * 3 + 16, 0.f);
  rvcn_stream_info& i = s->info;
  i.in_sample_rate = in_rate;
  i.out_sample_rate = out_rate;
  i.chunk_in_samples = int32_t((int64_t(s->block) * in_rate + 15999) / 16000);
  i.chunk_out_samples = int32_t((int64_t(s->chunk) * out_rate + model_rate - 1) / model_rate);
  i.resample_delay_in_sec = s->rs_in.delay_sec();
  i.resample_delay_out_sec = s->rs_out.delay_sec();
  i.latency_sec = i.crossfade_sec + i.sola_sec + i.resample_delay_in_sec + i.resample_delay_out_sec;
}

void clear_state(rvcn_stream* s) {
  std::fill(s->win.begin(), s->win.end(), 0.f);
  std::fill(s->carry.begin(), s->carry.end(), 0.f);
  s->rs_in.reset();
  s->rs_out.reset();
  s->fill = 0;
  s->oq_head = s->oq_tail = 0;
  s->marks.clear();
  s->mark_head = 0;
  s->mark_prev_end = 0;
  s->in_total = s->out_produced = s->out_written = s->chunks = s->input_end_written = s->input_end_converted = 0;
  s->rs_in_acc = 0;
  s->flushed = false;
  for (int i = 0; i < 2; ++i) s->hp[i].z1 = s->hp[i].z2 = s->lp[i].z1 = s->lp[i].z2 = 0;
  s->hold_left = 0;
  s->converting = true;  // the backend has just been reset
  s->gated = 0;
  s->level_db = -120.f;
  s->env_fresh = true;
  s->gain = 1;
}

// Level of the collected chunk for the gate: the largest RMS of its 10 ms pieces, in dBFS.
float chunk_level_db(const float* x, size_t n) {
  double top = 0;
  for (size_t at = 0; at < n; at += 160) {
    const size_t m = std::min<size_t>(160, n - at);
    double e = 0;
    for (size_t i = 0; i < m; ++i) e += double(x[at + i]) * double(x[at + i]);
    top = std::max(top, e / double(m));
  }
  return top > 1e-12 ? float(10.0 * std::log10(top)) : -120.f;
}

// Level match: scales the converted chunk `out` (model rate) so that its level follows that of the input it was
// converted from (`in`, 16 kHz, the same span).  10 ms pieces; the gain moves linearly within a piece.
void match_level(rvcn_stream* s, const float* in, float* out) {
  const int pieces = s->block / 160, per = s->chunk / pieces;
  const double keep = 0.7788007830714049;  // exp(-10 ms / 40 ms)
  const double power = (1.0 - double(s->nz.level_match_rate)) * 0.5;
  for (int k = 0; k < pieces; ++k) {
    double pi = 0, po = 0;
    const float* a = in + size_t(k) * 160;
    float* b = out + size_t(k) * size_t(per);
    for (int i = 0; i < 160; ++i) pi += double(a[i]) * double(a[i]);
    for (int i = 0; i < per; ++i) po += double(b[i]) * double(b[i]);
    pi /= 160.0;
    po /= double(per);
    s->env_in = s->env_fresh ? pi : keep * s->env_in + (1.0 - keep) * pi;
    s->env_out = s->env_fresh ? po : keep * s->env_out + (1.0 - keep) * po;
    const double g = std::min(4.0, std::pow(std::max(s->env_in, 1e-12) / std::max(s->env_out, 1e-12), power));
    const double g0 = s->env_fresh ? g : s->gain, step = (g - g0) / double(per);
    for (int i = 0; i < per; ++i) b[i] = float(double(b[i]) * (g0 + step * double(i + 1)));
    s->gain = g;
    s->env_fresh = false;
  }
}

// Room for n more samples at the tail of the output queue (moves the content to the front, grows if it must).
float* oq_room(rvcn_stream* s, size_t n) {
  if (s->oq_tail + n > s->oq.size()) {
    const size_t have = s->oq_tail - s->oq_head;
    if (s->oq_head) std::memmove(s->oq.data(), s->oq.data() + s->oq_head, sizeof(float) * have);
    s->oq_head = 0;
    s->oq_tail = have;
    if (have + n > s->oq.size()) s->oq.resize(std::max(have + n, s->oq.size() * 2));
  }
  return s->oq.data() + s->oq_tail;
}

// Sends the chunk in s->conv to the output rate and into the queue, and closes the accounts of this chunk.
int emit_chunk(rvcn_stream* s, double t0, const double* tm) {
  const int chunk = s->chunk;
  const float* out = s->conv.data();
  double rs_out_ms = 0;
  size_t made;
  if (s->rs_out.identity()) {
    std::memcpy(oq_room(s, size_t(chunk)), out, sizeof(float) * size_t(chunk));
    made = size_t(chunk);
  } else {
    const double t1 = rvcn::now_ms();
    made = s->rs_out.process(out, size_t(chunk), oq_room(s, s->rs_out.max_out(size_t(chunk))));
    rs_out_ms = rvcn::now_ms() - t1;
  }
  s->oq_tail += made;
  s->out_produced += int64_t(made);
  ++s->chunks;
  s->input_end_converted = int64_t(s->rs_in.inputs_for(uint64_t(s->chunks) * uint64_t(s->block)));
  if (s->mark_head == s->marks.size()) {
    s->marks.clear();
    s->mark_head = 0;
  }
  s->marks.push_back({s->out_produced, s->input_end_converted});
  s->times.hubert_ms = tm[0];
  s->times.f0_ms = tm[1];
  s->times.synth_ms = tm[2];
  s->index_ms = tm[3];
  s->resample_ms = s->rs_in_acc + rs_out_ms;
  s->times.total_ms = (rvcn::now_ms() - t0) + s->rs_in_acc;
  s->rs_in_acc = 0;
  ++s->times.calls;
  return RVCN_OK;
}

// The gate is closed: this chunk is not converted.  What was held back from the last converted chunk fades out, the
// rest is silence.
int skip_chunk(rvcn_stream* s, double t0, const double* tm) {
  const int xf = s->xfade;
  float* out = s->conv.data();
  for (int i = 0; i < xf; ++i) out[i] = s->carry[size_t(i)] * (1.f - s->fade[size_t(i)]);
  std::fill(out + xf, out + s->chunk, 0.f);
  std::fill(s->carry.begin(), s->carry.end(), 0.f);
  s->converting = false;
  s->gain = 1;
  ++s->gated;
  return emit_chunk(s, t0, tm);
}

// Converts the collected chunk (s->blk) and appends the result to the output queue.
int run_chunk(rvcn_stream* s) {
  const double t0 = rvcn::now_ms();
  const size_t W = size_t(s->window), B = size_t(s->block);
  if (s->nz.highpass) {
    s->hp[0].run(s->blk.data(), B);
    s->hp[1].run(s->blk.data(), B);
  }
  if (s->nz.lowpass) {
    s->lp[0].run(s->blk.data(), B);
    s->lp[1].run(s->blk.data(), B);
  }
  s->level_db = chunk_level_db(s->blk.data(), B);
  std::memmove(s->win.data(), s->win.data() + B, sizeof(float) * (W - B));
  std::memcpy(s->win.data() + (W - B), s->blk.data(), sizeof(float) * B);
  s->fill = 0;
  char err[512] = "";
  double tm[4] = {0, 0, 0, 0};
  // the gate: open while the level is at the threshold or above, and hold_chunks chunks longer
  bool open = true;
  if (s->nz.gate) {
    if (s->level_db >= s->nz.gate_db) s->hold_left = s->hold_chunks;
    else if (s->hold_left > 0) --s->hold_left;
    else open = false;
  }
  if (!open) {
    if (s->be.skip_window) {
      const int r = s->be.skip_window(s->be.self, s->win.data(), tm, err, sizeof err);
      if (r != RVCN_OK) {
        seterr(err[0] ? err : "backend failure");
        return r;
      }
    }
    return skip_chunk(s, t0, tm);
  }
  if (!s->converting) {
    // chunks were skipped: the window holds the audio of that time, the backend's own history does not
    const int r = s->be.resume ? s->be.resume(s->be.self, err, sizeof err) : s->be.reset(s->be.self, err, sizeof err);
    if (r != RVCN_OK) {
      seterr(err[0] ? err : "backend failure");
      return r;
    }
    s->converting = true;
    s->env_fresh = true;
  }
  const int r = s->be.process_window(s->be.self, s->win.data(), s->model_out.data(), tm, err, sizeof err);
  if (r != RVCN_OK) {
    seterr(err[0] ? err : "backend failure");
    return r;
  }
  // SOLA: among the sola+1 start positions pick the one whose first `xfade` samples correlate best with the tail
  // kept from the previous chunk, then crossfade (sin^2, level-corrected) into it (sola.hpp).
  const int chunk = s->chunk, xf = s->xfade, sola = s->sola;
  const float* tail = s->model_out.data();
  const float* carry = s->carry.data();
  float* out = s->conv.data();
  const rvcn::SolaJoin join = rvcn::sola_search(tail, carry, xf, sola);
  const float* al = tail + join.offset;
  rvcn::sola_mix(al, carry, s->fade.data(), xf, join.rho, out);
  std::memcpy(out + xf, al + xf, sizeof(float) * size_t(chunk - xf));
  std::memcpy(s->carry.data(), al + chunk, sizeof(float) * size_t(xf));
  if (s->nz.level_match && s->nz.level_match_rate < 1.f) match_level(s, s->win.data() + (W - size_t(s->tail16)), out);
  else s->gain = 1;
  return emit_chunk(s, t0, tm);
}

// Accepts n input samples, converting every chunk they complete.
int feed(rvcn_stream* s, const float* in, size_t n) {
  const size_t B = size_t(s->block);
  if (s->rs_in.identity()) {
    while (n > 0) {
      const size_t take = std::min(n, B - s->fill);
      std::memcpy(s->blk.data() + s->fill, in, sizeof(float) * take);
      s->fill += take;
      in += take;
      n -= take;
      s->in_total += int64_t(take);
      if (s->fill == B) {
        const int r = run_chunk(s);
        if (r != RVCN_OK) return r;
      }
    }
    return RVCN_OK;
  }
  while (n > 0) {
    const size_t take = std::min(n, kPiece);
    const double t0 = rvcn::now_ms();
    const size_t k = s->rs_in.process(in, take, s->tmp16.data());
    s->rs_in_acc += rvcn::now_ms() - t0;
    in += take;
    n -= take;
    s->in_total += int64_t(take);
    for (size_t done = 0; done < k;) {
      const size_t c = std::min(k - done, B - s->fill);
      std::memcpy(s->blk.data() + s->fill, s->tmp16.data() + done, sizeof(float) * c);
      s->fill += c;
      done += c;
      if (s->fill == B) {
        const int r = run_chunk(s);
        if (r != RVCN_OK) return r;
      }
    }
  }
  return RVCN_OK;
}

// Writes pending output to the caller.
int32_t deliver(rvcn_stream* s, float* out, int32_t cap) {
  const size_t n = std::min(size_t(cap > 0 ? cap : 0), s->oq_tail - s->oq_head);
  if (n == 0) return 0;
  std::memcpy(out, s->oq.data() + s->oq_head, sizeof(float) * n);
  s->oq_head += n;
  if (s->oq_head == s->oq_tail) s->oq_head = s->oq_tail = 0;
  s->out_written += int64_t(n);
  while (s->mark_head < s->marks.size()) {
    const rvcn_stream::Mark& m = s->marks[s->mark_head];
    if (s->out_written > s->mark_prev_end) s->input_end_written = m.input_end;
    if (s->out_written < m.out_end) break;
    s->mark_prev_end = m.out_end;
    ++s->mark_head;
  }
  return int32_t(n);
}

}  // namespace

extern "C" {

void rvcn_stream_config_init(rvcn_stream_config* c) {
  if (!c) return;
  std::memset(c, 0, sizeof *c);
  c->struct_size = sizeof *c;
  c->backend = RVCN_BACKEND_CPU;
  c->chunk_sec = 0.08;
  c->context_sec = 0.4;
  c->crossfade_sec = 0.05;
  c->sola_sec = 0.01;
  c->f0_mode = RVCN_F0_ROLLING;
  c->threads = 4;
  c->spin_us = -1;
  c->device = -1;
  c->precision = RVCN_PRECISION_DEFAULT;
  c->protect = 0.5f;
  c->lite_mode = RVCN_LITE_MODE_ORIGINAL;
}

const char* rvcn_backend_name(int32_t backend) {
  switch (backend) {
    case RVCN_BACKEND_CPU: return "cpu";
    case RVCN_BACKEND_TENSORRT: return "tensorrt";
    case RVCN_BACKEND_DIRECTML: return "directml";
    case RVCN_BACKEND_METAL: return "metal";
    case RVCN_BACKEND_ROCM: return "rocm";
    default: return nullptr;
  }
}

int rvcn_backend_status(int32_t backend, char* reason, size_t n) {
  if (reason && n) reason[0] = 0;
  return guard(0, [&] {
    std::string why;
    const int ok = backend_status(backend, why, nullptr);
    if (reason && n) std::snprintf(reason, n, "%s", why.c_str());
    return ok;
  });
}

int rvcn_probe_model(const char* synth_path, rvcn_model_info* info) {
  if (!synth_path || !info) {
    seterr("rvcn_probe_model: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_LOAD, [&] {
    rvcn::pth::Checkpoint ck(synth_path);
    rvcn::Synth s(ck, rvcn::Synth::ProbeOnly{});
    info->sample_rate = s.sr;
    info->has_f0 = s.has_f0 ? 1 : 0;
    info->n_speakers = s.n_speakers;
    info->vocoder = s.refine ? RVCN_VOCODER_REFINEGAN : RVCN_VOCODER_HIFIGAN;
    const std::string& e = s.embedder;
    info->embedder = e.empty() || e == "contentvec" ? RVCN_EMBEDDER_CONTENTVEC
                     : e == "chinese-hubert-base"   ? RVCN_EMBEDDER_CHINESE_HUBERT_BASE
                     : e == "japanese-hubert-base"  ? RVCN_EMBEDDER_JAPANESE_HUBERT_BASE
                     : e == "korean-hubert-base"    ? RVCN_EMBEDDER_KOREAN_HUBERT_BASE
                     : e == "spin"                  ? RVCN_EMBEDDER_SPIN
                     : e == "spin-v2"               ? RVCN_EMBEDDER_SPIN_V2
                                                    : RVCN_EMBEDDER_UNKNOWN;
    return int(RVCN_OK);
  });
}

int rvcn_stream_create(const rvcn_stream_config* c, rvcn_stream** out) {
  if (out) *out = nullptr;
  if (!c || !out || c->struct_size != sizeof(rvcn_stream_config) || !c->synth_path || !c->hubert_path) {
    seterr("rvcn_stream_create: invalid argument (NULL pointer, missing path or struct_size mismatch)");
    return RVCN_ERR_ARG;
  }
  int chunk_ms = 0, context_ms = 0, crossfade_ms = 0, sola_ms = 0;
  if (!sec_to_ms(c->chunk_sec, 10, 2000, &chunk_ms) || !sec_to_ms(c->context_sec, 0, 10000, &context_ms) ||
      !sec_to_ms(c->crossfade_sec, 10, 500, &crossfade_ms) || !sec_to_ms(c->sola_sec, 0, 100, &sola_ms) || crossfade_ms > chunk_ms) {
    seterr("rvcn_stream_create: chunk_sec (0.01..2), context_sec (0..10), crossfade_sec (0.01..0.5, not longer than chunk_sec) and "
           "sola_sec (0..0.1) must be multiples of 0.01 s");
    return RVCN_ERR_ARG;
  }
  if (!rate_ok(c->in_sample_rate) || !rate_ok(c->out_sample_rate)) {
    seterr("rvcn_stream_create: in_sample_rate / out_sample_rate must be 0 (default) or within 8000..192000");
    return RVCN_ERR_ARG;
  }
  if (c->threads < 1 || c->threads > 256 || c->n_cpus < 0 || (c->n_cpus > 0 && !c->cpus) ||
      (c->f0_mode != RVCN_F0_ROLLING && c->f0_mode != RVCN_F0_FULL) || c->precision < RVCN_PRECISION_DEFAULT || c->precision > RVCN_PRECISION_FP16) {
    seterr("rvcn_stream_create: invalid threads / cpus / f0_mode / precision");
    return RVCN_ERR_ARG;
  }
  if (c->lite_mode != RVCN_LITE_MODE_ORIGINAL && c->lite_mode != RVCN_LITE_MODE_1 && c->lite_mode != RVCN_LITE_MODE_2) {
    seterr("rvcn_stream_create: invalid lite_mode");
    return RVCN_ERR_ARG;
  }
  // lite mode 2: the causal HuBERT exists on the CPU backend only; the others run mode 1
  const bool causal = c->lite_mode == RVCN_LITE_MODE_2 && c->backend == RVCN_BACKEND_CPU;
  if (causal && !(c->causal_hubert_path && *c->causal_hubert_path)) {
    seterr("rvcn_stream_create: lite_mode 2 on the cpu backend needs causal_hubert_path");
    return RVCN_ERR_ARG;
  }
  if (!(c->pitch_shift >= -48.f && c->pitch_shift <= 48.f)) {
    seterr("rvcn_stream_create: pitch_shift must be within -48..48 semitones");
    return RVCN_ERR_ARG;
  }
  if (!(c->index_ratio >= 0.f && c->index_ratio <= 1.f) || !(c->protect >= 0.f && c->protect <= 0.5f)) {
    seterr("rvcn_stream_create: index_ratio must be within 0..1 and protect within 0..0.5");
    return RVCN_ERR_ARG;
  }
  rvcn_backend_create_fn create = nullptr;
  int rc = guard(RVCN_ERR_RUNTIME, [&] {
    std::string why;
    if (!backend_status(c->backend, why, &create)) {
      seterr(why);
      return int(RVCN_ERR_UNSUPPORTED);
    }
    return int(RVCN_OK);
  });
  if (rc != RVCN_OK) return rc;
  return guard(RVCN_ERR_LOAD, [&] {
    const double t0 = rvcn::now_ms();
    auto s = std::make_unique<rvcn_stream>();
    const int tail_ms = chunk_ms + crossfade_ms + sola_ms;
    s->window = (context_ms + tail_ms) * 16;
    s->block = chunk_ms * 16;
    // frames of the synthesizer for this window (same rule as rvcn::Pipeline)
    const int hubert_frames = (s->window - 400) / 320 + 1;
    const int T = std::min(s->window / 160, 2 * (hubert_frames + 1));
    const int tail_frames = tail_ms / 10;
    // lite mode 1 / 2: a 10 ms crossfade; the rest of crossfade_ms stays in the window as right context and is not
    // used as audio (the tail held back, and with it the delay, is unchanged)
    const int join_ms = c->lite_mode != RVCN_LITE_MODE_ORIGINAL ? 10 : crossfade_ms;
    const int unused_frames = (crossfade_ms - join_ms) / 10;
    if (s->window < 1600 || T < tail_frames) throw std::runtime_error("rvcn_stream_create: the window is too short for this chunk / crossfade");
    rvcn_backend_params p{};
    p.struct_size = sizeof p;
    p.synth_path = c->synth_path;
    p.hubert_path = c->hubert_path;
    p.rmvpe_path = c->rmvpe_path && *c->rmvpe_path ? c->rmvpe_path : nullptr;
    p.cache_dir = c->cache_dir && *c->cache_dir ? c->cache_dir : nullptr;
    p.window_samples = s->window;
    p.block_samples = s->block;
    p.skip_head_frames = T - tail_frames;
    p.f0_mode = c->f0_mode;
    p.threads = c->threads;
    p.cpus = c->n_cpus > 0 ? c->cpus : nullptr;
    p.n_cpus = c->n_cpus;
    p.spin_us = c->spin_us;
    p.device = c->device;
    p.precision = c->precision;
    p.speaker = c->speaker_id;
    p.pitch_semitones = c->pitch_shift;
    p.seed = c->seed;
    p.index_path = c->index_path && *c->index_path ? c->index_path : nullptr;
    p.index_ratio = c->index_ratio;
    p.protect = c->protect;
    p.skip_tail_frames = unused_frames;
    p.causal_hubert_path = causal ? c->causal_hubert_path : nullptr;
    s->index_ratio = c->index_ratio;
    s->protect = c->protect;
    char err[512] = "";
    const int r = create(&p, &s->be, err, sizeof err);
    if (r != RVCN_OK) {
      s->be.self = nullptr;
      const Plugin* plugin = c->backend == RVCN_BACKEND_TENSORRT ? &g_trt : c->backend == RVCN_BACKEND_ROCM ? &g_rocm : nullptr;
      if (plugin && outdated_for_astraf0(p, err))
        seterr(std::string(plugin->file) + " is too old for AstraF0 (it was built from version 3.0.4 or earlier). Rebuild it from the "
               "source of this version, or select RMVPE as the pitch estimator");
      else
        seterr(err[0] ? err : "backend creation failed");
      return r;
    }
    const rvcn_backend_instance& b = s->be;
    if (p.index_path && !b.index_loaded) throw std::runtime_error("rvcn_stream_create: this backend does not support the feature index");
    if (b.samples_per_frame * 100 != b.sample_rate ||
        (b.out_samples != tail_frames * b.samples_per_frame && b.out_samples != (tail_frames - unused_frames) * b.samples_per_frame))
      throw std::runtime_error("rvcn_stream_create: internal error (backend output length does not match the geometry)");
    if (c->speaker_id < 0 || c->speaker_id >= b.n_speakers) throw std::runtime_error("rvcn_stream_create: speaker_id out of range for this model");
    const int per_ms = b.sample_rate / 1000;
    s->chunk = chunk_ms * per_ms;
    s->xfade = join_ms * per_ms;
    s->sola = sola_ms * per_ms;
    s->win.assign(size_t(s->window), 0.f);
    s->model_out.assign(size_t(b.out_samples), 0.f);
    s->carry.assign(size_t(s->xfade), 0.f);
    s->fade.resize(size_t(s->xfade));
    for (int i = 0; i < s->xfade; ++i) {
      const double ph = (double(i) + 0.5) / double(s->xfade), sn = std::sin(0.5 * 3.14159265358979323846 * ph);
      s->fade[size_t(i)] = float(sn * sn);
    }
    s->blk.assign(size_t(s->block), 0.f);
    s->conv.assign(size_t(s->chunk), 0.f);
    rvcn_noise_config_init(&s->nz);
    s->tail16 = tail_ms * 16;
    // 0.2 s, and never shorter than the tail that is still to come out when the level drops
    s->hold_chunks = (std::max(200, crossfade_ms + sola_ms) + chunk_ms - 1) / chunk_ms;
    s->marks.reserve(64);
    rvcn_stream_info& i = s->info;
    i.backend = c->backend;
    i.model_sample_rate = b.sample_rate;
    i.has_f0 = b.has_f0;
    i.n_speakers = b.n_speakers;
    i.window_samples = s->window;
    i.chunk_sec = chunk_ms / 1000.0;
    i.context_sec = context_ms / 1000.0;
    i.crossfade_sec = crossfade_ms / 1000.0;
    i.sola_sec = sola_ms / 1000.0;
    i.speaker_needs_rebuild = b.speaker_needs_rebuild;
    std::snprintf(i.description, sizeof i.description, "%s", b.description);
    i.index_loaded = b.index_loaded;
    i.index_queries = b.index_queries;
    i.index_vectors = b.index_vectors;
    i.index_lists = b.index_lists;
    i.index_bytes = b.index_bytes;
    i.index_load_ms = b.index_load_ms;
    i.lite_mode = c->lite_mode;
    i.join_crossfade_sec = join_ms / 1000.0;
    i.causal_hubert = causal ? 1 : 0;
    setup_rates(s.get(), c->in_sample_rate, c->out_sample_rate);
    clear_state(s.get());
    i.build_ms = rvcn::now_ms() - t0;
    *out = s.release();
    return int(RVCN_OK);
  });
}

void rvcn_stream_destroy(rvcn_stream* s) {
  try {
    delete s;
  } catch (...) {
  }
}

int rvcn_stream_get_info(const rvcn_stream* s, rvcn_stream_info* info) {
  if (!s || !info) {
    seterr("rvcn_stream_get_info: invalid argument");
    return RVCN_ERR_ARG;
  }
  *info = s->info;
  return RVCN_OK;
}

int rvcn_stream_process(rvcn_stream* s, const float* in, int32_t n_in, float* out, int32_t cap, int32_t* n_out) {
  if (n_out) *n_out = 0;
  if (!s || n_in < 0 || cap < 0 || (n_in > 0 && !in) || (cap > 0 && !out)) {
    seterr("rvcn_stream_process: invalid argument (NULL stream, negative count, or NULL buffer with a non-zero count)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    if (n_in > 0) s->flushed = false;
    const int r = feed(s, in, size_t(n_in));
    if (r != RVCN_OK) return r;
    const int32_t n = deliver(s, out, cap);
    if (n_out) *n_out = n;
    return int(RVCN_OK);
  });
}

int rvcn_stream_flush(rvcn_stream* s, float* out, int32_t cap, int32_t* n_out) {
  if (n_out) *n_out = 0;
  if (!s || cap < 0 || (cap > 0 && !out)) {
    seterr("rvcn_stream_flush: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    static const float zeros[kPiece] = {};
    const rvcn_stream_info& i = s->info;
    // everything that corresponds to the input accepted so far: its length at the output rate + the latency
    const int64_t target = (s->in_total * i.out_sample_rate + i.in_sample_rate - 1) / i.in_sample_rate +
                           int64_t(std::ceil(i.latency_sec * i.out_sample_rate - 1e-9));
    while (!s->flushed && s->in_total > 0 && s->out_produced < target) {
      // zeros up to the end of the current chunk
      int64_t need = int64_t(s->rs_in.inputs_for(uint64_t(s->chunks + 1) * uint64_t(s->block))) - s->in_total;
      if (need < 1) need = 1;
      while (need > 0) {
        const size_t take = size_t(std::min<int64_t>(need, int64_t(kPiece)));
        const int r = feed(s, zeros, take);
        if (r != RVCN_OK) return r;
        need -= int64_t(take);
      }
    }
    s->flushed = true;
    const int32_t n = deliver(s, out, cap);
    if (n_out) *n_out = n;
    return int(RVCN_OK);
  });
}

int64_t rvcn_stream_output_bound(const rvcn_stream* s, int64_t n_in) {
  if (!s || n_in < 0) {
    seterr("rvcn_stream_output_bound: invalid argument");
    return RVCN_ERR_ARG;
  }
  const uint64_t n16 = s->rs_in.outputs_after(uint64_t(s->in_total) + uint64_t(n_in));
  const uint64_t chunks = n16 / uint64_t(s->block);
  const uint64_t produced = s->rs_out.outputs_after(chunks * uint64_t(s->chunk));
  return int64_t(produced) - s->out_written;
}

int rvcn_stream_get_position(const rvcn_stream* s, rvcn_stream_position* pos) {
  if (!s || !pos) {
    seterr("rvcn_stream_get_position: invalid argument");
    return RVCN_ERR_ARG;
  }
  pos->input_samples = s->in_total;
  pos->output_samples = s->out_written;
  pos->chunks = s->chunks;
  pos->input_end = s->input_end_written;
  pos->buffered_input = s->in_total - s->input_end_converted;
  pos->pending_output = s->out_produced - s->out_written;
  return RVCN_OK;
}

int rvcn_stream_reset(rvcn_stream* s) {
  if (!s) {
    seterr("rvcn_stream_reset: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    char err[512] = "";
    const int r = s->be.reset(s->be.self, err, sizeof err);
    if (r != RVCN_OK) {
      seterr(err[0] ? err : "backend reset failed");
      return r;
    }
    clear_state(s);
    return int(RVCN_OK);
  });
}

int rvcn_stream_set_sample_rates(rvcn_stream* s, int32_t in_rate, int32_t out_rate) {
  if (!s || !rate_ok(in_rate) || !rate_ok(out_rate)) {
    seterr("rvcn_stream_set_sample_rates: invalid argument (0 = default, or 8000..192000)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_ARG, [&] {
    char err[512] = "";
    const int r = s->be.reset(s->be.self, err, sizeof err);
    if (r != RVCN_OK) {
      seterr(err[0] ? err : "backend reset failed");
      return int(RVCN_ERR_RUNTIME);
    }
    setup_rates(s, in_rate, out_rate);
    clear_state(s);
    return int(RVCN_OK);
  });
}

int rvcn_stream_set_pitch_shift(rvcn_stream* s, float semitones) {
  if (!s || !(semitones >= -48.f && semitones <= 48.f)) {
    seterr("rvcn_stream_set_pitch_shift: invalid argument (range -48..48 semitones)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] { return s->be.set_pitch(s->be.self, semitones); });
}

int rvcn_stream_set_speaker_id(rvcn_stream* s, int32_t speaker) {
  if (!s || speaker < 0 || speaker >= s->info.n_speakers) {
    seterr("rvcn_stream_set_speaker_id: invalid argument (speaker_id out of range)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    char err[512] = "";
    const int r = s->be.set_speaker(s->be.self, speaker, err, sizeof err);
    if (r != RVCN_OK) seterr(err[0] ? err : "set_speaker_id failed");
    return r;
  });
}

int rvcn_stream_set_index(rvcn_stream* s, float index_ratio, float protect) {
  if (!s || !(index_ratio >= 0.f && index_ratio <= 1.f) || !(protect >= 0.f && protect <= 0.5f)) {
    seterr("rvcn_stream_set_index: invalid argument (index_ratio 0..1, protect 0..0.5)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    s->index_ratio = index_ratio;
    s->protect = protect;
    if (!s->be.index_loaded || !s->be.set_index) return int(RVCN_OK);
    return s->be.set_index(s->be.self, index_ratio, protect);
  });
}

void rvcn_noise_config_init(rvcn_noise_config* c) {
  if (!c) return;
  std::memset(c, 0, sizeof *c);
  c->struct_size = sizeof *c;
  c->highpass_hz = 100.f;
  c->lowpass_hz = 7600.f;
  c->gate_db = -60.f;
}

int rvcn_stream_set_noise(rvcn_stream* s, const rvcn_noise_config* c) {
  if (!s || !c || c->struct_size != sizeof(rvcn_noise_config) || !(c->highpass_hz >= 20.f && c->highpass_hz <= 1000.f) ||
      !(c->lowpass_hz >= 1000.f && c->lowpass_hz <= 7600.f) || !(c->gate_db >= -100.f && c->gate_db <= 0.f) ||
      !(c->level_match_rate >= 0.f && c->level_match_rate <= 1.f)) {
    seterr("rvcn_stream_set_noise: invalid argument (highpass_hz 20..1000, lowpass_hz 1000..7600, gate_db -100..0, "
           "level_match_rate 0..1)");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    // a filter that starts (or restarts) begins without history
    if (c->highpass && !s->nz.highpass) s->hp[0].z1 = s->hp[0].z2 = s->hp[1].z1 = s->hp[1].z2 = 0;
    if (c->lowpass && !s->nz.lowpass) s->lp[0].z1 = s->lp[0].z2 = s->lp[1].z1 = s->lp[1].z2 = 0;
    if (c->level_match && !s->nz.level_match) s->env_fresh = true;
    if (c->gate && !s->nz.gate) s->hold_left = s->hold_chunks;
    butterworth4(s->hp, true, double(c->highpass_hz));
    butterworth4(s->lp, false, double(c->lowpass_hz));
    s->nz = *c;
    s->nz.highpass = c->highpass != 0;
    s->nz.lowpass = c->lowpass != 0;
    s->nz.gate = c->gate != 0;
    s->nz.level_match = c->level_match != 0;
    return int(RVCN_OK);
  });
}

int rvcn_stream_get_noise_state(const rvcn_stream* s, rvcn_noise_state* st) {
  if (!s || !st) {
    seterr("rvcn_stream_get_noise_state: invalid argument");
    return RVCN_ERR_ARG;
  }
  st->gate_closed = s->converting ? 0 : 1;
  st->gated_chunks = s->gated;
  st->level_db = s->level_db;
  st->gain_db = float(20.0 * std::log10(std::max(s->gain, 1e-6)));
  return RVCN_OK;
}

double rvcn_stream_index_ms(const rvcn_stream* s) { return s ? s->index_ms : 0.0; }
double rvcn_stream_resample_ms(const rvcn_stream* s) { return s ? s->resample_ms : 0.0; }

int rvcn_probe_index(const char* index_path, rvcn_index_info* info) {
  if (!index_path || !info) {
    seterr("rvcn_probe_index: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_LOAD, [&] {
    rvcn::FeatureIndex ix(index_path, true);
    info->vectors = int64_t(ix.ntotal);
    info->lists = int64_t(ix.nlist);
    info->nprobe = int64_t(ix.nprobe);
    info->memory_bytes = int64_t(ix.memory_bytes());
    return int(RVCN_OK);
  });
}

int rvcn_stream_get_times(const rvcn_stream* s, rvcn_times* t) {
  if (!s || !t) {
    seterr("rvcn_stream_get_times: invalid argument");
    return RVCN_ERR_ARG;
  }
  *t = s->times;
  return RVCN_OK;
}

}  // extern "C"
