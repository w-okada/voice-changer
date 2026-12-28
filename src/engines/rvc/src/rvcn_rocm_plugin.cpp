// rvc-native: ROCm (AMD GPU) window backend, built as a separate shared library (librvcn_rocm.so) that the C API loads at
// run time (src/rvcn_stream.cpp).  It links nothing of ROCm: HIP and hipRTC are loaded when the backend is asked for
// (include/rvcn/rocm/), so it can be built and shipped without them.
//
// Form: as the TensorRT backend, four graphs chained on the GPU (HuBERT | RMVPE | F0 processing | synthesizer; two for
// models without F0).  The HuBERT and RMVPE stages hold nothing of the voice model: they are kept in a table keyed by GPU,
// file and length, and are shared by the streams that are alive (replacing a voice model by creating the new stream first
// only builds the other two).  All streams on one GPU share one HIP stream and are serialised by a mutex.
// Precision: always fp32; a request for fp16 is answered in the description.
// The speaker embedding is a constant of the graph: changing the speaker needs a new stream.
// Clean-room.
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include "rvcn/backend_iface.h"
#include "rvcn/file_id.hpp"
#include "rvcn/rocm/rocm_single.hpp"
#include "rvcn/rvcn.h"

namespace {
using namespace rvcn;
using hiprt::wall_ms;
using rocm::Context;
using rocm::Engine;
using rocm::RocmSingle;
using rocm::default_device;

template <class F>
int guarded(int code, char* err, size_t errn, F&& f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    std::snprintf(err, errn, "out of memory");
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return code;
}

// The (single-threaded) pool lives here because the mel spectrogram helper of a shared RMVPE stage keeps a pointer to it.
struct Gpu {
  std::mutex m;
  ThreadPool pool{1};
  Context cx;
  explicit Gpu(int device) : cx(device) {}
};
struct Stage {
  std::shared_ptr<Gpu> gpu;  // keeps the stream alive
  std::unique_ptr<Engine> engine;
  ~Stage() { engine.reset(); }
};
std::mutex g_table_mutex;
std::map<int, std::weak_ptr<Gpu>> g_gpus;
std::map<std::string, std::weak_ptr<Stage>> g_stages;

std::shared_ptr<Gpu> gpu_for(int device) {
  std::lock_guard<std::mutex> lock(g_table_mutex);
  if (device < 0) device = default_device();
  std::shared_ptr<Gpu> g = g_gpus[device].lock();
  if (!g) {
    g = std::make_shared<Gpu>(device);
    g_gpus[device] = g;
  }
  return g;
}
// The stage with this key: the one of a living stream, or a new one made by `make`.  The caller holds the GPU's mutex.
template <class F>
std::shared_ptr<Stage> stage_for(const std::string& key, const std::shared_ptr<Gpu>& gpu, bool* reused, F&& make) {
  std::shared_ptr<Stage> st;
  {
    std::lock_guard<std::mutex> lock(g_table_mutex);
    for (auto it = g_stages.begin(); it != g_stages.end();)  // drop the entries of released stages
      it = it->second.expired() ? g_stages.erase(it) : std::next(it);
    auto it = g_stages.find(key);
    if (it != g_stages.end()) st = it->second.lock();
  }
  *reused = st != nullptr;
  if (st) return st;
  st = std::make_shared<Stage>();
  st->gpu = gpu;
  st->engine = make();
  std::lock_guard<std::mutex> lock(g_table_mutex);
  g_stages[key] = st;
  return st;
}

struct Instance {
  std::shared_ptr<Gpu> gpu;
  std::shared_ptr<Stage> hubert, rmvpe;
  std::unique_ptr<dml::DmlSinglePipeline> sp;
  std::unique_ptr<RocmSingle> be;
  ~Instance() {
    if (gpu) {
      std::lock_guard<std::mutex> lock(gpu->m);
      gpu->cx.a.hipSetDevice(gpu->cx.device);
      gpu->cx.a.hipStreamSynchronize(gpu->cx.stream);
      be.reset();  // programs before the stream they run on
      sp.reset();
      hubert.reset();
      rmvpe.reset();
    }
    gpu.reset();
  }
};

int m_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<Instance*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->sp->process_window(*b->be, window, out);
    times[0] = times[1] = times[2] = 0;  // the stages overlap in the queue: no per-stage times
    times[3] = b->sp->index_mode ? b->sp->ms_index : 0;
    return int(RVCN_OK);
  });
}
int m_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<Instance*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->be->reset_state();
    return int(RVCN_OK);
  });
}
int m_set_pitch(void* self, float st) {
  static_cast<Instance*>(self)->sp->opt.pitch = st;
  return RVCN_OK;
}
int m_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  if (sid == static_cast<Instance*>(self)->sp->opt.speaker) return RVCN_OK;
  std::snprintf(err, errn, "rocm backend: the speaker is part of the graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int m_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<Instance*>(self);
  b->sp->mixer.ratio = ratio;
  b->sp->mixer.protect = protect;
  return RVCN_OK;
}
void m_destroy(void* self) {
  try {
    delete static_cast<Instance*>(self);
  } catch (...) {
  }
}
}  // namespace

extern "C" {

__attribute__((visibility("default"))) int rvcn_rocm_iface_version(void) { return RVCN_BACKEND_IFACE_VERSION; }

// RVCN_OK: the ROCm libraries are there and an AMD GPU is usable; otherwise `err` says what is missing.
__attribute__((visibility("default"))) int rvcn_rocm_probe(char* err, size_t errn) {
  return guarded(RVCN_ERR_UNSUPPORTED, err, errn, [] {
    default_device();
    return int(RVCN_OK);
  });
}

__attribute__((visibility("default"))) int rvcn_rocm_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_rocm_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const double t0 = wall_ms();
    dml::Tune::gemm_hubert = true;
    dml::Tune::gemm_synth = false;
    auto b = std::make_unique<Instance>();
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    const bool with_index = p->index_path && *p->index_path;
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);  // before the expensive build: fails early on a bad file
    const std::shared_ptr<Gpu> gpu = gpu_for(p->device);
    // Declared after `b`, so it is released before b's destructor (which takes the mutex) runs when something throws.
    std::unique_lock<std::mutex> lock(gpu->m);
    b->gpu = gpu;
    Context& cx = gpu->cx;
    cx.use();
    const std::string dev = std::to_string(cx.device) + "|";
    const int window = p->window_samples;
    const int hubert_frames = window >= 400 ? (window - 400) / 320 + 1 : 0;  // the rule of the HuBERT feature extractor
    const int T = std::min(window / 160, 2 * (hubert_frames + 1));
    if (hubert_frames < 1) throw std::runtime_error("pipeline: invalid window / block");
    bool reused_h = false, reused_r = false;
    {
      const std::string key = "hubert|" + file_fingerprint(p->hubert_path) + "|" + std::to_string(window);
      b->hubert = stage_for(dev + key, gpu, &reused_h, [&] {
        auto part = dml::make_hubert_part(p->hubert_path, window, true);
        if (part->hubert_frames != hubert_frames || part->T != T) throw std::runtime_error("internal error (HuBERT frames)");
        part->g.output(part->phone);
        return std::make_unique<Engine>(cx, part->g, "hubert");
      });
    }
    dml::StageReuse reuse;
    reuse.hubert_frames = hubert_frames;
    reuse.rmvpe = p->rmvpe_path != nullptr;  // built below once the model is known to use F0
    b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, p->rmvpe_path ? p->rmvpe_path : "", po, gpu->pool, false, true, true, &reuse);
    dml::DmlSinglePipeline& sp = *b->sp;
    if (sp.T != T) throw std::runtime_error("internal error (frames)");
    if (po.speaker < 0 || po.speaker >= sp.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    const bool f0 = sp.has_f0;
    const bool astra = f0 && sp.astra;  // runs on the CPU: no RMVPE stage
    if (f0 && !astra) {
      const std::string key = "rmvpe|" + file_fingerprint(p->rmvpe_path) + "|" + std::to_string(sp.f0_samples);
      b->rmvpe = stage_for(dev + key, gpu, &reused_r, [&] {
        auto part = dml::make_rmvpe_part(p->rmvpe_path, sp.f0_samples);
        part->g.output(part->sal);
        return std::make_unique<Engine>(cx, part->g, "rmvpe");
      });
    }
    if (with_index) {
      out->index_loaded = 1;
      out->index_vectors = int64_t(index->ntotal);
      out->index_lists = int64_t(index->nlist);
      out->index_bytes = int64_t(index->memory_bytes());
      out->index_load_ms = index->load_ms;
      sp.set_index(std::move(index));
      sp.mixer.ratio = p->index_ratio;
      sp.mixer.protect = p->protect;
      out->index_queries = sp.mixer.queries();
    }
    out->set_index = m_set_index;
    b->be = std::make_unique<RocmSingle>(cx, sp, with_index, b->hubert->engine.get(), b->rmvpe ? b->rmvpe->engine.get() : nullptr);
    const double t_built = wall_ms();
    {  // the first calls are slow; then start clean
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(sp.out_samples));
      for (int i = 0; i < 3; ++i) sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      sp.reseed();
    }
    if (std::getenv("RVCN_BUILD_TRACE")) {
      auto note = [](const Engine* e, bool reused) {
        if (e && !reused) std::fprintf(stderr, "[rvcn build]   engine %-7s %s\n", e->name.c_str(), e->trace().c_str());
      };
      note(b->hubert->engine.get(), reused_h);
      if (b->rmvpe) note(b->rmvpe->engine.get(), reused_r);
      note(b->be->ea.get(), false);
      note(b->be->ec.get(), false);
      std::fprintf(stderr, "[rvcn build] rocm total %.0f ms | first calls %.0f\n", wall_ms() - t0, wall_ms() - t_built);
    }
    sp.release_graph();
    out->sample_rate = sp.sr;
    out->out_samples = sp.out_samples;
    out->frames = sp.T;
    out->has_f0 = f0 ? 1 : 0;
    out->n_speakers = sp.n_speakers;
    out->samples_per_frame = sp.sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = wall_ms() - t0;
    std::snprintf(out->description, sizeof out->description, "rocm %s%s [%.48s] %s flow+generator=fp32%s reused=%s", astra ? "3-graphs" : f0 ? "4-graphs" : "2-graphs",
                  with_index ? "+cpu-index" : "", cx.device_name.c_str(), !f0 ? "rmvpe=-" : astra ? "astraf0=fp32(cpu)" : "rmvpe=fp32",
                  p->precision == RVCN_PRECISION_FP16 ? " (fp16 requested: not offered, running fp32)" : "",
                  reused_h && reused_r ? "hubert+rmvpe" : reused_h ? "hubert" : reused_r ? "rmvpe" : "none");
    out->process_window = m_process;
    out->reset = m_reset;
    out->set_pitch = m_set_pitch;
    out->set_speaker = m_set_speaker;
    out->destroy = m_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}

}  // extern "C"
