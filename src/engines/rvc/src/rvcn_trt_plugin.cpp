// rvc-native: TensorRT window backend, built as a separate shared library (librvcn_trt.so) that the C API loads at
// run time (src/rvcn_stream.cpp).  Only this library links TensorRT-RTX and the CUDA runtime.
//
// Form: the staged form, four engines chained on the GPU (HuBERT | RMVPE | F0 processing | synthesizer; two for
// models without F0), CUDA graph capture, TF32 off.  It is as fast as one engine for the whole pipeline, and the
// HuBERT and RMVPE engines hold nothing of the voice model:
//   * they are kept in a table of this library, keyed by GPU, file (content fingerprint, include/rvcn/file_id.hpp),
//     length (window for HuBERT, F0 input length for RMVPE) and precision, and counted by the streams that use them;
//   * a stream created while another stream with the same key is alive uses the same engines and only builds the
//     two small ones that depend on the voice model (F0 processing: pitch embedding and sine source; synthesizer).
//     hubert_base.pt / rmvpe.pt are not even read then.  The application replaces a voice model by creating the new
//     stream before it destroys the old one;
//   * when the last stream using them is destroyed they are released.
// All streams on one GPU share one TensorRT runtime and one CUDA stream, and their calls are serialised by a mutex
// (streams that share engines must not overlap; the others would compete for the GPU anyway).
// Plans (cache_dir): the HuBERT, RMVPE and synthesizer plans are found by the fingerprint of the model file + the
// lengths + the settings, without reading the weights: when the plan exists, hubert_base.pt / rmvpe.pt are not parsed
// and no graph is built for them (trt::Engine::Source; RVCN_TRT_GRAPH_VERSION must be raised when graph building
// changes).  The small F0 graph is still keyed by its content.
// Precision (per node):
//   DEFAULT / FP32           : everything fp32
//   FP16, model with F0      : HuBERT fp32 | RMVPE: convolutional part fp16, GRU and output layer fp32 | F0 processing
//                              fp32 | TextEncoder fp32 | Flow + generator fp16.  The fastest form, but fp16 in RMVPE
//                              moves a few F0 frames across the voiced / unvoiced threshold, and the blocks holding
//                              them differ audibly from fp32.
//   FP16, model without F0   : TextEncoder fp32, Flow + generator fp16 (these models amplify input error, so HuBERT
//                              and the TextEncoder stay fp32)
// With an AstraF0 file as rmvpe_path: three engines; AstraF0 runs on the CPU and F0 processing starts from its estimate.
// With a feature index (index_path): the same engines, but the HuBERT output crosses the CPU for the search
// (include/rvcn/index.hpp) before the synthesizer runs.  The same precision rules apply per engine.
// The speaker embedding is a constant of the compiled graph: changing the speaker needs a new stream.
// Clean-room.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include "rvcn/backend_iface.h"
#include "rvcn/file_id.hpp"
#include "rvcn/rvcn.h"
#include "rvcn/trt/trt_single.hpp"

namespace {
using namespace rvcn;

// One per GPU: the runtime and the CUDA stream of every stream on it, and the mutex that serialises their calls.
// The (single-threaded) pool lives here because the mel spectrogram helper of a shared RMVPE stage keeps a pointer to it.
struct Gpu {
  std::mutex m;
  ThreadPool pool{1};
  trt::Context cx;
  explicit Gpu(int device) : cx(false, -1, device) {}
};
// A compiled stage without anything of the voice model (HuBERT or RMVPE), used by every stream with the same key.
struct Stage {
  std::shared_ptr<Gpu> gpu;  // keeps the runtime alive
  std::unique_ptr<trt::Engine> engine;
  int hubert_frames = 0;  // HuBERT
  std::string plan_path;  // "" without a cache directory
  bool fresh = true;      // created by the stream that is being built (its kernel cache is saved after the warm-up)
  ~Stage() { engine.reset(); }
};
std::mutex g_table_mutex;
std::map<int, std::weak_ptr<Gpu>> g_gpus;
std::map<std::string, std::weak_ptr<Stage>> g_stages;

std::shared_ptr<Gpu> gpu_for(int device) {
  std::lock_guard<std::mutex> lock(g_table_mutex);
  std::shared_ptr<Gpu> g = g_gpus[device].lock();
  if (!g) {
    g = std::make_shared<Gpu>(device);
    g_gpus[device] = g;
  } else if (device >= 0) {
    trt::cu(cudaSetDevice(device), "cudaSetDevice");  // per thread
  }
  return g;
}
std::shared_ptr<Stage> find_stage(const std::string& key) {
  std::lock_guard<std::mutex> lock(g_table_mutex);
  for (auto it = g_stages.begin(); it != g_stages.end();)  // drop the entries of released stages
    it = it->second.expired() ? g_stages.erase(it) : std::next(it);
  auto it = g_stages.find(key);
  return it == g_stages.end() ? nullptr : it->second.lock();
}
void publish_stage(const std::string& key, const std::shared_ptr<Stage>& st) {
  std::lock_guard<std::mutex> lock(g_table_mutex);
  g_stages[key] = st;
}
// The stage with this key: the one of a living stream, or a new one made by `make`.
template <class F>
std::shared_ptr<Stage> stage_for(const std::string& key, const std::shared_ptr<Gpu>& gpu, bool* reused, F&& make) {
  std::shared_ptr<Stage> st = find_stage(key);
  *reused = st != nullptr;
  if (st) {
    st->fresh = false;
    if (!st->plan_path.empty()) trt::touch_file(st->plan_path);  // in use: cache cleaners go by the time of modification
    return st;
  }
  st = std::make_shared<Stage>();
  st->gpu = gpu;
  st->engine = make();
  st->plan_path = st->engine->plan_path();
  publish_stage(key, st);
  return st;
}

struct TrtBackend {
  std::shared_ptr<Gpu> gpu;
  std::shared_ptr<Stage> hubert, rmvpe;
  std::unique_ptr<dml::DmlSinglePipeline> sp;
  std::unique_ptr<trt::TrtSingle> be;
  ~TrtBackend() {
    if (gpu) {
      std::lock_guard<std::mutex> lock(gpu->m);
      be.reset();  // engines before the runtime / stream they were created on
      sp.reset();
      hubert.reset();
      rmvpe.reset();
    }
    gpu.reset();
  }
};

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

int t_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<TrtBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->sp->process_window(*b->be, window, out);
    times[0] = times[1] = times[2] = 0;  // one engine: no per-stage times
    times[3] = b->sp->index_mode ? b->sp->ms_index : 0;
    return int(RVCN_OK);
  });
}
int t_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<TrtBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->be->reset_state();
    return int(RVCN_OK);
  });
}
int t_set_pitch(void* self, float st) {
  static_cast<TrtBackend*>(self)->sp->opt.pitch = st;
  return RVCN_OK;
}
int t_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  auto* b = static_cast<TrtBackend*>(self);
  if (sid == b->sp->opt.speaker) return RVCN_OK;
  std::snprintf(err, errn, "tensorrt backend: the speaker is part of the compiled graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int t_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<TrtBackend*>(self);
  b->sp->mixer.ratio = ratio;
  b->sp->mixer.protect = protect;
  return RVCN_OK;
}
void t_destroy(void* self) {
  try {
    delete static_cast<TrtBackend*>(self);
  } catch (...) {
  }
}
}  // namespace

extern "C" {

__attribute__((visibility("default"))) int rvcn_trt_iface_version(void) { return RVCN_BACKEND_IFACE_VERSION; }

__attribute__((visibility("default"))) int rvcn_trt_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_trt_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const double t0 = trt::wall_ms();
    trt::set_tf32(false);
    dml::Tune::gemm_hubert = true;
    dml::Tune::gemm_synth = false;
    auto b = std::make_unique<TrtBackend>();
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    b->gpu = gpu_for(p->device);
    std::lock_guard<std::mutex> lock(b->gpu->m);
    trt::Context& cx = b->gpu->cx;
    const bool with_index = p->index_path && *p->index_path;
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);  // before the expensive engine build: fails early on a bad file
    trt::Options o;  // F0 processing: fp32
    o.tf32 = false;
    o.cuda_graph = true;
    if (p->cache_dir) o.cache_dir = p->cache_dir;
    // The stages that do not depend on the voice model: the ones of a living stream when the key is the same,
    // otherwise from the plan cache (found by the fingerprint of the file, without reading the weights) or built.
    const std::string dev = std::to_string(p->device) + "|";
    const int window = p->window_samples;
    const int hubert_frames = window >= 400 ? (window - 400) / 320 + 1 : 0;  // the rule of the HuBERT feature extractor
    const int T = std::min(window / 160, 2 * (hubert_frames + 1));
    if (hubert_frames < 1) throw std::runtime_error("pipeline: invalid window / block");
    bool reused_h = false, reused_r = false;
    {
      const std::string hkey = "hubert|" + file_fingerprint(p->hubert_path) + "|" + std::to_string(window) + "|gemm";
      b->hubert = stage_for(dev + hkey, b->gpu, &reused_h, [&] {
        trt::Engine::Source src;
        src.key = hkey;
        src.in_elems = {size_t(window)};
        src.out_elems = size_t(768) * size_t(T);
        src.build = [&](dml::Graph& g, trt::Options&) {
          auto part = dml::make_hubert_part(p->hubert_path, window, true);
          if (part->hubert_frames != hubert_frames || part->T != T) throw std::runtime_error("internal error (HuBERT frames)");
          g = std::move(part->g);
          g.output(part->phone);
        };
        return std::make_unique<trt::Engine>(cx, src, o, "hubert");
      });
      b->hubert->hubert_frames = hubert_frames;
    }
    dml::StageReuse reuse;
    reuse.hubert_frames = hubert_frames;
    reuse.rmvpe = p->rmvpe_path != nullptr;  // built below once the model is known to use F0
    b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, p->rmvpe_path ? p->rmvpe_path : "", po, b->gpu->pool, false, true, true, &reuse);
    dml::DmlSinglePipeline& sp = *b->sp;
    if (sp.T != T) throw std::runtime_error("internal error (frames)");
    if (po.speaker < 0 || po.speaker >= sp.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    const bool f0 = sp.has_f0;
    const bool conv16 = p->precision == RVCN_PRECISION_FP16;
    const bool astra = f0 && sp.astra;
    if (f0 && !astra) {
      const std::string rkey = "rmvpe|" + file_fingerprint(p->rmvpe_path) + "|" + std::to_string(sp.f0_samples) + "|" + (conv16 ? "fp16conv" : "fp32");
      b->rmvpe = stage_for(dev + rkey, b->gpu, &reused_r, [&] {
        trt::Engine::Source src;
        src.key = rkey;
        src.in_elems = {size_t(sp.Tm) * 128};
        src.out_elems = size_t(sp.Tm) * 360;
        src.build = [&](dml::Graph& g, trt::Options& ro) {
          auto part = dml::make_rmvpe_part(p->rmvpe_path, sp.f0_samples);
          g = std::move(part->g);
          g.output(part->sal);
          if (conv16) {  // the convolutional part in fp16, the GRU and what follows in fp32
            ro.half_node.assign(g.nodes.size(), 0);
            bool gru_seen = false;
            for (size_t i = 0; i < g.nodes.size(); ++i) {
              gru_seen = gru_seen || g.nodes[i].op == dml::Op::Gru;
              ro.half_node[i] = !gru_seen;
            }
          }
        };
        return std::make_unique<trt::Engine>(cx, src, o, "rmvpe");
      });
    }
    const bool rmvpe_conv16 = f0 && conv16;
    const bool flowdec16 = p->precision == RVCN_PRECISION_FP16;
    trt::Options oh = o, oc = o;  // HuBERT (fp32), synthesizer
    if (flowdec16) {
      oc.half_node.assign(sp.g_c.nodes.size(), 0);
      for (int i = sp.mark_synth_enc; i < int(sp.g_c.nodes.size()); ++i) oc.half_node[size_t(i)] = 1;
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
    out->set_index = t_set_index;
    const double t_eng0 = trt::wall_ms();
    trt::TrtSingle::Stages shared;
    shared.hubert = b->hubert->engine.get();
    if (b->rmvpe) shared.rmvpe = b->rmvpe->engine.get();
    // the synthesizer graph depends on the voice model file, the frames, the part that is computed and the speaker
    shared.synth_key = "synth|" + file_fingerprint(p->synth_path) + "|" + std::to_string(sp.T) + "|" + std::to_string(po.skip_head) + "|" +
                       std::to_string(po.speaker) + (flowdec16 ? "|flow+generator-fp16" : "|fp32");
    b->be = std::make_unique<trt::TrtSingle>(cx, sp, o, oh, oc, with_index, nullptr, shared);
    const double t_eng1 = trt::wall_ms();
    // first calls: kernels are compiled and the CUDA graph is captured here; then keep the kernel cache and start clean
    {
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(sp.out_samples));
      for (int i = 0; i < 3; ++i) sp.process_window(*b->be, win.data(), tmp.data());
      b->be->save_runtime_caches();
      for (Stage* st : {b->hubert.get(), b->rmvpe.get()})
        if (st && st->fresh) st->engine->save_runtime_cache();
      b->be->reset_state();
      sp.reseed();
    }
    std::vector<trt::Engine*> made;  // the engines created in this call
    for (Stage* st : {b->hubert.get(), b->rmvpe.get()})
      if (st && st->fresh) made.push_back(st->engine.get());
    for (trt::Engine* e : {b->be->ea.get(), b->be->ec.get()})
      if (e) made.push_back(e);
    bool compiled = false, plan_rebuilt = false;  // was any plan built in this call?
    for (trt::Engine* e : made) {
      compiled = compiled || !e->plan_cached;
      plan_rebuilt = plan_rebuilt || e->plan_rebuilt;
    }
    if (std::getenv("RVCN_BUILD_TRACE")) {
      std::fprintf(stderr, "[rvcn build] tensorrt total %.0f ms | weights+graph (pipeline): hubert %.0f rmvpe %.0f synth %.0f | index load %.0f | f0 + synth engines %.0f | warm-up (3 runs) + cache save %.0f | reused:%s%s\n",
                   trt::wall_ms() - t0, sp.build_ms[0], sp.build_ms[1], sp.build_ms[2], with_index ? out->index_load_ms : 0.0, t_eng1 - t_eng0,
                   trt::wall_ms() - t_eng1, reused_h ? " hubert" : "", reused_r ? " rmvpe" : "");
      for (trt::Engine* e : made)
        std::fprintf(stderr, "[rvcn build]   engine %-9s plan=%s graph %.0f network %.0f build %.0f deserialize %.0f context %.0f other(key, plan file) %.0f ms | plan %.0f MiB\n", e->name.c_str(),
                     e->plan_cached ? "cached" : "built", e->graph_ms, e->net_ms, e->build_ms, e->load_ms, e->ctx_ms,
                     e->total_ms - e->graph_ms - e->net_ms - e->build_ms - e->load_ms - e->ctx_ms, double(e->plan_bytes) / 1048576.0);
    }
    for (Stage* st : {b->hubert.get(), b->rmvpe.get()})
      if (st) st->fresh = false;
    sp.release_graph();
    out->sample_rate = sp.sr;
    out->out_samples = sp.out_samples;
    out->frames = sp.T;
    out->has_f0 = f0 ? 1 : 0;
    out->n_speakers = sp.n_speakers;
    out->samples_per_frame = sp.sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = trt::wall_ms() - t0;
    std::snprintf(out->description, sizeof out->description,
                  "tensorrt %s%s cuda-graph tf32=off hubert=fp32 %s textencoder=fp32 flow+generator=%s reused=%s plan=%s",
                  astra ? "3-graphs" : f0 ? "4-graphs" : "2-graphs", with_index ? "+cpu-index" : "",
                  !f0 ? "rmvpe=-" : astra ? "astraf0=fp32(cpu)" : rmvpe_conv16 ? "rmvpe=fp16(conv)+fp32(gru)" : "rmvpe=fp32",
                  flowdec16 ? "fp16" : "fp32", reused_h && reused_r ? "hubert+rmvpe" : reused_h ? "hubert" : reused_r ? "rmvpe" : "none",
                  plan_rebuilt ? "rebuilt" : compiled ? "built" : "cached");
    out->process_window = t_process;
    out->reset = t_reset;
    out->set_pitch = t_set_pitch;
    out->set_speaker = t_set_speaker;
    out->destroy = t_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}

}  // extern "C"
