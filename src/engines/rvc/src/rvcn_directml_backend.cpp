// rvc-native: DirectML window backend of the C API, compiled into the library on Windows (RVCN_WITH_DIRECTML).
// DirectML.dll is the one shipped with Windows, loaded at run time (LoadLibrary); nothing else is needed.
//
// Form: one graph for the whole pipeline,
// command list recorded once and replayed by every call, HuBERT linear layers as GEMM, fp32.
// Precision: this form compiles the whole graph in one precision, and whole-graph fp16 is not accurate enough
// (HuBERT / TextEncoder / RMVPE GRU), so RVCN_PRECISION_FP16 also runs fp32 here (said in the description).
// With a feature index (index_path): three graphs (RMVPE + F0 | HuBERT | synthesizer; two for models without F0), the
// HuBERT output is read back, searched on the CPU (include/rvcn/index.hpp) and uploaded to the synthesizer graph:
// two submissions per call, command lists recorded per call.
// The speaker embedding is a constant of the compiled graph: changing the speaker needs a new stream.
//
// Creating a stream: most of the CPU work does not depend on the voice model (reading hubert_base.pt / rmvpe.pt and
// turning them into graph nodes and constants).  The HuBERT and RMVPE parts of the graph (dml::HubertPart /
// RmvpePart) are therefore kept in memory by this library, one of each, keyed by the fingerprint of the file and the
// length, from the first DirectML stream until the process ends (several hundred MiB of main memory each).  The next
// stream with the same key copies them into its graph instead of reading the files again; the compiled graph, and so
// the output and the speed of the conversion, are the same as without the kept parts.
// Clean-room.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include "rvcn/backend_iface.h"
#include "rvcn/dml/dml_single.hpp"
#include "rvcn/file_id.hpp"
#include "rvcn/rvcn.h"

namespace {
using namespace rvcn;

struct DirectmlBackend {
  ThreadPool pool{1};
  std::unique_ptr<dml::Device> dev;
  std::unique_ptr<dml::DmlSinglePipeline> sp;
  std::unique_ptr<dml::Runner> runner, runner_h, runner_c;  // runner_h / runner_c: index form only
  std::unique_ptr<dml::DmlSingle> be;
  ~DirectmlBackend() {
    be.reset();  // users before what they refer to
    runner_c.reset();
    runner_h.reset();
    runner.reset();
    sp.reset();
    dev.reset();
  }
};

// The graph parts kept between streams (see the head of this file): the most recently used one of each.
struct PartCache {
  std::mutex m;
  std::string hubert_key, rmvpe_key;
  std::shared_ptr<const dml::HubertPart> hubert;
  std::shared_ptr<const dml::RmvpePart> rmvpe;
};
PartCache g_parts;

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

int d_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<DirectmlBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->sp->process_window(*b->be, window, out);
    b->be->prepare();  // record-once: nothing to do after the first time
    times[0] = times[1] = times[2] = 0;  // one graph: no per-stage times
    times[3] = b->sp->index_mode ? b->sp->ms_index : 0;
    return int(RVCN_OK);
  });
}
int d_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<DirectmlBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->be->reset_state();
    return int(RVCN_OK);
  });
}
int d_set_pitch(void* self, float st) {
  static_cast<DirectmlBackend*>(self)->sp->opt.pitch = st;
  return RVCN_OK;
}
int d_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  if (sid == static_cast<DirectmlBackend*>(self)->sp->opt.speaker) return RVCN_OK;
  std::snprintf(err, errn, "directml backend: the speaker is part of the compiled graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int d_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<DirectmlBackend*>(self);
  b->sp->mixer.ratio = ratio;
  b->sp->mixer.protect = protect;
  return RVCN_OK;
}
void d_destroy(void* self) {
  try {
    delete static_cast<DirectmlBackend*>(self);
  } catch (...) {
  }
}
}  // namespace

extern "C" int rvcn_directml_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_directml_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const double t0 = dml::qpc_ms();
    dml::Tune::gemm_hubert = true;
    dml::Tune::gemm_synth = false;
    auto b = std::make_unique<DirectmlBackend>();
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    // device < 0: the first hardware adapter in DXGI order; otherwise that index among the hardware adapters
    b->dev = std::make_unique<dml::Device>(std::string(), p->device < 0 ? 0 : p->device);
    const double t_dev = dml::qpc_ms();
    const bool with_index = p->index_path && *p->index_path;
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);
    // graph parts that do not depend on the voice model: from the previous stream when file and length are the same
    const std::string hkey = file_fingerprint(p->hubert_path) + "|" + std::to_string(po.window_samples) + "|gemm";
    int f0_samples = po.window_samples;  // same rule as the pipeline
    if (po.f0_mode != F0Mode::Full) f0_samples = std::min(f0_samples, 5120 * ((po.block_samples + 800 - 1) / 5120 + 1) - 160);
    const std::string rkey = p->rmvpe_path && !AstraTrack::is_file(p->rmvpe_path) ? file_fingerprint(p->rmvpe_path) + "|" + std::to_string(f0_samples) : "";
    dml::GraphParts parts;
    {
      std::lock_guard<std::mutex> lock(g_parts.m);
      if (g_parts.hubert && g_parts.hubert_key == hkey) parts.hubert = g_parts.hubert;
      if (g_parts.rmvpe && !rkey.empty() && g_parts.rmvpe_key == rkey) parts.rmvpe = g_parts.rmvpe;
    }
    const bool kept_hubert = parts.hubert != nullptr, kept_rmvpe = parts.rmvpe != nullptr;
    double ms_hubert_part = 0;
    if (!parts.hubert) {
      const double t = dml::qpc_ms();
      parts.hubert = dml::make_hubert_part(p->hubert_path, po.window_samples, true);
      ms_hubert_part = dml::qpc_ms() - t;
      std::lock_guard<std::mutex> lock(g_parts.m);
      g_parts.hubert = parts.hubert;
      g_parts.hubert_key = hkey;
    }
    b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, p->rmvpe_path ? p->rmvpe_path : "", po, b->pool, false, with_index, false, nullptr, &parts);
    dml::DmlSinglePipeline& sp = *b->sp;
    if (auto made = sp.take_rmvpe_part()) {  // the pipeline had to build the RMVPE part (a model with F0): keep it
      std::lock_guard<std::mutex> lock(g_parts.m);
      g_parts.rmvpe = std::move(made);
      g_parts.rmvpe_key = rkey;
    }
    parts = dml::GraphParts();
    if (po.speaker < 0 || po.speaker >= sp.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    const double t_graph = dml::qpc_ms();
    double ms_emit[3] = {0, 0, 0};  // IR -> DirectML operators, per graph (g, g_h, g_c)
    double ms_emit_consts[3] = {0, 0, 0};
    if (!with_index || sp.has_f0) {
      const double t = dml::qpc_ms();
      dml::Emitted em(b->dev->dml, sp.g, false);
      ms_emit[0] = dml::qpc_ms() - t;
      ms_emit_consts[0] = em.ms_consts;
      b->runner = std::make_unique<dml::Runner>(*b->dev, em);
    }
    if (with_index) {
      {
        const double t = dml::qpc_ms();
        dml::Emitted em(b->dev->dml, sp.g_h, false);
        ms_emit[1] = dml::qpc_ms() - t;
      ms_emit_consts[1] = em.ms_consts;
        b->runner_h = std::make_unique<dml::Runner>(*b->dev, em);
      }
      {
        const double t = dml::qpc_ms();
        dml::Emitted em(b->dev->dml, sp.g_c, false);
        ms_emit[2] = dml::qpc_ms() - t;
      ms_emit_consts[2] = em.ms_consts;
        b->runner_c = std::make_unique<dml::Runner>(*b->dev, em);
      }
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
    out->set_index = d_set_index;
    const double t_run = dml::qpc_ms();
    sp.release_graph();
    b->be = std::make_unique<dml::DmlSingle>(*b->dev, b->runner.get(), b->runner_h.get(), b->runner_c.get(), sp, false, with_index);
    {  // first call the plain way, then (single graph only) record the command list once and replay it from now on
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(sp.out_samples));
      sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      if (!with_index) {
        b->be->prerecord = b->be->record_once = true;
        b->be->prepare();
      }
      for (int i = 0; i < 2; ++i) sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      sp.reseed();
    }
    if (std::getenv("RVCN_BUILD_TRACE")) {
      std::fprintf(stderr, "[rvcn build] directml total %.0f ms | device %.0f | weights+graph: hubert %.0f (part built: %.0f) rmvpe %.0f synth %.0f | index load %.0f | runners %.0f | warm-up (3 runs) %.0f | kept parts used:%s%s\n",
                   dml::qpc_ms() - t0, t_dev - t0, sp.build_ms[0] + ms_hubert_part, ms_hubert_part, sp.build_ms[1], sp.build_ms[2], with_index ? out->index_load_ms : 0.0,
                   t_run - t_graph, dml::qpc_ms() - t_run, kept_hubert ? " hubert" : "", kept_rmvpe && sp.has_f0 ? " rmvpe" : "");
      {
        std::lock_guard<std::mutex> lock(g_parts.m);
        std::fprintf(stderr, "[rvcn build]   graph parts kept in memory: hubert %.0f MiB, rmvpe %.0f MiB\n", g_parts.hubert ? double(g_parts.hubert->bytes()) / 1048576.0 : 0.0,
                     g_parts.rmvpe ? double(g_parts.rmvpe->bytes()) / 1048576.0 : 0.0);
      }
      const char* names[3] = {with_index ? "rmvpe+f0" : "single", "hubert", "synth"};
      dml::Runner* rs[3] = {b->runner.get(), b->runner_h.get(), b->runner_c.get()};
      for (int i = 0; i < 3; ++i)
        if (rs[i])
          std::fprintf(stderr, "[rvcn build]   graph %-9s emit %.0f (constants %.0f, operators %.0f) compile %.0f init(upload constants) %.0f ms\n", names[i], ms_emit[i],
                       ms_emit_consts[i], ms_emit[i] - ms_emit_consts[i], rs[i]->ms_compile, rs[i]->ms_init);
    }
    out->sample_rate = sp.sr;
    out->out_samples = sp.out_samples;
    out->frames = sp.T;
    out->has_f0 = sp.has_f0 ? 1 : 0;
    out->n_speakers = sp.n_speakers;
    out->samples_per_frame = sp.sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = dml::qpc_ms() - t0;
    std::snprintf(out->description, sizeof out->description, "directml (%s) %s gemm-hubert fp32%s%s",
                  b->dev->adapter_name.c_str(), with_index ? (sp.has_f0 ? "3-graphs+cpu-index" : "2-graphs+cpu-index") : "single-graph record-once", sp.astra ? " astraf0=fp32(cpu)" : "", p->precision == RVCN_PRECISION_FP16 ? " (fp16 requested: not offered by this form, running fp32)" : "");
    out->process_window = d_process;
    out->reset = d_reset;
    out->set_pitch = d_set_pitch;
    out->set_speaker = d_set_speaker;
    out->destroy = d_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}
