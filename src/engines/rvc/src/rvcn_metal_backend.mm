// rvc-native: Metal (MPSGraph) window backend of the C API, compiled into the library on macOS (RVCN_WITH_METAL).
//
// Form:
//   model with F0    : hybrid - HuBERT and the synthesizer on the GPU (HuBERT queued first, running while the CPU
//                      works), AstraF0 or RMVPE on the CPU (NEON engine, `threads` threads), F0 post-processing on the CPU
//   model without F0 : one graph for everything
// Precision: DEFAULT / FP32 = fp32.  FP16: with F0, HuBERT and the synthesizer in fp16 (RMVPE stays fp32 on the CPU);
// without F0, only Flow + generator in fp16 (HuBERT and the TextEncoder stay fp32: these models amplify input error).
// The speaker embedding is a constant of the compiled graph: changing the speaker needs a new stream.
// Clean-room.
#include <cstdio>
#include <cstring>
#include <memory>
#include "rvcn/backend_iface.h"
#include "rvcn/metal/metal_stream.hpp"
#include "rvcn/rvcn.h"

namespace {
using namespace rvcn;

struct MetalBackend {
  ThreadPool pool{1};
  std::unique_ptr<ThreadPool> f0_pool;          // AstraF0
  std::unique_ptr<metal::Context> cx;
  std::unique_ptr<dml::DmlPipeline> gp;         // with F0
  std::unique_ptr<dml::DmlSinglePipeline> sp;   // without F0
  std::unique_ptr<metal::MetalStage> sbe;
  std::unique_ptr<metal::MetalSingle> ube;
  int speaker = 0;
  ~MetalBackend() {
    sbe.reset();  // engines before the pipelines and the device they refer to
    ube.reset();
    gp.reset();
    sp.reset();
    cx.reset();
  }
  void run(const float* window, float* out) {
    if (sp) sp->process_window(*ube, window, out);
    else gp->process_window(*sbe, window, out);
  }
  void reset() {
    if (sp) ube->reset_state();
    else gp->reset();
  }
};

template <class F>
int guarded(int code, char* err, size_t errn, F&& f) noexcept {
  @autoreleasepool {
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
}

int m_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<MetalBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->run(window, out);
    times[0] = b->sbe ? b->sbe->ms_hubert : 0;  // hybrid: only the wait left after the CPU work
    times[1] = !b->sbe ? 0 : b->gp->astra ? b->gp->ms_cpu_f0 : b->sbe->ms_f0;
    times[2] = b->sbe ? b->sbe->ms_synth : 0;
    times[3] = b->sp ? b->sp->ms_index : b->gp->ms_index;
    return int(RVCN_OK);
  });
}
int m_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<MetalBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    b->reset();
    return int(RVCN_OK);
  });
}
int m_set_pitch(void* self, float st) {
  auto* b = static_cast<MetalBackend*>(self);
  (b->sp ? b->sp->opt : b->gp->opt).pitch = st;
  return RVCN_OK;
}
int m_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  if (sid == static_cast<MetalBackend*>(self)->speaker) return RVCN_OK;
  std::snprintf(err, errn, "metal backend: the speaker is part of the compiled graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int m_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<MetalBackend*>(self);
  IndexMixer& m = b->sp ? b->sp->mixer : b->gp->mixer;
  m.ratio = ratio;
  m.protect = protect;
  return RVCN_OK;
}
void m_destroy(void* self) {
  @autoreleasepool {
    try {
      delete static_cast<MetalBackend*>(self);
    } catch (...) {
    }
  }
}
}  // namespace

extern "C" int rvcn_metal_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_metal_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const double t0 = metal::wall_ms();
    rvcn_model_info mi;
    if (rvcn_probe_model(p->synth_path, &mi) != RVCN_OK) throw std::runtime_error(rvcn_last_error(nullptr));
    if (p->speaker < 0 || p->speaker >= mi.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    const bool f0 = mi.has_f0 != 0, half = p->precision == RVCN_PRECISION_FP16;
    const std::string rmvpe = p->rmvpe_path ? p->rmvpe_path : "";
    if (f0 && rmvpe.empty()) throw std::runtime_error("this model uses F0: rmvpe_path is required");
    dml::Tune::gemm_hubert = true;
    dml::Tune::gemm_synth = false;
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    metal::Options base;
    base.nhwc = true;              // faster than NCHW on Apple GPUs
    base.opt_level = half ? 0 : -1;  // fp16 at the default level is first offered to the Neural Engine compiler, which fails after seconds
    base.io = 1;
    auto b = std::make_unique<MetalBackend>();
    b->speaker = p->speaker;
    b->cx = std::make_unique<metal::Context>();
    const int f0_threads = p->threads > 0 ? p->threads : 4;
    int T = 0, N = 0, sr = 0;
    // Feature index: the search runs on the CPU between the HuBERT and the synthesizer graph.
    //   with F0   : the hybrid form already passes the phone tensor through host memory, so nothing else changes
    //   without F0: two graphs (HuBERT | synthesizer) instead of one
    const bool with_index = p->index_path && *p->index_path;
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);
    if (f0) {
      const int spin_us = p->spin_us < 0 ? 2000 : p->spin_us;
      if (AstraTrack::is_file(rmvpe)) b->f0_pool = std::make_unique<ThreadPool>(f0_threads, std::vector<int>{}, spin_us);
      b->gp = std::make_unique<dml::DmlPipeline>(p->synth_path, p->hubert_path, rmvpe, po, b->pool, b->f0_pool.get());
      metal::Options oh = base, os = base;
      oh.fp16 = os.fp16 = half;
      b->sbe = std::make_unique<metal::MetalStage>(*b->cx, *b->gp, oh, base, os, true, rmvpe, f0_threads, spin_us);
      T = b->gp->T, N = b->gp->out_samples, sr = b->gp->sr;
    } else {
      b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, rmvpe, po, b->pool, false, with_index);
      dml::DmlSinglePipeline& sp = *b->sp;
      metal::Options oa = base, oc = base;
      if (half && !with_index) {
        oa.half_node.assign(sp.g.nodes.size(), 0);
        for (int i = sp.mark_f0; i < sp.mark_synth; ++i) oa.half_node[size_t(i)] = i >= sp.mark_synth_enc;
      }
      if (half && with_index) {
        oc.half_node.assign(sp.g_c.nodes.size(), 0);
        for (int i = sp.mark_synth_enc; i < int(sp.g_c.nodes.size()); ++i) oc.half_node[size_t(i)] = 1;
      }
      b->ube = std::make_unique<metal::MetalSingle>(*b->cx, sp, oa, base, oc);
      T = sp.T, N = sp.out_samples, sr = sp.sr;
    }
    if (with_index) {
      out->index_loaded = 1;
      out->index_vectors = int64_t(index->ntotal);
      out->index_lists = int64_t(index->nlist);
      out->index_bytes = int64_t(index->memory_bytes());
      out->index_load_ms = index->load_ms;
      IndexMixer& m = b->sp ? b->sp->mixer : b->gp->mixer;
      if (b->sp) b->sp->set_index(std::move(index));
      else b->gp->set_index(std::move(index));
      m.ratio = p->index_ratio;
      m.protect = p->protect;
      out->index_queries = m.queries();
    }
    out->set_index = m_set_index;
    {  // first calls compile the kernels; then start clean
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(static_cast<size_t>(N));
      for (int i = 0; i < 3; ++i) b->run(win.data(), tmp.data());
      b->reset();
      if (b->sp) b->sp->reseed(), b->sp->release_graph();
      else b->gp->reseed(), b->gp->release_graphs();
    }
    out->sample_rate = sr;
    out->out_samples = N;
    out->frames = T;
    out->has_f0 = f0 ? 1 : 0;
    out->n_speakers = mi.n_speakers;
    out->samples_per_frame = sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = metal::wall_ms() - t0;
    if (f0)
      std::snprintf(out->description, sizeof out->description, "metal (%s) hybrid: hubert=%s(gpu) %s=fp32(cpu, %d threads) synth=%s(gpu)%s",
                    b->cx->name().c_str(), half ? "fp16" : "fp32", b->gp->astra ? "astraf0" : "rmvpe", f0_threads, half ? "fp16" : "fp32", with_index ? " index=cpu" : "");
    else
      std::snprintf(out->description, sizeof out->description, "metal (%s) %s: hubert=fp32 textencoder=fp32 flow+generator=%s",
                    b->cx->name().c_str(), with_index ? "2-graphs+cpu-index" : "single-graph", half ? "fp16" : "fp32");
    out->process_window = m_process;
    out->reset = m_reset;
    out->set_pitch = m_set_pitch;
    out->set_speaker = m_set_speaker;
    out->destroy = m_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}
