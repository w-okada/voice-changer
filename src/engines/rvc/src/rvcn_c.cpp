// rvc-native: C API implementation.  Every entry point catches all exceptions.
#include "rvcn/rvcn.h"
#include <new>
#include "rvcn/pipeline.hpp"

#include "rvcn_internal.hpp"

namespace {
thread_local char g_err[512] = "";
void set_err(const char* m) {
  std::snprintf(g_err, sizeof g_err, "%s", m ? m : "unknown error");
}
}  // namespace
void rvcn_internal_set_err(const char* m) { set_err(m); }
namespace {
template <class F>
int guard(int code, F&& f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    set_err("out of memory");
  } catch (const std::exception& e) {
    set_err(e.what());
  } catch (...) {
    set_err("unknown exception");
  }
  return code;
}
}  // namespace

struct rvcn_engine {
  std::unique_ptr<rvcn::ThreadPool> pool;
  std::unique_ptr<rvcn::Pipeline> pipe;
  rvcn_times times{};
};

extern "C" {

int rvcn_abi_version(void) { return RVCN_ABI_VERSION; }

void rvcn_config_init(rvcn_config* c) {
  if (!c) return;
  std::memset(c, 0, sizeof *c);
  c->struct_size = sizeof *c;
  c->window_samples = 8640;
  c->block_samples = 1280;
  c->skip_head_frames = 40;
  c->f0_mode = RVCN_F0_ROLLING;
  c->threads = 4;
  c->spin_us = -1;
  c->fp16_storage = RVCN_FP16_HUBERT | RVCN_FP16_RMVPE;
}

int rvcn_create(const rvcn_config* c, rvcn_engine** out) {
  if (out) *out = nullptr;
  if (!c || !out || c->struct_size != sizeof(rvcn_config) || !c->synth_path || !c->hubert_path ||
      c->threads < 1 || c->threads > 256 || c->n_cpus < 0 || (c->n_cpus > 0 && !c->cpus) ||
      (c->f0_mode != RVCN_F0_ROLLING && c->f0_mode != RVCN_F0_FULL)) {
    set_err("rvcn_create: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_LOAD, [&] {
    auto e = std::make_unique<rvcn_engine>();
    std::vector<int> cpus(c->cpus, c->cpus + c->n_cpus);
    e->pool = std::make_unique<rvcn::ThreadPool>(c->threads, cpus, c->spin_us < 0 ? 20000 : c->spin_us);
    rvcn::PipelineOptions o;
    o.window_samples = c->window_samples;
    o.block_samples = c->block_samples;
    o.skip_head = c->skip_head_frames;
    o.f0_mode = c->f0_mode == RVCN_F0_FULL ? rvcn::F0Mode::Full : rvcn::F0Mode::Rolling;
    o.speaker = c->speaker;
    o.pitch = c->pitch_semitones;
    o.half_hubert = (c->fp16_storage & RVCN_FP16_HUBERT) != 0;
    o.half_rmvpe = (c->fp16_storage & RVCN_FP16_RMVPE) != 0;
    o.half_synth = (c->fp16_storage & RVCN_FP16_SYNTH) != 0;
    if (c->seed) o.seed = c->seed;
    // rmvpe_path is opened only when the model has F0 (a missing path then fails with a file error)
    e->pipe = std::make_unique<rvcn::Pipeline>(c->synth_path, c->hubert_path, c->rmvpe_path ? c->rmvpe_path : "", o,
                                               *e->pool);
    *out = e.release();
    return int(RVCN_OK);
  });
}

void rvcn_destroy(rvcn_engine* e) {
  try {
    delete e;
  } catch (...) {
  }
}

int rvcn_get_info(const rvcn_engine* e, rvcn_info* i) {
  if (!e || !i) {
    set_err("rvcn_get_info: invalid argument");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    const rvcn::Pipeline& p = *e->pipe;
    i->sample_rate = p.sr;
    i->out_samples = p.out_samples;
    i->frames = p.T;
    i->hubert_frames = p.hubert_frames;
    i->f0_samples = p.f0_samples;
    i->n_speakers = e->pipe->synth().n_speakers;
    i->arena_bytes = p.arena_bytes();
    i->load_ms_hubert = p.load_ms[0];
    i->load_ms_rmvpe = p.load_ms[1];
    i->load_ms_synth = p.load_ms[2];
    i->has_f0 = p.has_f0 ? 1 : 0;
    i->samples_per_frame = p.samples_per_frame;
    return int(RVCN_OK);
  });
}

static int process(rvcn_engine* e, const float* in, float* out, int32_t cap, bool block) {
  if (!e || !in || !out || cap < e->pipe->out_samples) {
    set_err("rvcn_process: invalid argument or output buffer too small");
    return RVCN_ERR_ARG;
  }
  return guard(RVCN_ERR_RUNTIME, [&] {
    const double t0 = rvcn::now_ms();
    if (block) e->pipe->process_block(in, out);
    else e->pipe->process_window(in, out);
    e->times.hubert_ms = e->pipe->ms_hubert;
    e->times.f0_ms = e->pipe->ms_f0;
    e->times.synth_ms = e->pipe->ms_synth;
    e->times.total_ms = rvcn::now_ms() - t0;
    ++e->times.calls;
    return int(RVCN_OK);
  });
}
int rvcn_process_window(rvcn_engine* e, const float* w, float* out, int32_t cap) { return process(e, w, out, cap, false); }
int rvcn_process_block(rvcn_engine* e, const float* b, float* out, int32_t cap) { return process(e, b, out, cap, true); }

int rvcn_reset(rvcn_engine* e) {
  if (!e) return RVCN_ERR_ARG;
  return guard(RVCN_ERR_RUNTIME, [&] {
    e->pipe->reset();
    return int(RVCN_OK);
  });
}
int rvcn_set_pitch(rvcn_engine* e, float semitones) {
  if (!e || !(semitones >= -48.f && semitones <= 48.f)) {
    set_err("rvcn_set_pitch: invalid argument");
    return RVCN_ERR_ARG;
  }
  e->pipe->set_pitch(semitones);
  return RVCN_OK;
}
int rvcn_set_speaker(rvcn_engine* e, int32_t speaker) {
  if (!e) return RVCN_ERR_ARG;
  return guard(RVCN_ERR_ARG, [&] {
    e->pipe->set_speaker(speaker);
    return int(RVCN_OK);
  });
}
int rvcn_get_times(const rvcn_engine* e, rvcn_times* t) {
  if (!e || !t) return RVCN_ERR_ARG;
  *t = e->times;
  return RVCN_OK;
}
const char* rvcn_last_error(const rvcn_engine*) { return g_err; }

}  // extern "C"
