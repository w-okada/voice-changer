// rvc-native: TensorRT executor of the single-graph pipeline (DmlSinglePipeline): one engine for everything, or the
// three chained engines of the split form.  Used by the C API backend (src/rvcn_trt_plugin.cpp).  Clean-room.
#pragma once
#include <memory>
#include "../dml/pipeline_dml.hpp"
#include "trt_backend.hpp"

namespace rvcn::trt {

// F0 processing on the GPU: one engine, or three chained engines, or the four of the staged form
// (RMVPE | F0 processing | HuBERT | synthesizer).  In the staged form the HuBERT and RMVPE engines may belong to
// someone else (Stages): they hold no state and nothing of the voice model, so several pipelines can use the same
// ones, as long as their calls do not overlap (the caller serialises them).
struct TrtStages {
  Engine* hubert = nullptr;  // non-null: use this engine instead of building g_h
  Engine* rmvpe = nullptr;   // non-null: use this engine instead of building g_r
  std::string synth_key;     // non-empty: cache key of the synthesizer plan (Engine: key instead of hashing the graph)
};
struct TrtSingle : dml::SingleBackend {
  using P = dml::DmlSinglePipeline;
  using Stages = TrtStages;
  Context& cx;
  P& p;
  std::unique_ptr<Engine> ea, ec;  // ea: g (everything, or RMVPE + F0, or F0 alone in the staged form)
  Engine *eh = nullptr, *er = nullptr;  // HuBERT; RMVPE (staged form)
  std::unique_ptr<Engine> own_h, own_r;  // set when this object built them
  bool sync_stages = false;
  double ms_a = 0, ms_h = 0, ms_c = 0, ms_enqueue = 0;
  // index_roundtrip: the phone tensor goes HuBERT engine -> host -> P::edit_phone (index search) -> synth engine
  // instead of staying on the GPU (split form only; set before the first run, decided at construction).
  const bool index_roundtrip;
  TrtSingle(Context& c, P& pl, const Options& oa, const Options& oh, const Options& oc, bool index_rt = false,
            const Options* o_rmvpe = nullptr, Stages shared = Stages())
      : cx(c), p(pl), index_roundtrip(index_rt) {
    if (index_rt && !pl.split) throw std::runtime_error("trt: the index needs the split form");
    if ((pl.reused_hubert && !shared.hubert) || (pl.reused_rmvpe && !shared.rmvpe)) throw std::runtime_error("trt: a reused stage is missing");
    const bool has_a = pl.has_f0 || !pl.split;  // split form of a model without F0: no first graph
    if (pl.staged && pl.has_f0 && !pl.astra) {
      if (shared.rmvpe) {
        er = shared.rmvpe;
      } else {
        own_r = std::make_unique<Engine>(c, pl.g_r, o_rmvpe ? *o_rmvpe : oa, "rmvpe");
        er = own_r.get();
      }
    }
    if (has_a) ea = std::make_unique<Engine>(c, pl.g, oa, pl.staged ? "f0" : pl.split ? "rmvpe+f0" : "single");
    if (er) ea->bind_input(pl.a_sal, er->out_dev());
    if (pl.split) {
      if (shared.hubert) {
        eh = shared.hubert;
      } else {
        own_h = std::make_unique<Engine>(c, pl.g_h, oh, "hubert");
        eh = own_h.get();
      }
      ec = shared.synth_key.empty() ? std::make_unique<Engine>(c, pl.g_c, oc, "synth") : std::make_unique<Engine>(c, pl.g_c, shared.synth_key, oc, "synth");
      if (!index_rt) ec->bind_input(pl.c_phone, eh->out_dev());
      if (ea) {
        ec->bind_input(pl.c_pemb, ea->out_dev());
        ec->bind_input(pl.c_har, static_cast<float*>(ea->out_dev()) + pl.a_har);
      }
    }
  }
  // the engine whose plan cache state describes this backend
  Engine& main_engine() { return ea ? *ea : *ec; }
  // the engines this object built (not the ones it was given)
  void save_runtime_caches() {
    for (Engine* e : {ea.get(), own_h.get(), ec.get(), own_r.get()})
      if (e) e->save_runtime_cache();
  }
  Engine& eng(int graph) { return graph == 0 ? *ea : graph == 1 ? *eh : graph == 2 ? *ec : *er; }
  void run(const float* const* in, float* out) override {
    const double t0 = wall_ms();
    for (int u = 0; u < P::U_COUNT; ++u)
      if (p.slot[u].graph >= 0 && u != P::U_STATE) eng(p.slot[u].graph).upload(p.slot[u].index, in[u]);
    const int st = p.slot[P::U_STATE].graph >= 0 ? p.slot[P::U_STATE].index : -1;
    if (!p.split) {
      ea->enqueue();
      ea->download();
      if (st >= 0) ea->feedback(st, size_t(p.off_pitchf), size_t(2 * p.T));
      ms_enqueue = wall_ms() - t0;
      cx.sync();
      std::memcpy(out, ea->out_host(), size_t(p.out_total) * 4);
      return;
    }
    if (index_roundtrip) {
      eh->enqueue();
      eh->download();
      if (er) er->enqueue();
      if (ea) {
        ea->enqueue();
        ea->download(size_t(p.a_tail), size_t(2 * p.T + p.f0_frames));
      }
      cx.sync();
      const double t1 = wall_ms();
      p.edit_phone(eh->out_host(), ea ? ea->out_host() + p.a_tail : nullptr);
      const double t2 = wall_ms();
      ec->upload(p.c_phone, eh->out_host());
      ec->enqueue();
      ec->download();
      if (st >= 0) ea->feedback(st, size_t(p.a_tail), size_t(2 * p.T));
      ms_enqueue = wall_ms() - t0;
      cx.sync();
      ms_h = t1 - t0;  // HuBERT + RMVPE / F0
      ms_a = t2 - t1;  // index search on the CPU
      ms_c = wall_ms() - t2;
      std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
      if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
      if (p.off_phone >= 0) std::memcpy(out + p.off_phone, eh->out_host(), eh->out_elems * 4);
      return;
    }
    double t1 = t0, t2 = t0;
    eh->enqueue();
    if (p.off_phone >= 0) eh->download();
    if (sync_stages) {
      cx.sync();
      t1 = wall_ms();
    }
    if (er) er->enqueue();
    if (ea) {
      ea->enqueue();
      ea->download(size_t(p.a_tail), size_t(2 * p.T + p.f0_frames));
    }
    if (sync_stages) {
      cx.sync();
      t2 = wall_ms();
    }
    ec->enqueue();
    ec->download();
    if (st >= 0) ea->feedback(st, size_t(p.a_tail), size_t(2 * p.T));
    ms_enqueue = wall_ms() - t0;
    cx.sync();
    const double t3 = wall_ms();
    ms_h = t1 - t0;
    ms_a = t2 - t1;
    ms_c = t3 - t2;
    std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
    if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
    if (p.off_phone >= 0) std::memcpy(out + p.off_phone, eh->out_host(), eh->out_elems * 4);
  }
  void reset_state() override {
    p.reset_history();
    if (ea && p.slot[P::U_STATE].graph >= 0) ea->zero_input(p.slot[P::U_STATE].index);
    cx.sync();
  }
};

}  // namespace rvcn::trt
