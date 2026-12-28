// rvc-native: ROCm executor of the pipeline graphs (DmlSinglePipeline) in their staged form: four engines chained on the
// GPU (HuBERT | RMVPE | F0 processing | synthesizer; two for models without F0).  The HuBERT and RMVPE engines belong to
// the caller: they hold no state and nothing of the voice model, so several pipelines can use the same ones as long as
// their calls do not overlap.  Used by the C API backend (src/rvcn_rocm_plugin.cpp).  Clean-room.
#pragma once
#include <memory>
#include "../dml/pipeline_dml.hpp"
#include "rocm_backend.hpp"

namespace rvcn::rocm {

struct RocmSingle : dml::SingleBackend {
  using P = dml::DmlSinglePipeline;
  Context& cx;
  P& p;
  Engine *eh, *er;                 // HuBERT; RMVPE (null: a model without F0, or AstraF0)
  std::unique_ptr<Engine> ea, ec;  // F0 processing (null: a model without F0); synthesizer
  // The phone tensor goes HuBERT -> host -> P::edit_phone (index search) -> synthesizer instead of staying on the GPU.
  const bool index_roundtrip;

  RocmSingle(Context& c, P& pl, bool index_rt, Engine* hubert, Engine* rmvpe)
      : cx(c), p(pl), eh(hubert), er(rmvpe), index_roundtrip(index_rt) {
    if (!pl.split || !pl.staged || !hubert || (pl.has_f0 && !pl.astra && !rmvpe)) throw std::runtime_error("rocm: the staged form is required");
    if (pl.has_f0) {
      ea = std::make_unique<Engine>(c, pl.g, "f0");
      if (er) ea->bind_input(pl.a_sal, er->out_dev());
    }
    ec = std::make_unique<Engine>(c, pl.g_c, "synth");
    if (!index_rt) ec->bind_input(pl.c_phone, eh->out_dev());
    if (ea) {
      ec->bind_input(pl.c_pemb, ea->out_dev());
      ec->bind_input(pl.c_har, static_cast<float*>(ea->out_dev()) + pl.a_har);
    }
  }
  Engine& eng(int graph) { return graph == 0 ? *ea : graph == 1 ? *eh : graph == 2 ? *ec : *er; }
  void run(const float* const* in, float* out) override {
    cx.use();
    for (int u = 0; u < P::U_COUNT; ++u)
      if (p.slot[u].graph >= 0 && u != P::U_STATE) eng(p.slot[u].graph).upload(p.slot[u].index, in[u]);
    const int st = p.slot[P::U_STATE].graph >= 0 ? p.slot[P::U_STATE].index : -1;
    eh->enqueue();
    if (index_roundtrip || p.off_phone >= 0) eh->download();
    if (ea) {
      if (er) er->enqueue();
      ea->enqueue();
      ea->download(size_t(p.a_tail), size_t(2 * p.T + p.f0_frames));
    }
    if (index_roundtrip) {
      cx.sync();
      p.edit_phone(eh->out_host(), ea ? ea->out_host() + p.a_tail : nullptr);
      ec->upload(p.c_phone, eh->out_host());
    }
    ec->enqueue();
    ec->download();
    if (st >= 0) ea->feedback(st, size_t(p.a_tail), size_t(2 * p.T));
    cx.sync();
    std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
    if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
    if (p.off_phone >= 0) std::memcpy(out + p.off_phone, eh->out_host(), eh->out_elems * 4);
  }
  void reset_state() override {
    p.reset_history();
    cx.use();
    if (ea && p.slot[P::U_STATE].graph >= 0) ea->zero_input(p.slot[P::U_STATE].index);
    cx.sync();
  }
};

}  // namespace rvcn::rocm
