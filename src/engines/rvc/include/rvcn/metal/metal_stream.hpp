// rvc-native: the two ways the pipeline runs on Metal (used by the C API backend src/rvcn_metal_backend.mm).
// Objective-C++ only (includes mps_backend.hpp).
// Clean-room.
#pragma once
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "rvcn/dml/pipeline_dml.hpp"
#include "rvcn/metal/mps_backend.hpp"

namespace rvcn::metal {

// three graphs, F0 post-processing on the CPU.  cpu_f0: RMVPE itself also on the CPU (NEON engine) instead of the GPU.
struct MetalStage : dml::StageBackend {
  dml::DmlPipeline& p;
  Engine eh, es;
  std::unique_ptr<Engine> er;
  bool chain;
  std::vector<int> phone_inputs;
  std::unique_ptr<ThreadPool> f0_pool;
  std::unique_ptr<Rmvpe> cpu_rmvpe;
  const float* wave_ = nullptr;
  std::vector<double> f0_tmp;
  MetalStage(Context& c, dml::DmlPipeline& pl, const Options& oh, const Options& orm, const Options& os, bool ch,
             const std::string& rmvpe_path, int f0_cpu_threads, int spin_us)
      : p(pl), eh(c, pl.g_hubert, oh, "hubert"), es(c, pl.g_synth, os, "synth"), chain(ch) {
    if (!pl.has_f0 || pl.astra) {
      // model without F0, or AstraF0 (run by the pipeline): no RMVPE at all (neither GPU engine nor CPU fallback)
    } else if (f0_cpu_threads > 0) {
      f0_pool = std::make_unique<ThreadPool>(f0_cpu_threads, std::vector<int>{}, spin_us);
      pth::Checkpoint ck(rmvpe_path);
      RmvpeOptions ro;
      ro.samples = pl.f0_samples;
      cpu_rmvpe = std::make_unique<Rmvpe>(ck, ro, *f0_pool);
      f0_tmp.resize(size_t(cpu_rmvpe->frames));
    } else {
      er = std::make_unique<Engine>(c, pl.g_rmvpe, orm, "rmvpe");
    }
    for (size_t i = 0; i < p.sg->in_kinds.size(); ++i)
      if (p.sg->in_kinds[i] == dml::SynthGraph::IN_PHONE) phone_inputs.push_back(int(i));
  }
  void begin(const float* wave) override {
    wave_ = wave;
    if (!chain) return;
    eh.upload(0, wave);
    eh.run_async();
  }
  void run_f0(const float* mel, float* sal) override {
    const double t0 = wall_ms();
    if (cpu_rmvpe) {
      cpu_rmvpe->infer(wave_ + (p.opt.window_samples - p.f0_samples), f0_tmp.data());
      for (int t = 0; t < cpu_rmvpe->frames; ++t) std::memcpy(sal + size_t(t) * 360, cpu_rmvpe->salience(t), 360 * 4);
    } else {
      er->upload(0, mel);
      er->run();
      std::memcpy(sal, er->out_host(), er->out_elems * 4);
    }
    ms_f0 = wall_ms() - t0;
  }
  void run_hubert_synth(const float* wave, const float* const* in, float* audio, float* phone) override {
    const double t0 = wall_ms();
    if (chain) {
      eh.wait();
    } else {
      eh.upload(0, wave);
      eh.run();
    }
    const double t1 = wall_ms();
    for (size_t i = 0; i < p.sg->in_kinds.size(); ++i)
      if (in[i]) es.upload(int(i), in[i]);
    const float* ph = eh.out_host();
    if (p.mixer.active()) {  // index search on the CPU between the two graphs (the phone tensor passes through host memory anyway)
      phone_buf_.resize(eh.out_elems);
      std::memcpy(phone_buf_.data(), eh.out_host(), eh.out_elems * 4);
      p.edit_phone(phone_buf_.data());
      ph = phone_buf_.data();
    }
    for (int i : phone_inputs) es.upload(i, ph);
    es.run();
    if (phone) std::memcpy(phone, ph, eh.out_elems * 4);
    std::memcpy(audio, es.out_host(), es.out_elems * 4);
    ms_hubert = t1 - t0;  // chain: only the remaining wait
    ms_synth = wall_ms() - t1 - p.ms_index;
  }
  std::vector<float> phone_buf_;
};

// F0 processing on the GPU: one graph, or three graphs
struct MetalSingle : dml::SingleBackend {
  using P = dml::DmlSinglePipeline;
  P& p;
  std::unique_ptr<Engine> ea, eh, ec;  // ea: g (everything, or RMVPE + F0)
  bool overlap = false;
  double ms_a = 0, ms_h = 0, ms_c = 0, ms_run = 0, ms_read = 0;
  MetalSingle(Context& c, P& pl, const Options& oa, const Options& oh, const Options& oc) : p(pl) {
    // split form of a model without F0: two graphs (HuBERT | synthesizer), no first graph
    if (pl.has_f0 || !pl.split) ea = std::make_unique<Engine>(c, pl.g, oa, pl.split ? "rmvpe+f0" : "single");
    if (pl.split) {
      eh = std::make_unique<Engine>(c, pl.g_h, oh, "hubert");
      ec = std::make_unique<Engine>(c, pl.g_c, oc, "synth");
    }
  }
  Engine& eng(int graph) { return graph == 0 ? *ea : graph == 1 ? *eh : *ec; }
  void run(const float* const* in, float* out) override {
    const double t0 = wall_ms();
    for (int u = 0; u < P::U_COUNT; ++u)
      if (p.slot[u].graph >= 0 && u != P::U_STATE) eng(p.slot[u].graph).upload(p.slot[u].index, in[u]);
    const int st = p.slot[P::U_STATE].graph >= 0 ? p.slot[P::U_STATE].index : -1;
    if (!p.split) {
      ea->run();
      ms_run = ea->ms_run;
      ms_read = ea->ms_read;
      std::memcpy(out, ea->out_host(), size_t(p.out_total) * 4);
      // rolling F0: pitchf | coarse of this call is the state of the next one (unified memory: a plain copy)
      if (st >= 0) std::memcpy(ea->in_host(st), ea->out_host() + p.off_pitchf, sizeof(float) * size_t(2 * p.T));
      return;
    }
    double t1;
    if (!ea) {
      eh->run();
      t1 = wall_ms();
    } else if (overlap) {
      eh->run_async();
      ea->run();
      t1 = wall_ms();
      eh->wait();
    } else {
      eh->run();
      t1 = wall_ms();
      ea->run();
    }
    const double t2 = wall_ms();
    // hand the intermediate results to the synthesizer graph
    const float* ph = eh->out_host();
    if (p.index_mode && p.mixer.active()) {  // index search on the CPU in between
      phone_buf_.resize(eh->out_elems);
      std::memcpy(phone_buf_.data(), eh->out_host(), eh->out_elems * 4);
      p.edit_phone(phone_buf_.data(), ea ? ea->out_host() + p.a_tail : nullptr);
      ph = phone_buf_.data();
    } else {
      p.ms_index = 0;
    }
    ec->upload(p.c_phone, ph);
    if (ea) {
      ec->upload(p.c_pemb, ea->out_host());
      ec->upload(p.c_har, ea->out_host() + p.a_har);
    }
    if (st >= 0) std::memcpy(ea->in_host(st), ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T));
    ec->run();
    const double t3 = wall_ms();
    ms_h = overlap ? t2 - t1 : t1 - t0;  // overlap: the wait left after RMVPE+F0
    ms_a = overlap ? t1 - t0 : t2 - t1;
    ms_c = t3 - t2;
    std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
    if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
    if (p.off_phone >= 0) std::memcpy(out + p.off_phone, ph, eh->out_elems * 4);
  }
  void reset_state() override {
    p.reset_history();
    if (ea && p.slot[P::U_STATE].graph >= 0) ea->zero_input(p.slot[P::U_STATE].index);
  }
  std::vector<float> phone_buf_;
};

}  // namespace rvcn::metal
