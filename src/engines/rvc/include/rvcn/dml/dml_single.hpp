// rvc-native: DirectML executor of the single-graph pipeline (DmlSinglePipeline): the whole pipeline as one DirectML
// graph, or three chained ones.  Used by the C API backend src/rvcn_directml_backend.cpp.
// Clean-room.
#pragma once
#include <cstring>
#include <vector>
// order matters: <windows.h> (pulled in by dml_backend.hpp) defines macros such as `rad2` that clash with the engine headers
#include "rvcn/dml/pipeline_dml.hpp"

#include "rvcn/dml/dml_backend.hpp"

namespace rvcn::dml {

// Non-split pipeline: one graph, one command list.  Split pipeline: three graphs (RMVPE+F0 | HuBERT | synth) recorded into
// three command lists that are submitted back to back (the GPU starts while the CPU still records the rest); the
// tensors between them are copied on the GPU, and there is one wait at the end.
struct DmlSingle : SingleBackend {
  using P = DmlSinglePipeline;
  Device& dv;
  Runner *ra, *rh, *rc;  // rh, rc: split only
  P& p;
  bool spin, want_tail = true;
  double ms_pack = 0, ms_gpu = 0, ms_read = 0, gpu_disp = 0;
  // index_rt: the phone tensor goes HuBERT graph -> read back -> P::edit_phone (index search on the CPU) -> upload to
  // the synth graph, instead of a copy on the GPU (split form only; two submissions and two waits per call, command
  // lists recorded per call).  `a` is null for the split form of a model without F0.
  const bool index_rt;
  DmlSingle(Device& d, Runner* a, Runner* h, Runner* c, P& pl, bool sp, bool index_roundtrip = false)
      : dv(d), ra(a), rh(h), rc(c), p(pl), spin(sp), index_rt(index_roundtrip) {
    if (index_rt && !p.split) throw std::runtime_error("dml: the index needs the split form");
    if (p.split && !ra && !index_rt)
      throw std::runtime_error("dml: the split form of a model without F0 (HuBERT | synth) is only implemented for the index round trip");
    if (ra && p.slot[P::U_STATE].graph >= 0)
      ra->set_feedback(size_t(p.slot[P::U_STATE].index), UINT(p.split ? p.a_tail : p.off_pitchf), UINT(2 * p.T));
    if (p.split) {
      if (!index_rt) rc->add_link(size_t(p.c_phone), rh, 0);
      if (ra) {
        rc->add_link(size_t(p.c_pemb), ra, 0);
        rc->add_link(size_t(p.c_har), ra, UINT(p.a_har));
      }
    }
  }
  // records the command lists of the next call ahead of time (they do not depend on the input data)
  // record_once: the lists are recorded a single time and replayed by every call
  bool prerecord = false, record_once = false, prepared_ = false;
  double ms_prep = 0;
  long n_record = 0;
  void prepare() {
    ms_prep = 0;
    if (!prerecord || prepared_) return;
    const double t0 = qpc_ms();
    if (record_once) {  // the replayed list must not contain the one-off state clear
      ra->record_state_reset();
      dv.submit_wait();
    }
    ++n_record;
    if (!p.split) {
      ra->record();
      dv.finish();
    } else {
      ra->record(nullptr, want_tail);
      dv.finish();
      rh->record(nullptr, p.off_phone >= 0);
      dv.finish();
      rc->record();
      dv.finish();
    }
    prepared_ = true;
    ms_prep = qpc_ms() - t0;
  }
  void run(const float* const* in, float* out) override {
    const double t0 = qpc_ms();
    Runner* rs[3] = {ra, rh, rc};
    for (int u = 0; u < p.n_inputs; ++u)
      if (in[u] && p.slot[u].graph >= 0) rs[p.slot[u].graph]->set_input(size_t(p.slot[u].index), in[u]);
    const double t1 = qpc_ms();
    if (index_rt) {
      if (ra) {
        ra->record(nullptr, true);
        dv.submit();
      }
      rh->record(nullptr, true);
      dv.submit_wait(spin);
      if (ra) ra->collect();
      rh->collect();
      phone_.resize(rh->out_elems());
      rh->get_output(phone_.data());
      if (ra) {
        tmp_.resize(ra->out_elems());
        ra->get_output(tmp_.data());
      }
      const double ta = qpc_ms();
      p.edit_phone(phone_.data(), ra ? tmp_.data() + p.a_tail : nullptr);
      const double tb = qpc_ms();
      rc->set_input(size_t(p.c_phone), phone_.data());
      rc->record();
      dv.submit_wait(spin);
      rc->collect();
      ms_gpu = (ta - t1) + (qpc_ms() - tb);
      rc->get_output(out);
      if (ra) std::memcpy(out + p.out_samples, tmp_.data() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
      if (p.off_phone >= 0) std::memcpy(out + p.off_phone, phone_.data(), phone_.size() * 4);
      gpu_disp = (ra ? ra->gpu_ms[1] : 0) + rh->gpu_ms[1] + rc->gpu_ms[1];
      ms_pack = t1 - t0;
      ms_read = qpc_ms() - t1 - ms_gpu - (tb - ta);
      return;
    }
    if (prepared_) {
      dv.wait(dv.execute_pending(record_once), spin);
      prepared_ = record_once;
      const double t2 = qpc_ms();
      ra->collect();
      if (p.split) {
        rh->collect();
        rc->collect();
      }
      ms_gpu = t2 - t1;
      read_out(out);
    } else if (!p.split) {
      ra->run(spin);  // one command list, one fence wait
      const double t2 = qpc_ms();
      ms_gpu = t2 - t1;
      read_out(out);
    } else {
      ra->record(nullptr, want_tail);
      dv.submit();
      rh->record(nullptr, p.off_phone >= 0);
      dv.submit();
      rc->record();
      dv.submit_wait(spin);  // the only wait
      const double t2 = qpc_ms();
      ra->collect();
      rh->collect();
      rc->collect();
      ms_gpu = t2 - t1;
      read_out(out);
    }
    ms_pack = t1 - t0;
    ms_read = qpc_ms() - t1 - ms_gpu;
  }
  void read_out(float* out) {
    if (!p.split) {
      ra->get_output(out);
      gpu_disp = ra->gpu_ms[1];
      return;
    }
    rc->get_output(out);
    if (want_tail) {
      tmp_.resize(ra->out_elems());
      ra->get_output(tmp_.data());
      std::memcpy(out + p.out_samples, tmp_.data() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
    }
    if (p.off_phone >= 0) rh->get_output(out + p.off_phone);
    gpu_disp = ra->gpu_ms[1] + rh->gpu_ms[1] + rc->gpu_ms[1];
  }
  void reset_state() override {
    if (!ra) return;
    p.mixer.reset_voicing();
    if (record_once && prepared_) {
      ra->record_state_reset();
      dv.submit_wait();
    } else {
      ra->reset_state();
    }
  }
  std::vector<float> tmp_, phone_;
};

}  // namespace rvcn::dml
