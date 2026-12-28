// rvc-native: checks the HuBERT / RMVPE graphs (hubert_dml.hpp, rmvpe_dml.hpp) and the graph pipeline
// (pipeline_dml.hpp) against the CPU engine without a GPU: the graphs are evaluated by the naive CPU
// interpreter (ref_exec.hpp).  Runs on Linux.  Slow (seconds per call).
//   rvcn_graph_check2 --synth X.pth --hubert hubert_base.pt --rmvpe rmvpe.pt --wav in.wav
//       (--rmvpe also takes an AstraF0 file)  [--window 8640 --block 1280 --skip-head 40 --f0 rolling|full] [--calls 3] [--offset S] [--pitch st]
// Validates graph construction and the pipeline glue; a backend's own operators are covered by its
// operator check on the GPU (rvcn_trt_optest, rvcn_metal_optest).
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include "audio_in.hpp"
#include "rvcn/dml/pipeline_dml.hpp"
#include "rvcn/dml/ref_exec.hpp"

using namespace rvcn;
using namespace rvcn_tools;

struct RefBackend : dml::StageBackend {
  dml::DmlPipeline& p;
  dml::RefExec eh, er, es;
  explicit RefBackend(dml::DmlPipeline& pl) : p(pl), eh(pl.g_hubert), er(pl.g_rmvpe), es(pl.g_synth) {}
  void run_f0(const float* mel, float* sal) override {
    const std::vector<float>& o = er.run({mel});
    std::memcpy(sal, o.data(), o.size() * 4);
  }
  void run_hubert_synth(const float* wave, const float* const* in, float* audio, float* phone) override {
    const std::vector<float>& ph = eh.run({wave});
    if (phone) std::memcpy(phone, ph.data(), ph.size() * 4);
    std::vector<const float*> ins;
    for (size_t i = 0; i < p.sg->in_kinds.size(); ++i) ins.push_back(in[i] ? in[i] : ph.data());
    const std::vector<float>& o = es.run(ins);
    std::memcpy(audio, o.data(), o.size() * 4);
  }
};

// single-graph pipeline evaluated by the interpreter; the state feedback is done here
struct RefSingle : dml::SingleBackend {
  dml::DmlSinglePipeline& p;
  dml::RefExec ex, eh, ec;
  std::vector<float> state;
  explicit RefSingle(dml::DmlSinglePipeline& pl) : p(pl), ex(pl.g), eh(pl.g_h), ec(pl.g_c), state(size_t(2 * pl.T), 0.f) {}
  std::vector<const float*> gather(int graph, const float* const* in, size_t n) {
    std::vector<const float*> v(n, nullptr);
    for (int u = 0; u < p.n_inputs; ++u)
      if (p.slot[u].graph == graph) v[size_t(p.slot[u].index)] = u == p.U_STATE ? state.data() : in[u];
    return v;
  }
  void run(const float* const* in, float* out) override {
    using P = dml::DmlSinglePipeline;
    size_t na = 0;
    for (int u = 0; u < p.n_inputs; ++u) na += p.slot[u].graph == 0;
    const std::vector<float>& o = ex.run(gather(0, in, na));
    if (!p.split) {
      if (o.size() != size_t(p.out_total)) throw std::runtime_error("single: output size mismatch");
      std::memcpy(out, o.data(), o.size() * 4);
    } else {
      const std::vector<float>& ph = eh.run(gather(1, in, 1));
      std::vector<const float*> ci = gather(2, in, p.g_c.runtime_inputs());  // 4, or 5 with the AdaIN noise of a RefineGAN model
      ci[size_t(p.c_phone)] = ph.data();
      ci[size_t(p.c_pemb)] = o.data();
      ci[size_t(p.c_har)] = o.data() + p.a_har;
      const std::vector<float>& au = ec.run(ci);
      std::memcpy(out, au.data(), au.size() * 4);
      std::memcpy(out + p.out_samples, o.data() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
      if (p.off_phone >= 0) std::memcpy(out + p.off_phone, ph.data(), ph.size() * 4);
    }
    if (p.slot[P::U_STATE].graph >= 0) std::memcpy(state.data(), out + p.off_pitchf, state.size() * 4);
  }
  void reset_state() override { std::fill(state.begin(), state.end(), 0.f); }
};

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) return 2;
    k = k.substr(2);
    if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  auto geti = [&](const char* k, int d) { return a.count(k) ? std::atoi(a[k].c_str()) : d; };
  // --linear conv|gemm-hubert|gemm-all : fully connected layers / 1x1 convolutions as GEMM (see dml::Tune)
  dml::Tune::gemm_hubert = !a.count("linear") || a["linear"] != "conv";  // 既定は gemm-hubert
  dml::Tune::gemm_synth = a.count("linear") && a["linear"] == "gemm-all";
  if (!a.count("synth") || !a.count("hubert") || !a.count("wav")) {
    std::fprintf(stderr, "usage: rvcn_graph_check2 --synth X.pth --hubert hubert_base.pt [--rmvpe rmvpe.pt] --wav in.wav ...\n"
                         "  (--rmvpe is needed for models with F0)  [--window-ms W --block-ms B --skip-head-ms S]\n");
    return 2;
  }
  try {
    ThreadPool pool(1);
    PipelineOptions po;
    po.window_samples = geti("window", 8640);
    po.block_samples = geti("block", 1280);
    po.skip_head = geti("skip-head", 40);
    if (a.count("window-ms")) po.window_samples = geti("window-ms", 540) * 16;
    if (a.count("block-ms")) po.block_samples = geti("block-ms", 80) * 16;
    if (a.count("skip-head-ms")) po.skip_head = geti("skip-head-ms", 400) / 10;
    const std::string rmvpe_path = a.count("rmvpe") ? a["rmvpe"] : std::string();
    po.f0_mode = a.count("f0") && a["f0"] == "full" ? F0Mode::Full : F0Mode::Rolling;
    po.pitch = a.count("pitch") ? std::atof(a["pitch"].c_str()) : 0.0;
    const int calls = geti("calls", 3);
    const size_t off = size_t(geti("offset", 16000)), blk = size_t(po.block_samples), win_n = size_t(po.window_samples);
    const std::vector<float> wav = read_audio(a["wav"]);
    if (off + blk * size_t(calls) > wav.size()) throw std::runtime_error("wav too short");

    Pipeline cpu(a["synth"], a["hubert"], rmvpe_path, po, pool);
    const bool has_f0 = cpu.has_f0;
    const bool split = a.count("split") > 0, single = a.count("single") > 0 || split;
    std::unique_ptr<dml::DmlSinglePipeline> spl;
    std::unique_ptr<RefSingle> sbe;
    if (single) {
      spl = std::make_unique<dml::DmlSinglePipeline>(a["synth"], a["hubert"], rmvpe_path, po, pool, true, split);
      sbe = std::make_unique<RefSingle>(*spl);
      std::printf("# %s: nodes=%zu (+%zu +%zu) out_total=%d\n", split ? "three chained graphs (f0 on GPU)" : "single graph",
                  spl->g.nodes.size(), spl->g_h.nodes.size(), spl->g_c.nodes.size(), spl->out_total);
    }
    dml::DmlPipeline gp(a["synth"], a["hubert"], rmvpe_path, po, pool);
    std::printf("# sr=%d model_f0=%d upsample=%d,%d,%d,%d samples_per_frame=%d\n", cpu.sr, int(has_f0), cpu.synth().up_rates[0],
                cpu.synth().up_rates[1], cpu.synth().up_rates[2], cpu.synth().up_rates[3], cpu.samples_per_frame);
    std::printf("# window=%d block=%d skip_head=%d f0=%s pitch=%.1f | T=%d hubert_frames=%d f0_samples=%d f0_frames=%d Tm=%d out=%d\n",
                po.window_samples, po.block_samples, po.skip_head, po.f0_mode == F0Mode::Full ? "full" : "rolling", po.pitch,
                gp.T, gp.hubert_frames, gp.f0_samples, gp.f0_frames, gp.Tm, gp.out_samples);
    std::printf("# graphs: hubert nodes=%zu const=%.1f MiB | rmvpe nodes=%zu const=%.1f MiB | synth nodes=%zu const=%.1f MiB\n",
                gp.g_hubert.nodes.size(), double(gp.g_hubert.cdata.size()) / 262144.0, gp.g_rmvpe.nodes.size(),
                double(gp.g_rmvpe.cdata.size()) / 262144.0, gp.g_synth.nodes.size(), double(gp.g_synth.cdata.size()) / 262144.0);
    if (cpu.T != gp.T || cpu.out_samples != gp.out_samples || cpu.f0_frames != gp.f0_frames || gp.has_f0 != has_f0 ||
        (single && (spl->has_f0 != has_f0 || spl->out_samples != cpu.out_samples)))
      throw std::runtime_error("geometry mismatch between the CPU and the graph pipeline");
    RefBackend be(gp);
    const int T = gp.T, N = gp.out_samples;
    std::vector<float> win(win_n, 0.f), o1(static_cast<size_t>(N)), o2(static_cast<size_t>(N)), rnd(cpu.rnd_floats() + 8),
        noise(cpu.noise_floats() + 8), phone(size_t(T) * 768), pref(size_t(T) * 768);
    std::vector<double> f0c(static_cast<size_t>(gp.f0_frames));
    std::unique_ptr<AstraTrack> ref_astra;
    if (cpu.astra) ref_astra = std::make_unique<AstraTrack>(rmvpe_path, po, T, pool);
    NormalRng rng;
    rng.seed(42);
    Snr s_all, s_ph_all;
    F0Cmp fc;
    long coarse_mis = 0, coarse_n = 0;
    double pf_max = 0;
    for (int c = 0; c < calls; ++c) {
      std::memmove(win.data(), win.data() + blk, sizeof(float) * (win_n - blk));
      std::memcpy(win.data() + (win_n - blk), wav.data() + off + blk * size_t(c), sizeof(float) * blk);
      rng.fill(rnd.data(), cpu.rnd_floats());
      rng.fill(noise.data(), cpu.noise_floats());
      cpu.process_window(win.data(), o1.data(), rnd.data(), noise.data());
      if (single) {
        spl->process_window(*sbe, win.data(), o2.data(), rnd.data(), noise.data());
        std::memcpy(phone.data(), spl->last_phone(), phone.size() * 4);
        for (int t = 0; t < gp.f0_frames; ++t) gp.f0_raw[size_t(t)] = double(spl->last_f0_raw()[t]);
      } else {
        gp.process_window(be, win.data(), o2.data(), rnd.data(), noise.data(), phone.data());
      }
      // stage references
      const float* h = cpu.hubert().output();
      for (int t = 0; t < T; ++t) {
        const int s = std::min(t / 2, cpu.hubert_frames - 1);
        for (int ch = 0; ch < 768; ++ch) pref[size_t(ch) * T + t] = h[size_t(s) * 768 + ch];
      }
      if (ref_astra) ref_astra->infer(win.data(), f0c.data());
      else if (has_f0) cpu.rmvpe().infer(win.data() + (win_n - size_t(gp.f0_samples)), f0c.data());  // raw CPU estimate, same input
      Snr s, sp;
      s.add(o1.data(), o2.data(), size_t(N));
      s_all.add(o1.data(), o2.data(), size_t(N));
      sp.add(pref.data(), phone.data(), phone.size());
      s_ph_all.add(pref.data(), phone.data(), phone.size());
      F0Cmp f1;
      f1.add(f0c.data(), gp.f0_raw.data(), gp.f0_frames);
      fc.add(f0c.data(), gp.f0_raw.data(), gp.f0_frames);
      int cm = 0;
      for (int t = 0; has_f0 && t < T; ++t) {
        const int cp = single ? int(spl->last_coarse()[t]) : gp.last_pitch()[t];
        const float pfv = single ? spl->last_pitchf()[t] : gp.last_pitchf()[t];
        cm += cpu.last_pitch()[t] != cp;
        pf_max = std::max(pf_max, double(std::fabs(cpu.last_pitchf()[t] - pfv)));
      }
      coarse_mis += cm;
      coarse_n += T;
      std::printf("call %2d: hubert SNR %7.2f dB | f0 frames %d voiced %ld uv_mismatch %ld max %.4f cent | coarse mismatch %d/%d | "
                  "wave SNR %7.2f dB (max abs err %.2e)\n",
                  c, sp.db(), gp.f0_frames, f1.voiced, f1.uv_mismatch, f1.cent_max, cm, T, s.db(), s.mx);
      std::fflush(stdout);
    }
    std::printf("TOTAL calls=%d hubert_snr=%.2f dB f0_voiced=%ld uv_mismatch=%ld cent_mean=%.5f cent_max=%.5f coarse_mismatch=%ld/%ld "
                "pitchf_max_abs_diff=%.4g wave_snr=%.2f dB\n",
                calls, s_ph_all.db(), fc.voiced, fc.uv_mismatch, fc.voiced ? fc.cent_sum / double(fc.voiced) : 0.0, fc.cent_max,
                coarse_mis, coarse_n, pf_max, s_all.db());
    const bool ok = s_ph_all.db() > 60 && fc.uv_mismatch == 0 && s_all.db() > (single ? 30 : 60);
    std::printf(ok ? "OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
