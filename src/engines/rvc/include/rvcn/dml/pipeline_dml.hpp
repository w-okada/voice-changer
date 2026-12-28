// rvc-native: end-to-end pipeline whose three networks are dml::Graphs.
// Same semantics as pipeline.hpp (official RVC.infer of infer/rtrvc.py): the graphs replace the CPU
// networks, everything between them stays on the CPU:
//   mel spectrogram (Rmvpe::compute_mel) -> [RMVPE graph] -> F0 decode, interpolation, shift, coarse
//   quantisation, rolling caches -> pitch embedding lookup, sine source, random numbers
//   window -> [HuBERT graph, including "append last frame, repeat x2, cut to p_len"] -> [synth graph]
// Models without F0 (has_f0 == false): g_rmvpe stays empty, run_f0 is never called and the synth graph has no
// pitch-embedding / sine-source inputs.  The output rate (32 / 40 / 48 kHz) comes from the model.
// AstraF0 (rmvpe_path names such a file: `astra`) runs on the CPU (AstraTrack): there is no RMVPE graph, and what follows
// takes its estimate in Hz instead of the mel spectrogram or the salience.
// How the graphs are executed is left to a StageBackend (a GPU backend, or the CPU reference
// interpreter of tools/rvcn_graph_check2.cpp), so the pipeline logic is testable without a GPU.
#pragma once
#include <memory>
#include "../index.hpp"
#include "../pipeline.hpp"
#include "hubert_dml.hpp"
#include "rmvpe_dml.hpp"
#include "f0_dml.hpp"
#include "synth_dml.hpp"

namespace rvcn::dml {

// Decoder noise of one call for a pipeline (RefineGAN models; see Synth::noise_samples): either the caller's
// (verification: given in the CPU layout, the AdaIN part is re-ordered for the graph) or freshly drawn with the
// fast generator of the model.  Returns the buffer to use; its first Synth::rg_source_noise() values are the source
// noise, the rest the AdaIN noise in the layout of the graph.
inline const float* refine_noise(Synth& syn, const float* given, std::vector<float>& buf) {
  const size_t n = size_t(syn.noise_samples()), ns = size_t(syn.rg_source_noise());
  if (!given) {
    syn.fill_noise(buf.data(), n);
  } else {
    std::memcpy(buf.data(), given, ns * sizeof(float));
    syn.rg_noise_to_nchw(given + ns, buf.data() + ns);
  }
  return buf.data();
}

// Build-time switches (set before constructing a pipeline): write fully connected layers / 1x1 convolutions as GEMM.
//   gemm_hubert: HuBERT (post_extract_proj and the q/k/v/out/fc1/fc2 linears of the 12 layers)
//   gemm_synth : synthesizer (emb_phone linear and every eligible 1x1 convolution: attention q/k/v/o, proj, flow
//                pre/post/cond/res_skip, ...) and the pitch-embedding lookup of the F0 graph
struct Tune {
  // gemm_hubert: HuBERT の全結合 (73 個) を 1x1 Conv ではなく GEMM で組む。既定で有効 (HuBERT の GPU 時間が短くなる)。
  static inline bool gemm_hubert = true, gemm_synth = false;
  static inline int n_gemm_hubert = 0, n_gemm_synth = 0;  // layers converted in the last pipeline built
};

struct StageBackend {
  virtual ~StageBackend() = default;
  // called first in every call with the window (lets a backend queue HuBERT early)
  virtual void begin(const float* /*wave*/) {}
  // RMVPE graph: mel [Tm][128] -> salience [Tm][360].  Not called for models without F0 (g_rmvpe is empty then:
  // a backend must not compile it), nor with AstraF0.
  virtual void run_f0(const float* mel, float* salience) = 0;
  // HuBERT graph on `wave`, then the synth graph.  synth_in[i] is runtime input i of the synth graph (NCHW, fp32);
  // the entry of the phone input is null: it is the HuBERT graph's output.  phone ([768][T]) may be null.
  virtual void run_hubert_synth(const float* wave, const float* const* synth_in, float* audio, float* phone) = 0;
  double ms_hubert = 0, ms_f0 = 0, ms_synth = 0;  // filled by the backend (wall clock of its submissions)
};

class DmlPipeline {
 public:
  static constexpr int kCache = Pipeline::kCache;
  PipelineOptions opt;
  int T = 0, hubert_frames = 0, f0_samples = 0, f0_frames = 0, Tm = 0, sr = 0, out_samples = 0;
  bool astra = false;  // F0 by AstraF0 on the CPU (g_rmvpe empty, Tm = 0)
  bool has_f0 = true;  // false: model without F0 (g_rmvpe empty, f0_samples = f0_frames = Tm = 0)
  Graph g_hubert, g_rmvpe, g_synth;
  std::unique_ptr<SynthGraph> sg;
  double ms_cpu_f0 = 0, ms_cpu_synth = 0;  // CPU work of the last call (mel + decode + post; source + packing)
  double build_ms[3] = {};                 // checkpoint parse + CPU helper + graph, per stage
  // Index search (index.hpp).  A backend that hands the phone tensor from the HuBERT graph to the synth graph through
  // host memory calls edit_phone() on it in between when mixer.active(); nothing else changes.
  IndexMixer mixer;
  double ms_index = 0;  // last call
  void set_index(std::shared_ptr<FeatureIndex> ix) {
    mixer.index = std::move(ix);
    mixer.prepare(T, hubert_frames, opt.skip_head);
  }
  // phone: [768][T], the output of the HuBERT graph of this call (process_window has already updated the F0)
  void edit_phone(float* phone) {
    mixer.apply(phone, true, has_f0, *pool_);
    ms_index = mixer.ms_last;
  }

  DmlPipeline(const std::string& synth_path, const std::string& hubert_path, const std::string& rmvpe_path,
              const PipelineOptions& o, ThreadPool& pool, ThreadPool* f0_pool = nullptr)  // f0_pool: for AstraF0 (null: pool)
      : opt(o), pool_(&pool) {
    if (o.window_samples < 400 || o.block_samples < 160 || o.block_samples > o.window_samples)
      throw std::runtime_error("pipeline: invalid window / block");
    pth::Limits opaque;
    opaque.allow_opaque = true;
    double t0 = now_ms();
    {
      pth::Checkpoint ck(hubert_path, opaque);
      g_hubert.k1_gemm = Tune::gemm_hubert;
      HubertGraph hg(g_hubert, ck, o.window_samples);
      Tune::n_gemm_hubert = g_hubert.n_linear_gemm;
      hubert_frames = hg.T;
      T = o.window_samples / 160;
      if (T > 2 * (hubert_frames + 1)) T = 2 * (hubert_frames + 1);
      if (T > kCache) throw std::runtime_error("pipeline: window too long");
      if (o.skip_head < 0 || o.skip_head >= T) throw std::runtime_error("pipeline: invalid skip_head");
      g_hubert.output(HubertGraph::to_phone(g_hubert, hg.out, T));
    }
    double t1 = now_ms();
    build_ms[0] = t1 - t0;
    {
      pth::Checkpoint ck(synth_path);
      SynthOptions so;
      so.frames = T;
      so.skip_head = o.skip_head;
      so.speaker = o.speaker;
      synth_ = std::make_unique<Synth>(ck, so, pool);  // configuration and the sine source
      g_synth.k1_gemm = Tune::gemm_synth;
      sg = std::make_unique<SynthGraph>(g_synth, ck, *synth_, Part::All, o.speaker);
      Tune::n_gemm_synth = g_synth.n_linear_gemm;
    }
    double t2 = now_ms();
    build_ms[2] = t2 - t1;
    sr = synth_->sr;
    has_f0 = synth_->has_f0;
    out_samples = synth_->out_samples();
    if (has_f0) {
      if (rmvpe_path.empty()) throw std::runtime_error("this model uses F0: an AstraF0 or RMVPE model (astraf0.pt / rmvpe.pt) is required");
      astra = AstraTrack::is_file(rmvpe_path);
      if (o.f0_mode == F0Mode::Rolling) {
        const int need = o.block_samples + 800;
        f0_samples = 5120 * ((need - 1) / 5120 + 1) - 160;
        if (f0_samples > o.window_samples) f0_samples = o.window_samples;
      } else {
        f0_samples = o.window_samples;
      }
      if (astra) {
        astra_ = std::make_unique<AstraTrack>(rmvpe_path, o, T, f0_pool ? *f0_pool : pool);
        f0_samples = astra_->samples;
        f0_frames = astra_->frames;
        f0_new_ = astra_->fresh;
      } else {
        pth::Checkpoint ck(rmvpe_path);
        RmvpeOptions ro;
        ro.samples = f0_samples;
        rmvpe_ = std::make_unique<Rmvpe>(ck, ro, pool);  // used for the mel spectrogram only
        f0_frames = rmvpe_->frames;
        f0_new_ = f0_frames - 4;
        Tm = rmvpe_->Tm;
        RmvpeGraph rg(g_rmvpe, ck, Tm);
        g_rmvpe.output(rg.out);
      }
      if (o.f0_mode == F0Mode::Rolling && (f0_new_ < 1 || f0_new_ > kCache))
        throw std::runtime_error("pipeline: invalid rolling F0 geometry");
      if (o.f0_mode == F0Mode::Full && f0_frames < T) throw std::runtime_error("pipeline: F0 shorter than window");
      build_ms[1] = now_ms() - t2;
    }
    size_t r = 0;
    for (const auto& in : g_synth.inputs) {
      if (in.owned || in.fixed) continue;
      stage_.emplace_back(sg->in_kinds[r] == SynthGraph::IN_PHONE ? 0 : in.n());
      ++r;
    }
    ptrs_.resize(stage_.size());
    for (size_t i = 0; i < stage_.size(); ++i) ptrs_[i] = stage_[i].empty() ? nullptr : stage_[i].data();
    sal_.resize(size_t(Tm) * 360);
    f0_.resize(size_t(f0_frames));
    f0_raw.resize(size_t(f0_frames));
    cache_pitch_.assign(kCache, 0);
    cache_pitchf_.assign(kCache, 0.f);
    pitch_.resize(size_t(f0_frames + T));
    pitchf_.resize(size_t(f0_frames + T));
    rnd_.resize(rnd_floats() + 8);
    noise_.resize(noise_floats() + 8);
    last_pitch_ = pitch_.data();
    last_pitchf_ = pitchf_.data();
    rng_.seed(o.seed);
  }

  size_t rnd_floats() const { return size_t(synth_->rnd_frames()) * size_t(synth_->inter); }
  size_t noise_floats() const { return size_t(synth_->noise_samples()); }
  const int32_t* last_pitch() const { return last_pitch_; }
  const float* last_pitchf() const { return last_pitchf_; }
  std::vector<double> f0_raw;  // RMVPE estimate of the last call before post-processing (0 = unvoiced)
  Rmvpe& rmvpe_cpu() { return *rmvpe_; }  // only when has_f0 and not astra
  // drops the graph descriptions (weights) once a backend has consumed them
  void release_graphs() {
    for (Graph* g : {&g_hubert, &g_rmvpe, &g_synth}) {
      std::vector<float>().swap(g->cdata);
      std::vector<Node>().swap(g->nodes);
    }
  }
  void reseed() { rng_.seed(opt.seed); }  // restart the noise sequence (after warm-up calls)
  void reset() {
    if (astra_) astra_->reset();
    std::fill(cache_pitch_.begin(), cache_pitch_.end(), 0);
    std::fill(cache_pitchf_.begin(), cache_pitchf_.end(), 0.f);
    mixer.reset_voicing();
  }

  // window: window_samples floats; out: out_samples floats; rnd / noise: optional external noise (verification);
  // phone: optional [768][T] copy of the HuBERT stage output.
  void process_window(StageBackend& be, const float* window, float* out, const float* rnd = nullptr,
                      const float* noise = nullptr, float* phone = nullptr) {
    double t0 = now_ms();
    if (rmvpe_) rmvpe_->compute_mel(window + (opt.window_samples - f0_samples));
    be.begin(window);
    double t1 = now_ms();
    if (rmvpe_) be.run_f0(rmvpe_->mel(), sal_.data());
    double t2 = now_ms();
    if (astra_) {
      astra_->infer(window, f0_.data());
      std::copy(f0_.begin(), f0_.end(), f0_raw.begin());
    }
    for (int t = 0; rmvpe_ && t < f0_frames; ++t) f0_raw[size_t(t)] = f0_[size_t(t)] = Rmvpe::decode(&sal_[size_t(t) * 360]);
    // every call, also while the index is switched off (ratio 0): the history has to follow the F0 cache
    if (has_f0 && mixer.index) mixer.set_voicing(f0_raw.data(), f0_frames, opt.f0_mode == F0Mode::Rolling ? opt.block_samples / 160 : 0, f0_new_);
    if (has_f0) Pipeline::post_f0(f0_.data(), f0_frames, opt.pitch, pitch_.data(), pitchf_.data());
    if (!has_f0) {
    } else if (opt.f0_mode == F0Mode::Rolling) {
      const int shift = opt.block_samples / 160;
      std::memmove(cache_pitch_.data(), cache_pitch_.data() + shift, sizeof(int32_t) * size_t(kCache - shift));
      std::memmove(cache_pitchf_.data(), cache_pitchf_.data() + shift, sizeof(float) * size_t(kCache - shift));
      const int n = f0_new_, from = f0_frames - 1 - n;
      std::memcpy(cache_pitch_.data() + (kCache - n), pitch_.data() + from, sizeof(int32_t) * size_t(n));
      std::memcpy(cache_pitchf_.data() + (kCache - n), pitchf_.data() + from, sizeof(float) * size_t(n));
      last_pitch_ = cache_pitch_.data() + (kCache - T);
      last_pitchf_ = cache_pitchf_.data() + (kCache - T);
    } else {
      last_pitch_ = pitch_.data();
      last_pitchf_ = pitchf_.data();
    }
    double t3 = now_ms();
    if (!rnd) {
      rng_.fill(rnd_.data(), rnd_floats());
      rnd = rnd_.data();
    }
    const float* anoise = nullptr;
    if (synth_->refine) {
      noise = refine_noise(*synth_, noise, noise_);
      anoise = noise + synth_->rg_source_noise();
    } else if (!noise && has_f0) {
      rng_.fill(noise_.data(), noise_floats());
      noise = noise_.data();
    }
    ms_index = 0;
    sg->cpu_front(*synth_, nullptr, last_pitch_, last_pitchf_, rnd, noise);
    for (size_t i = 0; i < stage_.size(); ++i)
      if (!stage_[i].empty()) sg->pack_input(i, *synth_, nullptr, last_pitch_, rnd, stage_[i].data(), anoise);
    double t4 = now_ms();
    be.run_hubert_synth(window, ptrs_.data(), out, phone);
    ms_cpu_f0 = (t1 - t0) + (t3 - t2);
    ms_cpu_synth = t4 - t3;
  }

 private:
  ThreadPool* pool_ = nullptr;
  std::unique_ptr<Rmvpe> rmvpe_;
  std::unique_ptr<AstraTrack> astra_;  // instead of rmvpe_
  int f0_new_ = 0;                     // rolling: frames of the cache a new estimate overwrites
  std::unique_ptr<Synth> synth_;
  std::vector<std::vector<float>> stage_;
  std::vector<const float*> ptrs_;
  std::vector<float> sal_, cache_pitchf_, pitchf_, rnd_, noise_;
  std::vector<double> f0_;
  std::vector<int32_t> cache_pitch_, pitch_;
  const int32_t* last_pitch_ = nullptr;
  const float* last_pitchf_ = nullptr;
  NormalRng rng_;
};

// ------------------------------------------------------------------------------------------------
// Whole pipeline as ONE graph: wave + mel + noise in, audio out, nothing read back in between.
// Runtime inputs (see slot[]): wave, mel, pitch shift factor, NSF noise, rnd, [rolling: state = pitchf[T] | coarse[T]
// of the previous call].  Output (one tensor, [1,1,1,out_total]): audio | pitchf[T] | coarse[T] |
// f0_raw[f0_frames] | (debug) phone[768*T].  In rolling mode the pitchf | coarse part is the next state: a backend copies
// it back into the state input after every run (on the GPU: Runner::set_feedback) and zeroes it on reset.
// ------------------------------------------------------------------------------------------------
// Models without F0 (has_f0 == false): the graph is HuBERT + synthesizer only.  Runtime inputs: wave and rnd (the
// slots of mel / shift / noise / state stay {-1, -1}); output: audio | (debug) phone, i.e. off_pitchf == off_coarse
// == off_f0 == out_samples and f0_frames == 0.  Their split form has two graphs: g_h (HuBERT -> phone) and g_c
// (synthesizer: phone, rnd); `g` stays empty and a backend must not compile it.
//
// Index search (index_mode, needs the split form): the phone tensor crosses the CPU between g_h and g_c.  A backend
// reads the output of g_h back, calls edit_phone() (index mix + protect, index.hpp) and uploads the result as the phone
// input of g_c instead of chaining the two graphs on the GPU.
//
// Staged form (staged, implies split): RMVPE is cut out of `g` into a graph of its own, g_r (mel -> salience), and `g`
// starts from the salience as a runtime input.  g_h and g_r then depend on nothing but the HuBERT / RMVPE file and the
// lengths (window_samples for g_h, f0_samples for g_r), so a backend can keep the compiled stage and hand it to the
// pipeline of another voice model (StageReuse) while `g` and g_c, which hold constants of the voice model, are rebuilt.
struct StageReuse {
  int hubert_frames = 0;  // > 0: the HuBERT stage exists already; g_h is not built and hubert_base.pt is not read
  bool rmvpe = false;     // the RMVPE stage exists already; g_r is not built and rmvpe.pt is not read
};

// The two parts of a graph that hold nothing of the voice model, built on their own: the HuBERT part depends on
// hubert_base.pt and the window length, the RMVPE part on rmvpe.pt and the F0 input length.  Building them is most of
// the CPU work of a new pipeline, so a backend may keep them and hand them to the next pipeline
// (GraphParts): the pipeline then copies / appends them (Graph::append) instead of reading the files again.  The
// resulting graphs are the same ones as without parts.
struct HubertPart {
  Graph g;      // input 0: wave; no output declared
  X phone;      // [768][T]
  int window_samples = 0, hubert_frames = 0, T = 0, n_gemm = 0;
  size_t bytes() const { return g.cdata.size() * sizeof(float); }
};
struct RmvpePart {
  Graph g;      // runtime input 0: mel [1, 1, Tm, 128]; no output declared
  X sal;        // salience [1, 1, Tm, 360]
  int f0_samples = 0, Tm = 0;
  size_t bytes() const { return g.cdata.size() * sizeof(float); }
};
struct GraphParts {
  std::shared_ptr<const HubertPart> hubert;
  std::shared_ptr<const RmvpePart> rmvpe;
};
inline std::shared_ptr<HubertPart> make_hubert_part(const std::string& hubert_path, int window_samples, bool gemm) {
  pth::Limits opaque;
  opaque.allow_opaque = true;
  pth::Checkpoint ck(hubert_path, opaque);
  auto p = std::make_shared<HubertPart>();
  p->window_samples = window_samples;
  p->g.k1_gemm = gemm;
  HubertGraph hg(p->g, ck, window_samples);
  p->n_gemm = p->g.n_linear_gemm;
  p->g.k1_gemm = false;
  p->hubert_frames = hg.T;
  p->T = std::min(window_samples / 160, 2 * (hg.T + 1));
  p->phone = HubertGraph::to_phone(p->g, hg.out, p->T);
  return p;
}
// Frames of the mel image for an F0 input of f0_samples (the rule of Rmvpe).
inline int rmvpe_mel_frames(int f0_samples) { return (f0_samples / 160 + 1 + 31) / 32 * 32; }
inline std::shared_ptr<RmvpePart> make_rmvpe_part(const std::string& rmvpe_path, int f0_samples) {
  pth::Checkpoint ck(rmvpe_path);
  auto p = std::make_shared<RmvpePart>();
  p->f0_samples = f0_samples;
  p->Tm = rmvpe_mel_frames(f0_samples);
  RmvpeGraph rg(p->g, ck, p->Tm);
  p->sal = rg.out;
  return p;
}

struct SingleBackend {
  virtual ~SingleBackend() = default;
  // in[u]: unified runtime input u (DmlSinglePipeline::U_*; null for the state); out: out_total floats in the unified
  // layout audio | pitchf | coarse | f0_raw | (debug) phone
  virtual void run(const float* const* in, float* out) = 0;
  virtual void reset_state() = 0;
};

class DmlSinglePipeline {
 public:
  PipelineOptions opt;
  int T = 0, hubert_frames = 0, f0_samples = 0, f0_frames = 0, Tm = 0, sr = 0, out_samples = 0, out_total = 0;
  int n_speakers = 0;  // speakers of the model (the graph is compiled for opt.speaker)
  // unified runtime inputs; slot[u] says which graph (0 = g, 1 = g_h, 2 = g_c, 3 = g_r) and which runtime input of it
  // U_ANOISE (RefineGAN models only): the noise of the AdaIN sites of the generator
  enum { U_WAVE, U_MEL, U_SHIFT, U_NOISE, U_RND, U_STATE, U_ANOISE, U_COUNT };
  struct Slot {
    int graph = -1, index = -1;
  };
  Slot slot[U_COUNT];
  static constexpr int n_inputs = U_COUNT;
  bool has_f0 = true;
  bool astra = false;  // F0 by AstraF0 on the CPU: no RMVPE part or stage (g_r empty, a_sal = -1); U_MEL carries the F0 in Hz
  int off_pitchf = 0, off_coarse = 0, off_f0 = 0, off_phone = -1;
  // split = false: everything in `g`.  split = true: three graphs chained on the GPU without a CPU round trip:
  //   g   : RMVPE + F0 processing; output = pemb[hidden*T] | har[Td*upp] | pitchf[T] | coarse[T] | f0_raw[n]
  //   g_h : HuBERT -> phone;  g_c : synthesizer (runtime inputs phone, pemb, rnd, har)
  // staged = true (with split): additionally g_r : RMVPE (mel -> salience), and g starts from the salience
  bool split = false, staged = false;
  Graph g, g_h, g_c, g_r;
  int a_sal = -1;  // staged: runtime input index of the salience in g
  bool reused_hubert = false, reused_rmvpe = false;  // staged: the graph was not built (StageReuse)
  bool part_hubert = false, part_rmvpe = false;      // the graph came from a part kept by the backend (GraphParts)
  int a_har = 0, a_tail = 0, a_total = 0;  // split: offsets inside the output of g
  int c_phone = -1, c_pemb = -1, c_har = -1;  // split: runtime input indices of g_c
  double ms_cpu = 0;  // CPU work of the last call before the submission (mel, random numbers)
  // index search: see the comment above.  mixer.ratio / mixer.protect may change between calls.
  bool index_mode = false;
  IndexMixer mixer;
  double ms_index = 0;  // last call
  void set_index(std::shared_ptr<FeatureIndex> ix) {
    if (!split) throw std::runtime_error("single pipeline: the index needs the split form");
    index_mode = true;
    mixer.index = std::move(ix);
    mixer.prepare(T, hubert_frames, opt.skip_head);
  }
  // phone: [768][T] (output of g_h); f0_tail: pitchf[T] | coarse[T] | f0_raw[f0_frames] of this call, the end of the output
  // of g (null for models without F0)
  void edit_phone(float* phone, const float* f0_tail) {
    if (f0_tail) mixer.set_voicing(f0_tail + 2 * T, f0_frames, opt.f0_mode == F0Mode::Rolling ? opt.block_samples / 160 : 0, f0_new_);
    mixer.apply(phone, true, f0_tail != nullptr, *pool_);
    ms_index = mixer.ms_last;
  }
  // node index marks (for backends that choose a precision per node).  In `g`: [0, mark_hubert) HuBERT (non-split
  // only), [mark_hubert, mark_rmvpe) RMVPE, [mark_rmvpe, mark_f0) F0 processing / embedding / sine source,
  // [mark_f0, mark_synth) synthesizer (non-split only), the rest: output packing.
  int mark_hubert = 0, mark_rmvpe = 0, mark_f0 = 0, mark_synth = 0;
  // inside the synthesizer ([mark_f0, mark_synth) of `g`, or the whole of `g_c` when split): TextEncoder up to
  // mark_synth_enc, reverse flow up to mark_synth_flow, then the generator
  int mark_synth_enc = 0, mark_synth_flow = 0;
  double build_ms[3] = {};

  DmlSinglePipeline(const std::string& synth_path, const std::string& hubert_path, const std::string& rmvpe_path,
                    const PipelineOptions& o, ThreadPool& pool, bool debug_phone = false, bool split_graphs = false,
                    bool staged_graphs = false, const StageReuse* reuse = nullptr, const GraphParts* parts = nullptr)
      : opt(o), split(split_graphs || staged_graphs), staged(staged_graphs), pool_(&pool) {
    if (reuse && !staged) throw std::runtime_error("pipeline: stages can only be reused in the staged form");
    if (o.window_samples < 400 || o.block_samples < 160 || o.block_samples > o.window_samples)
      throw std::runtime_error("pipeline: invalid window / block");
    double t0 = now_ms();
    X phone;
    if (reuse && reuse->hubert_frames > 0) {
      reused_hubert = true;
      slot[U_WAVE] = {1, 0};
      hubert_frames = reuse->hubert_frames;
      T = o.window_samples / 160;
      if (T > 2 * (hubert_frames + 1)) T = 2 * (hubert_frames + 1);
    } else {
      std::shared_ptr<const HubertPart> hp = parts ? parts->hubert : nullptr;
      if (hp && hp->window_samples != o.window_samples) throw std::runtime_error("pipeline: the HuBERT part has another length");
      part_hubert = hp != nullptr;
      std::shared_ptr<HubertPart> mine;
      if (!hp) hp = mine = make_hubert_part(hubert_path, o.window_samples, Tune::gemm_hubert);
      Graph& GH = split ? g_h : g;  // empty so far: the part becomes the graph as it is
      slot[U_WAVE] = {split ? 1 : 0, 0};
      if (mine) {
        GH = std::move(mine->g);
      } else {
        // room for what follows (RMVPE, the synthesizer), so that the constants are not moved again while it grows
        if (!split) GH.cdata.reserve(hp->g.cdata.size() + (parts->rmvpe ? parts->rmvpe->g.cdata.size() : 0) + (size_t(64) << 20));
        GH.cdata.insert(GH.cdata.end(), hp->g.cdata.begin(), hp->g.cdata.end());
        GH.inputs = hp->g.inputs;
        GH.nodes = hp->g.nodes;
        GH.n_linear_gemm = hp->g.n_linear_gemm;
      }
      Tune::n_gemm_hubert = hp->n_gemm;
      hubert_frames = hp->hubert_frames;
      T = hp->T;
      phone = hp->phone;
      if (split) g_h.output(phone);
    }
    if (T > Pipeline::kCache) throw std::runtime_error("pipeline: window too long");
    if (o.skip_head < 0 || o.skip_head >= T) throw std::runtime_error("pipeline: invalid skip_head");
    mark_hubert = int(g.nodes.size());
    double t1 = now_ms();
    build_ms[0] = t1 - t0;
    pth::Checkpoint ck(synth_path);
    {
      SynthOptions so;
      so.frames = T;
      so.skip_head = o.skip_head;
      so.speaker = o.speaker;
      synth_ = std::make_unique<Synth>(ck, so, pool);  // configuration only
    }
    has_f0 = synth_->has_f0;
    out_samples = synth_->out_samples();
    sr = synth_->sr;
    n_speakers = synth_->n_speakers;
    double t1b = now_ms();
    const bool rolling = o.f0_mode == F0Mode::Rolling;
    X sal, f0;
    if (has_f0) {
      if (rmvpe_path.empty()) throw std::runtime_error("this model uses F0: an AstraF0 or RMVPE model (astraf0.pt / rmvpe.pt) is required");
      astra = AstraTrack::is_file(rmvpe_path);
      if (rolling) {
        const int need = o.block_samples + 800;
        f0_samples = 5120 * ((need - 1) / 5120 + 1) - 160;
        if (f0_samples > o.window_samples) f0_samples = o.window_samples;
      } else {
        f0_samples = o.window_samples;
      }
      if (astra) {
        astra_ = std::make_unique<AstraTrack>(rmvpe_path, o, T, pool);
        f0_samples = astra_->samples;
        f0_frames = astra_->frames;
        f0_new_ = astra_->fresh;
        f0_hz_.resize(size_t(f0_frames));
        f0_in_.resize(size_t(f0_frames));
        slot[U_MEL] = {0, int(g.runtime_inputs())};
        f0 = g.input({1, 1, u32(f0_frames), 1});
      } else {
        rmvpe_ = std::make_unique<Rmvpe>(Rmvpe::MelOnly{}, f0_samples, pool);  // the mel spectrogram; rmvpe.pt is not needed for it
        f0_frames = rmvpe_->frames;
        f0_new_ = f0_frames - 4;
        Tm = rmvpe_->Tm;
      }
      if (astra) {
      } else if (reuse && reuse->rmvpe) {
        reused_rmvpe = true;
        slot[U_MEL] = {3, 0};
      } else {
        std::shared_ptr<const RmvpePart> rp = parts ? parts->rmvpe : nullptr;
        if (rp && rp->f0_samples != f0_samples) throw std::runtime_error("pipeline: the RMVPE part has another length");
        part_rmvpe = rp != nullptr;
        if (!rp) rp = made_rmvpe_ = make_rmvpe_part(rmvpe_path, f0_samples);
        if (rp->Tm != Tm) throw std::runtime_error("pipeline: internal error (RMVPE frames)");
        Graph& GR = staged ? g_r : g;
        slot[U_MEL] = {staged ? 3 : 0, int(GR.runtime_inputs())};
        // room for the part and for what follows (the synthesizer), so that the constants are moved at most once
        GR.cdata.reserve(GR.cdata.size() + rp->g.cdata.size() + (staged ? 0 : size_t(64) << 20));
        const Graph::Offsets at = GR.append(rp->g);
        sal = at.map(rp->sal);
        if (staged) g_r.output(sal);
      }
      if (staged && !astra) {
        a_sal = int(g.runtime_inputs());
        sal = g.input({1, 1, u32(Tm), 360});
      }
      if (rolling && (f0_new_ < 1 || f0_new_ > Pipeline::kCache))
        throw std::runtime_error("pipeline: invalid rolling F0 geometry");
      if (!rolling && f0_frames < T) throw std::runtime_error("pipeline: F0 shorter than window");
    }
    mark_rmvpe = int(g.nodes.size());
    double t2 = now_ms();
    build_ms[1] = t2 - t1b;
    if (!has_f0 && split) {
      // two graphs: g_h (built above) and the synthesizer with phone and rnd as runtime inputs
      mark_f0 = mark_synth = 0;
      g_c.k1_gemm = Tune::gemm_synth;
      sgc_ = std::make_unique<SynthGraph>(g_c, ck, *synth_, Part::All, o.speaker);
      for (size_t i = 0; i < sgc_->in_kinds.size(); ++i) {
        if (sgc_->in_kinds[i] == SynthGraph::IN_PHONE) c_phone = int(i);
        else if (sgc_->in_kinds[i] == SynthGraph::IN_RND) slot[U_RND] = {2, int(i)};
        else throw std::runtime_error("single (split, no F0): unexpected synth inputs");
      }
      if (c_phone < 0 || slot[U_RND].graph != 2) throw std::runtime_error("single (split, no F0): unexpected synth inputs");
      mark_synth_enc = sgc_->mark_enc;
      mark_synth_flow = sgc_->mark_flow;
      Tune::n_gemm_synth = g_c.n_linear_gemm;
      off_pitchf = off_coarse = off_f0 = out_total = out_samples;
      if (debug_phone) {
        off_phone = out_total;
        out_total += 768 * T;
      }
      rnd_n_ = size_t(synth_->rnd_frames()) * size_t(synth_->inter);
      noise_n_ = 0;
    } else if (!has_f0) {
      mark_f0 = int(g.nodes.size());
      const int lin0 = g.n_linear_gemm;
      g.k1_gemm = Tune::gemm_synth;
      slot[U_RND] = {0, int(g.runtime_inputs())};
      SynthGraph::no_output = true;
      SynthGraph sg(g, ck, *synth_, Part::All, o.speaker, &phone);
      SynthGraph::no_output = false;
      if (sg.in_kinds.size() != 1 || sg.in_kinds[0] != SynthGraph::IN_RND) throw std::runtime_error("single: unexpected synth inputs");
      mark_synth = int(g.nodes.size());
      mark_synth_enc = sg.mark_enc;
      mark_synth_flow = sg.mark_flow;
      Tune::n_gemm_synth = g.n_linear_gemm - lin0;
      X out = sg.audio;
      off_pitchf = off_coarse = off_f0 = out_total = out_samples;
      if (debug_phone) {
        out = g.join2(out, Graph::reshape(phone, {1, 1, 1, 768 * u32(T)}), 3);
        off_phone = out_total;
        out_total += 768 * T;
      }
      g.output(out);
      rnd_n_ = size_t(synth_->rnd_frames()) * size_t(synth_->inter);
      noise_n_ = 0;
    } else {
      const Synth& sy = *synth_;
      const u32 n = u32(f0_frames), Tt = u32(T);
      // ---- F0 on the GPU ----
      if (!astra) f0 = F0Graph::decode(g, sal, f0_frames);
      slot[U_SHIFT] = {0, int(g.runtime_inputs())};
      X shift = g.input({1, 1, 1, 1});
      X fi = g.mul(F0Graph::interpolate(g, f0, f0_frames), Graph::strided(shift, {1, 1, n, 1}, {0, 0, 0, 0}));
      X row = Graph::reshape(fi, {1, 1, 1, n});
      X pf, coarse;
      if (rolling) {
        // cache semantics of pipeline.hpp restricted to the last T frames: shift by block/160, then frames
        // [from, n-1) of the new estimate overwrite the tail (from = 3 with RMVPE)
        const int k = f0_new_, from = f0_frames - 1 - k, sh = o.block_samples / 160;
        slot[U_STATE] = {0, int(g.runtime_inputs())};
        // state = pitchf[T] | coarse[T] of the previous call.  The coarse values are carried too because a cleared
        // cache holds coarse 0, which the quantiser never produces (it maps 0 Hz to 1).
        X state = g.input({1, 1, 1, 2 * Tt});
        if (k >= T) {
          pf = g.slice(row, 3, u32(from + k - T), Tt);
          coarse = F0Graph::quantise(g, pf);
        } else {
          X fresh = g.slice(row, 3, u32(from), u32(k));
          pf = g.join2(g.slice(state, 3, u32(sh), u32(T - k)), fresh, 3);
          coarse = g.join2(g.slice(state, 3, u32(T + sh), u32(T - k)), F0Graph::quantise(g, fresh), 3);
        }
      } else {
        pf = n == Tt ? g.copy(row) : g.slice(row, 3, 0, Tt);
        coarse = F0Graph::quantise(g, pf);
      }
      const int wd = ck.get(ck.root, "weight");
      Weights w{&ck, wd};
      const int lin0 = g.n_linear_gemm + g_c.n_linear_gemm;
      g.k1_gemm = g_c.k1_gemm = Tune::gemm_synth;
      X pemb = F0Graph::embed(g, coarse, w.get("enc_p.emb_pitch.weight", {256, sy.hidden}), sy.hidden);
      slot[U_NOISE] = {0, int(g.runtime_inputs())};
      X noise = g.input({1, 1, u32(sy.Td), u32(sy.upp)});
      X fdec = g.slice(pf, 3, u32(sy.dstart), u32(sy.Td));
      X har = sy.refine ? F0Graph::source_refine(g, fdec, noise, sy.sr, sy.upp, Synth::rg_linear_kernel(sy.upp),
                                                 w.get("dec.m_source.merge.0.weight", {1, 1})[0])
                        : F0Graph::source(g, fdec, noise, sy.sr, sy.upp, w.get("dec.m_source.l_linear.weight", {1, 1})[0],
                                          w.get("dec.m_source.l_linear.bias", {1})[0]);
      mark_f0 = mark_synth = int(g.nodes.size());
      X out;
      if (split) {
        out = g.join2(Graph::reshape(pemb, {1, 1, 1, u32(sy.hidden) * Tt}), har, 3);
        a_har = sy.hidden * T;
        a_tail = a_har + sy.Td * sy.upp;
        a_total = a_tail + 2 * T + f0_frames;
        sgc_ = std::make_unique<SynthGraph>(g_c, ck, sy, Part::All, o.speaker);
        for (size_t i = 0; i < sgc_->in_kinds.size(); ++i) {
          if (sgc_->in_kinds[i] == SynthGraph::IN_PHONE) c_phone = int(i);
          if (sgc_->in_kinds[i] == SynthGraph::IN_PEMB) c_pemb = int(i);
          if (sgc_->in_kinds[i] == SynthGraph::IN_HAR) c_har = int(i);
          if (sgc_->in_kinds[i] == SynthGraph::IN_RND) slot[U_RND] = {2, int(i)};
          if (sgc_->in_kinds[i] == SynthGraph::IN_ANOISE) slot[U_ANOISE] = {2, int(i)};
        }
        mark_synth_enc = sgc_->mark_enc;
        mark_synth_flow = sgc_->mark_flow;
        out = g.join2(out, pf, 3);
      } else {
        slot[U_RND] = {0, int(g.runtime_inputs())};
        SynthGraph::no_output = true;
        SynthGraph sg(g, ck, sy, Part::All, o.speaker, &phone, &pemb, &har);
        SynthGraph::no_output = false;
        // the synthesizer adds its runtime inputs in this order: rnd, then (RefineGAN) the AdaIN noise
        const size_t want = sy.refine ? 2 : 1;
        if (sg.in_kinds.size() != want || sg.in_kinds[0] != SynthGraph::IN_RND ||
            (sy.refine && sg.in_kinds[1] != SynthGraph::IN_ANOISE))
          throw std::runtime_error("single: unexpected synth inputs");
        if (sy.refine) slot[U_ANOISE] = {0, slot[U_RND].index + 1};
        mark_synth = int(g.nodes.size());
        mark_synth_enc = sg.mark_enc;
        mark_synth_flow = sg.mark_flow;
        out = g.join2(sg.audio, pf, 3);
      }
      Tune::n_gemm_synth = g.n_linear_gemm + g_c.n_linear_gemm - lin0;
      off_pitchf = out_samples;
      out = g.join2(out, coarse, 3);
      off_coarse = off_pitchf + T;
      out = g.join2(out, Graph::reshape(f0, {1, 1, 1, n}), 3);
      off_f0 = off_coarse + T;
      out_total = off_f0 + f0_frames;
      if (debug_phone) {
        if (!split) out = g.join2(out, Graph::reshape(phone, {1, 1, 1, 768 * Tt}), 3);
        off_phone = out_total;
        out_total += 768 * T;
      }
      g.output(out);
      rnd_n_ = size_t(sy.rnd_frames()) * size_t(sy.inter);
      noise_n_ = size_t(sy.noise_samples());
    }
    build_ms[2] = (now_ms() - t2) + (t1b - t1);
    ptrs_.assign(size_t(n_inputs), nullptr);
    rnd_.resize(rnd_n_ + 8);
    rnd_t_.resize(rnd_n_);
    noise_.resize(noise_n_ + 8);
    all_.resize(size_t(out_total));
    rng_.seed(o.seed);
  }

  // restart the internal noise generator (after warm-up calls, so that a stream starts from the seed)
  void reseed() { rng_.seed(opt.seed); }
  size_t rnd_floats() const { return rnd_n_; }
  size_t noise_floats() const { return noise_n_; }
  const float* last_pitchf() const { return all_.data() + off_pitchf; }
  const float* last_coarse() const { return all_.data() + off_coarse; }
  const float* last_f0_raw() const { return all_.data() + off_f0; }
  const float* last_phone() const { return off_phone < 0 ? nullptr : all_.data() + off_phone; }  // [768][T]
  // The RMVPE part this pipeline had to build itself (null: it was given one, reuses a stage, or the model has no F0).
  // A backend that keeps parts takes it from here; release_graph() drops it.
  std::shared_ptr<const RmvpePart> take_rmvpe_part() { return std::move(made_rmvpe_); }
  void release_graph() {
    made_rmvpe_.reset();
    for (Graph* x : {&g, &g_h, &g_c, &g_r}) {
      std::vector<float>().swap(x->cdata);
      std::vector<Node>().swap(x->nodes);
    }
  }

  // Clears what the CPU side keeps between calls; a backend calls it when it clears its own state (reset_state).
  void reset_history() {
    mixer.reset_voicing();
    if (astra_) astra_->reset();
  }

  // rnd: [Tf][inter] as for the CPU pipeline; noise: [noise_floats()] as for the CPU pipeline
  void process_window(SingleBackend& be, const float* window, float* out, const float* rnd = nullptr, const float* noise = nullptr) {
    const double t0 = now_ms();
    if (rmvpe_) rmvpe_->compute_mel(window + (opt.window_samples - f0_samples));
    if (astra_) {
      astra_->infer(window, f0_hz_.data());
      for (size_t i = 0; i < f0_in_.size(); ++i) f0_in_[i] = float(f0_hz_[i]);
    }
    if (!rnd) {
      rng_.fill(rnd_.data(), rnd_n_);
      rnd = rnd_.data();
    }
    if (synth_->refine) {
      noise = refine_noise(*synth_, noise, noise_);
    } else if (!noise && has_f0) {
      rng_.fill(noise_.data(), noise_n_);
      noise = noise_.data();
    }
    const int Tf = synth_->rnd_frames(), C = synth_->inter;
    for (int t = 0; t < Tf; ++t)
      for (int c = 0; c < C; ++c) rnd_t_[size_t(c) * Tf + t] = rnd[size_t(t) * C + c];
    shift_ = float(std::pow(2.0, opt.pitch / 12.0));
    ptrs_[U_WAVE] = window;
    ptrs_[U_MEL] = astra_ ? f0_in_.data() : rmvpe_ ? rmvpe_->mel() : nullptr;
    ptrs_[U_SHIFT] = has_f0 ? &shift_ : nullptr;
    ptrs_[U_NOISE] = has_f0 ? noise : nullptr;
    ptrs_[U_RND] = rnd_t_.data();
    ptrs_[U_ANOISE] = synth_->refine ? noise + synth_->rg_source_noise() : nullptr;
    ms_cpu = now_ms() - t0;
    be.run(ptrs_.data(), all_.data());
    std::memcpy(out, all_.data(), sizeof(float) * size_t(out_samples));
  }

 private:
  std::unique_ptr<Rmvpe> rmvpe_;
  std::unique_ptr<AstraTrack> astra_;  // instead of rmvpe_
  int f0_new_ = 0;                     // rolling: frames of the cache a new estimate overwrites
  std::vector<double> f0_hz_;
  std::vector<float> f0_in_;
  std::shared_ptr<const RmvpePart> made_rmvpe_;
  std::unique_ptr<Synth> synth_;
  std::unique_ptr<SynthGraph> sgc_;
  ThreadPool* pool_ = nullptr;
  std::vector<const float*> ptrs_;
  std::vector<float> rnd_, rnd_t_, noise_, all_;
  size_t rnd_n_ = 0, noise_n_ = 0;
  float shift_ = 1.f;
  NormalRng rng_;
};

}  // namespace rvcn::dml
