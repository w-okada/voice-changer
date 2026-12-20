// rvc-native: checks the graph that synth_dml.hpp builds for the GPU backends against the CPU engine, without
// a GPU: the graph is evaluated by the naive CPU interpreter (ref_exec.hpp).  Runs on Linux.
//   rvcn_graph_check --model X.pth [--case DIR] [--frames 54 --skip-head 40] [--sid 0]
// This validates the graph construction (weight layout, folded flips, relative-position attention,
// tail decode).  It does not validate a backend's own operator behaviour.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "rvcn/dml/ref_exec.hpp"
#include "rvcn/dml/synth_dml.hpp"

using namespace rvcn;

template <class T>
static std::vector<T> read_bin(const std::string& path, size_t n, size_t alt = 0) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const size_t have = size_t(f.tellg()) / sizeof(T);
  if (have != n && have != alt) throw std::runtime_error("unexpected size: " + path);
  std::vector<T> v(have);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(have * sizeof(T)));
  if (have != n) v.erase(v.begin(), v.end() - ptrdiff_t(n));
  return v;
}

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
  if (!a.count("model")) {
    std::fprintf(stderr, "usage: rvcn_graph_check --model X.pth [--case DIR] [--frames 54 --skip-head 40] [--sid 0]\n");
    return 2;
  }
  try {
    ThreadPool pool(1);
    SynthOptions so;
    so.frames = geti("frames", 54);
    so.skip_head = geti("skip-head", 40);
    so.speaker = geti("sid", 0);
    const std::string cdir = a.count("case") ? a["case"] : "";
    if (!cdir.empty()) {
      std::ifstream m(cdir + "/meta.txt");
      std::string k;
      int v;
      while (m >> k >> v) {
        if (k == "frames") so.frames = v;
        if (k == "skip_head") so.skip_head = v;
        if (k == "sid") so.speaker = v;
      }
    }
    pth::Checkpoint ck(a["model"]);
    Synth syn(ck, so, pool);
    const int T = syn.T, Tf = syn.Tf, N = syn.out_samples(), NN = syn.noise_samples();
    std::vector<float> phone, pitchf, rnd, noise;
    std::vector<int32_t> pitch;
    if (!cdir.empty()) {
      phone = read_bin<float>(cdir + "/phone.f32", size_t(T) * syn.feat_dim);
      pitch = read_bin<int32_t>(cdir + "/pitch.i32", size_t(T));
      pitchf = read_bin<float>(cdir + "/pitchf.f32", size_t(T));
      rnd = read_bin<float>(cdir + "/rnd.f32", size_t(Tf) * syn.inter, size_t(T) * syn.inter);
      noise = read_bin<float>(cdir + "/noise.f32", size_t(NN), size_t(T) * syn.upp);
    } else {
      std::mt19937 rng(1234);
      std::normal_distribution<float> nd(0.f, 1.f);
      phone.resize(size_t(T) * syn.feat_dim);
      for (auto& v : phone) v = 0.3f * nd(rng);
      pitch.assign(size_t(T), 120);
      pitchf.assign(size_t(T), 220.0f);
      rnd.resize(size_t(Tf) * syn.inter);
      for (auto& v : rnd) v = nd(rng);
      noise.resize(size_t(NN));
      for (auto& v : noise) v = nd(rng);
    }
    std::vector<float> ref(static_cast<size_t>(N));
    syn.infer(phone.data(), pitch.data(), pitchf.data(), rnd.data(), noise.data(), ref.data());
    std::printf("# model=%s case=%s frames=%d skip_head=%d sid=%d out_samples=%d\n", a["model"].c_str(),
                cdir.empty() ? "(synthetic)" : cdir.c_str(), T, so.skip_head, so.speaker, N);
    bool ok = true;
    for (dml::Part part : {dml::Part::Dec, dml::Part::DecFlow, dml::Part::All}) {
      dml::Graph g;
      dml::SynthGraph sg(g, ck, syn, part, so.speaker);
      sg.cpu_front(syn, phone.data(), pitch.data(), pitchf.data(), rnd.data(), noise.data());
      std::vector<std::vector<float>> stage;
      std::vector<const float*> ins;
      size_t r = 0;
      for (const auto& in : g.inputs) {
        if (in.owned) continue;
        stage.emplace_back(in.n());
        sg.pack_input(r++, syn, phone.data(), pitch.data(), rnd.data(), stage.back().data());
      }
      for (auto& s : stage) ins.push_back(s.data());
      dml::RefExec ex(g);
      const std::vector<float>& out = ex.run(ins);
      if (out.size() != size_t(N)) throw std::runtime_error("output size mismatch");
      double s = 0, e = 0, mx = 0;
      for (int i = 0; i < N; ++i) {
        const double d = double(out[size_t(i)]) - ref[size_t(i)];
        s += double(ref[size_t(i)]) * ref[size_t(i)];
        e += d * d;
        mx = std::max(mx, std::fabs(d));
      }
      const double snr = e > 0 ? 10.0 * std::log10(s / e) : 999.0;
      std::printf("graph part=%-4s nodes=%4zu constants=%6.1f MiB runtime_inputs=%zu | reference-interpreter output vs CPU engine: "
                  "SNR %.2f dB, max abs err %.3e\n",
                  part == dml::Part::Dec ? "dec" : part == dml::Part::DecFlow ? "flow" : "all", g.nodes.size(),
                  double(g.cdata.size()) * 4 / 1048576.0, ins.size(), snr, mx);
      ok = ok && snr > 80.0;
    }
    std::printf(ok ? "OK\n" : "MISMATCH\n");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
