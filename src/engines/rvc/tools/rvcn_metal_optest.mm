// rvc-native: operator-level check of the Metal (MPSGraph) backend (metal/mps_backend.hpp) against the CPU
// interpreter (ref_exec.hpp).  One small graph per case (tools/op_cases.hpp, the cases of the TensorRT check).
//   rvcn_metal_optest [--fp16] [--gru-unroll] [--native-norm] [--nhwc] [--opt-level 0|1] [--io 0|1] [--async]
// Every case is run three times: with zero inputs, with the real inputs (checked), and again with the real inputs after
// a run with other values (checks that the persistent input buffers are really read at every run).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include "op_cases.hpp"
#include "rvcn/dml/ref_exec.hpp"
#include "rvcn/metal/mps_backend.hpp"

using namespace rvcn;

int main(int argc, char** argv) {
  std::map<std::string, std::string> a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) return 2;
    k = k.substr(2);
    if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  try {
    metal::Context cx;
    metal::Options o;
    o.fp16 = a.count("fp16") > 0;
    o.gru_unroll = a.count("gru-unroll") > 0;
    o.native_norm = a.count("native-norm") > 0;
    o.nhwc = a.count("nhwc") > 0;
    o.opt_level = a.count("opt-level") ? std::atoi(a["opt-level"].c_str()) : -1;
    o.io = a.count("io") ? std::atoi(a["io"].c_str()) : 1;
    const bool async = a.count("async") > 0;
    std::printf("# Metal device: %s (unified memory %d) | fp16=%d gru=%s norm=%s layout=%s opt_level=%d io=%d async=%d\n", cx.name().c_str(),
                cx.unified(), o.fp16, o.gru_unroll ? "unrolled" : "MPSGraph GRU", o.native_norm ? "normalizationWithTensor" : "basic ops",
                o.nhwc ? "NHWC" : "NCHW", o.opt_level, o.io, async);
    int fails = 0, n = 0;
    rvcn_tools::op_cases([&](const char* name, dml::Graph& g, const std::vector<std::vector<float>>& ins) {
      ++n;
      try {
        std::vector<const float*> ip;
        for (auto& v : ins) ip.push_back(v.data());
        dml::RefExec ex(g);
        const std::vector<float> want = ex.run(ip);
        metal::Engine e(cx, g, o, "optest");
        auto go = [&] {
          if (async) {
            e.run_async();
            e.wait();
          } else {
            e.run();
          }
        };
        auto snr_of = [&](double* mx) {
          double se = 0, ss = 0;
          *mx = 0;
          for (size_t i = 0; i < want.size(); ++i) {
            const double d = double(want[i]) - double(e.out_host()[i]);
            se += d * d;
            ss += double(want[i]) * want[i];
            *mx = std::max(*mx, std::fabs(d));
          }
          return se > 0 ? 10.0 * std::log10(ss / se) : 200.0;
        };
        go();  // zero inputs
        for (size_t i = 0; i < ins.size(); ++i) e.upload(int(i), ins[i].data());
        go();
        double mx = 0, mx2 = 0;
        const double snr = snr_of(&mx);
        for (size_t i = 0; i < ins.size(); ++i)
          for (size_t k = 0; k < ins[i].size(); ++k) e.in_host(int(i))[k] = ins[i][k] * 0.5f + 0.25f;
        go();
        for (size_t i = 0; i < ins.size(); ++i) e.upload(int(i), ins[i].data());
        go();
        const double snr2 = snr_of(&mx2);
        const double lim = o.fp16 ? 40.0 : 90.0;
        const bool ok = snr > lim && std::isfinite(snr) && snr2 > lim && std::isfinite(snr2);
        fails += !ok;
        std::printf("op-test %-38s %s  SNR %7.2f dB  max abs err %.3e  (rerun %7.2f dB; graph %.1f ms, compile %.1f ms)\n", name,
                    ok ? "ok  " : "FAIL", snr, mx, snr2, e.graph_ms, e.compile_ms);
      } catch (const std::exception& ex) {
        ++fails;
        std::printf("op-test %-38s ERROR %s\n", name, ex.what());
      }
      std::fflush(stdout);
    });
    std::printf("op-test: %d case(s), %d failure(s)\n", n, fails);
    return fails ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
