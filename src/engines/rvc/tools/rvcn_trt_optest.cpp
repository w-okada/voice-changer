// rvc-native: operator-level check of the TensorRT backend (trt_backend.hpp) against the CPU interpreter
// (ref_exec.hpp).  One small engine per case (tools/op_cases.hpp).
//   rvcn_trt_optest [--fp16] [--tf32] [--gru-unroll] [--native-norm] [--cuda-graph] [--verbose N]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include "op_cases.hpp"
#include "rvcn/dml/ref_exec.hpp"
#include "rvcn/trt/trt_backend.hpp"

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
    const bool tf32 = a.count("tf32") > 0;
    trt::set_tf32(tf32);
    trt::Context cx(false, a.count("verbose") ? std::atoi(a["verbose"].c_str()) : 0);
    trt::Options o;
    o.fp16 = a.count("fp16") > 0;
    o.tf32 = tf32;
    o.gru_unroll = a.count("gru-unroll") > 0;
    o.native_norm = a.count("native-norm") > 0;
    o.cuda_graph = a.count("cuda-graph") > 0;
    std::printf("# TensorRT-RTX header version %d.%d.%d.%d | fp16=%d tf32=%d gru_unroll=%d native_norm=%d cuda_graph=%d\n", NV_TENSORRT_MAJOR,
                NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD, o.fp16, o.tf32, o.gru_unroll, o.native_norm, o.cuda_graph);
    int fails = 0, n = 0;
    rvcn_tools::op_cases([&](const char* name, dml::Graph& g, const std::vector<std::vector<float>>& ins) {
      ++n;
      try {
        std::vector<const float*> ip;
        for (auto& v : ins) ip.push_back(v.data());
        dml::RefExec ex(g);
        const std::vector<float> want = ex.run(ip);
        trt::Engine e(cx, g, o, "optest");
        for (int r = 0; r < 2; ++r) {  // twice: the second run uses the kernels compiled by the first
          for (size_t i = 0; i < ins.size(); ++i) e.upload(int(i), ins[i].data());
          e.enqueue();
          e.download();
          cx.sync();
        }
        double se = 0, ss = 0, mx = 0;
        for (size_t i = 0; i < want.size(); ++i) {
          const double d = double(want[i]) - double(e.out_host()[i]);
          se += d * d;
          ss += double(want[i]) * want[i];
          mx = std::max(mx, std::fabs(d));
        }
        const double snr = se > 0 ? 10.0 * std::log10(ss / se) : 200.0;
        const bool ok = snr > (o.fp16 ? 40.0 : 90.0) && std::isfinite(snr);
        fails += !ok;
        std::printf("op-test %-38s %s  SNR %7.2f dB  max abs err %.3e  (layers %d, build %.0f ms)\n", name, ok ? "ok  " : "FAIL", snr, mx,
                    e.n_layers, e.build_ms);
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
