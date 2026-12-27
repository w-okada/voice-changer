// rvc-native: operator-level check of the ROCm backend against the CPU interpreter (dml/ref_exec.hpp).
//   rvcn_rocm_optest [--device N] [--only TEXT]    one small graph per case (tools/op_cases.hpp)
#include <cmath>
#include <cstdio>
#include <cstring>
#include "op_cases.hpp"
#include "rvcn/dml/ref_exec.hpp"
#include "rvcn/rocm/rocm_backend.hpp"

using namespace rvcn;

int main(int argc, char** argv) {
  int device = -1;
  std::string only;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--only")) only = argv[i + 1];
    else return 2;
  }
  try {
    rocm::Context cx(device);
    std::printf("# %s | kernels compiled in %.0f ms\n", cx.device_name.c_str(), cx.compile_ms);
    int fails = 0, n = 0;
    rvcn_tools::op_cases([&](const char* name, dml::Graph& g, const std::vector<std::vector<float>>& ins) {
      if (std::string(name).find(only) == std::string::npos) return;
      ++n;
      try {
        std::vector<const float*> ip;
        for (auto& v : ins) ip.push_back(v.data());
        dml::RefExec ex(g);
        const std::vector<float> want = ex.run(ip);
        rocm::Engine e(cx, g, "optest");
        for (int r = 0; r < 2; ++r) {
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
        const bool ok = std::isfinite(snr) && snr > 90.0;
        fails += !ok;
        std::printf("op-test %-38s %s  SNR %7.2f dB  max abs err %.3e\n", name, ok ? "ok  " : "FAIL", snr, mx);
      } catch (const std::exception& ex) {
        ++fails;
        std::printf("op-test %-38s ERROR %s\n", name, ex.what());
      }
      std::fflush(stdout);
    });
    std::printf("op-test: %d case(s), %d failure(s)\n", n, fails);
    return fails || !n ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
