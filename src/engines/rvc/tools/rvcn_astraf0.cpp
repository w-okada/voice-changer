// rvc-native: AstraF0 (include/rvcn/astraf0.hpp) alone: raw float32 16 kHz mono in, raw float32 out.
//   rvcn_astraf0 astraf0.pt in.f32 out.f32 [threads] [floor_hz]
// out: [frames][128 mel, 360 probabilities, F0 in Hz] (frames = samples / 160 + 1).  Prints the time per call.
#include <cstdio>
#include "rvcn/astraf0.hpp"

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  try {
    std::vector<float> x;
    std::FILE* f = std::fopen(argv[2], "rb");
    if (!f) throw std::runtime_error("cannot open the input");
    float b[4096];
    for (size_t n; (n = std::fread(b, 4, 4096, f)) > 0;) x.insert(x.end(), b, b + n);
    std::fclose(f);
    const int threads = argc > 4 ? std::atoi(argv[4]) : 1;
    const double floor_hz = argc > 5 ? std::atof(argv[5]) : rvcn::AstraF0::kFloorHz;
    rvcn::ThreadPool pool(threads);
    rvcn::pth::Checkpoint ck(argv[1]);
    rvcn::AstraF0 a(ck, int(x.size()), pool);
    std::vector<double> f0(size_t(a.frames)), ms;
    for (int i = 0; i < 100; ++i) {
      const double t = rvcn::now_ms();
      a.infer(x.data(), f0.data(), rvcn::AstraF0::kThreshold, floor_hz);
      ms.push_back(rvcn::now_ms() - t);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("frames %d threads %d median %.3f ms\n", a.frames, threads, ms[50]);
    f = std::fopen(argv[3], "wb");
    if (!f) throw std::runtime_error("cannot write the output");
    for (int t = 0; t < a.frames; ++t) {
      const float hz = float(f0[size_t(t)]);
      std::fwrite(a.mel() + size_t(t) * 128, 4, 128, f);
      std::fwrite(a.probability(t), 4, 360, f);
      std::fwrite(&hz, 4, 1, f);
    }
    std::fclose(f);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
