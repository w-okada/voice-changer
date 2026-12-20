// rvc-native: checkpoint inspector / parser test. Prints config and a tensor digest
// (name, dtype, shape, sum, sum of squares) that can be compared with what torch loads.
#include <cstdio>
#include "rvcn/core.hpp"
#include "rvcn/pth.hpp"

using namespace rvcn;

static void print_value(const pth::Checkpoint& ck, int h, int depth) {
  const pth::Obj& o = ck.at(h);
  switch (o.kind) {
    case pth::Kind::None: std::printf("None"); break;
    case pth::Kind::Bool: std::printf(o.i ? "True" : "False"); break;
    case pth::Kind::Int: std::printf("%lld", (long long)o.i); break;
    case pth::Kind::Float: std::printf("%g", o.f); break;
    case pth::Kind::Str: std::printf("'%s'", o.s.c_str()); break;
    case pth::Kind::List:
    case pth::Kind::Tuple:
      std::printf("[");
      for (size_t i = 0; i < o.items.size(); ++i) {
        if (i) std::printf(", ");
        if (depth < 4) print_value(ck, o.items[i], depth + 1);
      }
      std::printf("]");
      break;
    default: std::printf("<obj>");
  }
}

static void print_tensor(const std::string& name, const pth::Tensor& t) {
  double s = 0, s2 = 0;
  if (t.dtype == pth::DType::F16 || t.dtype == pth::DType::F32) {
    std::vector<float> f(t.numel);
    if (t.dtype == pth::DType::F16) simd::half_to_float(reinterpret_cast<const uint16_t*>(t.data), f.data(), t.numel);
    else std::memcpy(f.data(), t.data, t.numel * 4);
    for (float x : f) {
      s += x;
      s2 += double(x) * x;
    }
  }
  std::printf("TENSOR %s %s", name.c_str(),
              t.dtype == pth::DType::F16 ? "f16" : t.dtype == pth::DType::F32 ? "f32" : "other");
  for (auto d : t.shape) std::printf(" %lld", (long long)d);
  std::printf(" | %.9e %.9e\n", s, s2);
}

// usage: rvcn_pth X.pth [--tensors] [--opaque]
//   --opaque : unknown globals become inert placeholders (needed for fairseq checkpoints)
//   TENSOR lines are printed for tensors of every dict directly below the root ("<dict>/<name>" unless the
//   dict is "weight") and for tensors stored in the root dict itself.
int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: rvcn_pth X.pth [--tensors] [--opaque]\n");
    return 2;
  }
  bool tensors = false;
  pth::Limits lim;
  for (int i = 2; i < argc; ++i) {
    if (std::string(argv[i]) == "--tensors") tensors = true;
    if (std::string(argv[i]) == "--opaque") lim.allow_opaque = true;
  }
  try {
    pth::Checkpoint ck(argv[1], lim);
    const pth::Obj& root = ck.at(ck.root);
    if (root.kind != pth::Kind::Dict) pth::fail("root is not a dict");
    for (size_t i = 0; i + 1 < root.items.size(); i += 2) {
      const pth::Obj& k = ck.at(root.items[i]);
      const pth::Obj& v = ck.at(root.items[i + 1]);
      if (v.kind == pth::Kind::Tensor) {
        if (tensors) print_tensor(k.s, v.tensor);
      } else if (v.kind == pth::Kind::Opaque) {
        std::printf("META %s <opaque>\n", k.s.c_str());
      } else if (v.kind == pth::Kind::Dict) {
        std::printf("META %s dict entries=%zu\n", k.s.c_str(), v.items.size() / 2);
        if (tensors)
          for (size_t j = 0; j + 1 < v.items.size(); j += 2) {
            const pth::Obj& tk = ck.at(v.items[j]);
            const pth::Obj& tv = ck.at(v.items[j + 1]);
            if (tv.kind != pth::Kind::Tensor) continue;
            print_tensor(k.s == "weight" ? tk.s : k.s + "/" + tk.s, tv.tensor);
          }
      } else {
        std::printf("META %s ", k.s.c_str());
        print_value(ck, root.items[i + 1], 0);
        std::printf("\n");
      }
    }
  } catch (const std::exception& e) {
    std::printf("ERROR %s\n", e.what());
    return 1;
  }
  return 0;
}
