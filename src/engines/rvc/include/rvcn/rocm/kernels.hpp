// rvc-native: the GPU kernels of the ROCm backend (rocm_backend.hpp), as source for hipRTC.
// Every kernel takes its shapes as arguments, so this text is compiled once per process, whatever the model and the chunk
// length are.
// Clean-room.
#pragma once

namespace rvcn::rocm {

// The argument block of every kernel (the same struct on both sides).
#define RVCN_ROCM_ARGS         \
  struct Args {                \
    const float* a;            \
    const float* b;            \
    const float* c;            \
    float* y;                  \
    int i[20];                 \
    float f[4];                \
  };
RVCN_ROCM_ARGS
#define RVCN_ROCM_STR2(...) #__VA_ARGS__
#define RVCN_ROCM_STR(...) RVCN_ROCM_STR2(__VA_ARGS__)

// element-wise operations of kernel `ew`
enum Ew { EW_ADD, EW_SUB, EW_MUL, EW_DIV, EW_SCALE, EW_EXP, EW_LRELU, EW_GELU, EW_ABS, EW_SIGN, EW_LOG, EW_FLOOR, EW_SIN, EW_ROUND, EW_CLIP };

inline const char* const kernel_source = "typedef unsigned int u32;\n" RVCN_ROCM_STR(RVCN_ROCM_ARGS) R"KERNEL(
#define KERNEL extern "C" __global__ void
#define TID ((int)threadIdx.x)
#define GID ((int)(blockIdx.x * blockDim.x + threadIdx.x))

__device__ inline float activation(int act, float alpha, float v) {
  switch (act) {
    case 1: return v >= 0.f ? v : v * alpha;
    case 2: return tanhf(v);
    case 3: return 1.0f / (1.0f + expf(-v));
    case 4: return v > 0.f ? v : 0.f;
    default: return v;
  }
}

// four consecutive floats at any float address
typedef float f4 __attribute__((ext_vector_type(4), aligned(4)));
#define LOAD4(q) (*(const f4*)(q))

__device__ inline void transpose4(f4& a, f4& b, f4& c, f4& d) {
  const f4 e = {a.x, b.x, c.x, d.x}, f = {a.y, b.y, c.y, d.y}, g = {a.z, b.z, c.z, d.z}, h = {a.w, b.w, c.w, d.w};
  a = e; b = f; c = g; d = h;
}

// Matrix product, row-major: y[z][m][n] = act(alpha * sum_k A[z][m][k] * B[z][k][n] + bias).  A 4 x 4 tile of y is computed
// by S work-items, each of which walks along its part of k in blocks of 4 (a small y with a long k would otherwise leave
// most of the GPU idle, waiting for memory).  Reads up to 3 floats behind a matrix: every buffer has that room.
// i: M, N, K, A transposed, row length of A, stride of A (over z), the same three of B, bias (0 none, 1 per row, 2 full), act,
//    S, tiles per group along n, along m, length of a part of k
template <bool TA, bool TB>
__device__ inline void gemm_tile(const Args& p, const float* a, const float* b, int m0, int n0, int k, int K, f4* r) {
  const int M = p.i[0], N = p.i[1], la = p.i[4], lb = p.i[7];
  // rows outside of the matrix are read from its first row of the tile and not written
  const float *ar[4], *br[4];
  for (int j = 0; j < 4; ++j) {
    ar[j] = a + (size_t)(m0 + j < M ? j : 0) * la;
    br[j] = b + (size_t)(n0 + j < N ? j : 0) * lb;
  }
  f4 r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
  for (; k + 4 <= K; k += 4) {
    f4 a0, a1, a2, a3, b0, b1, b2, b3;
    if (TA) {
      const float* q = a + (size_t)k * la;
      a0 = LOAD4(q); a1 = LOAD4(q + la); a2 = LOAD4(q + 2 * la); a3 = LOAD4(q + 3 * la);
    } else {
      a0 = LOAD4(ar[0] + k); a1 = LOAD4(ar[1] + k); a2 = LOAD4(ar[2] + k); a3 = LOAD4(ar[3] + k);
    }
    if (TB) {
      b0 = LOAD4(br[0] + k); b1 = LOAD4(br[1] + k); b2 = LOAD4(br[2] + k); b3 = LOAD4(br[3] + k);
      transpose4(b0, b1, b2, b3);
    } else {
      const float* q = b + (size_t)k * lb;
      b0 = LOAD4(q); b1 = LOAD4(q + lb); b2 = LOAD4(q + 2 * lb); b3 = LOAD4(q + 3 * lb);
    }
    if (TA) transpose4(a0, a1, a2, a3);
    r0 += a0.x * b0 + a0.y * b1 + a0.z * b2 + a0.w * b3;
    r1 += a1.x * b0 + a1.y * b1 + a1.z * b2 + a1.w * b3;
    r2 += a2.x * b0 + a2.y * b1 + a2.z * b2 + a2.w * b3;
    r3 += a3.x * b0 + a3.y * b1 + a3.z * b2 + a3.w * b3;
  }
  for (; k < K; ++k) {
    f4 bk;
    if (TB) bk = f4{br[0][k], br[1][k], br[2][k], br[3][k]};
    else bk = LOAD4(b + (size_t)k * lb);
    if (TA) {
      const f4 ak = LOAD4(a + (size_t)k * la);
      r0 += ak.x * bk; r1 += ak.y * bk; r2 += ak.z * bk; r3 += ak.w * bk;
    } else {
      r0 += ar[0][k] * bk; r1 += ar[1][k] * bk; r2 += ar[2][k] * bk; r3 += ar[3][k] * bk;
    }
  }
  r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
}
__device__ inline void gemm_store(const Args& p, int z, int m0, int n0, int e, float v) {
  const int m = m0 + (e >> 2), n = n0 + (e & 3);
  if (m >= p.i[0] || n >= p.i[1]) return;
  const size_t row = (size_t)z * p.i[0] + m, at = row * p.i[1] + n;
  v *= p.f[0];
  if (p.i[9]) v += p.c[p.i[9] == 1 ? row : at];
  p.y[at] = activation(p.i[10], p.f[1], v);
}
KERNEL gemm(Args p) {
  __shared__ float part[256 * 16];
  const int z = blockIdx.z, S = p.i[11], tx = p.i[12];
  const int tile = TID / S, me = TID - tile * S;
  const int ty = tile / tx, m0 = (blockIdx.y * p.i[13] + ty) * 4, n0 = (blockIdx.x * tx + tile - ty * tx) * 4;
  const bool used = m0 < p.i[0] && n0 < p.i[1];
  f4 r[4] = {0.f, 0.f, 0.f, 0.f};
  if (used) {
    const float* a = p.a + (size_t)z * p.i[5] + (p.i[3] ? (size_t)m0 : (size_t)m0 * p.i[4]);
    const float* b = p.b + (size_t)z * p.i[8] + (p.i[6] ? (size_t)n0 * p.i[7] : (size_t)n0);
    const int k0 = me * p.i[14], k1 = min(p.i[2], k0 + p.i[14]);
    if (p.i[3]) {
      if (p.i[6]) gemm_tile<true, true>(p, a, b, m0, n0, k0, k1, r);
      else gemm_tile<true, false>(p, a, b, m0, n0, k0, k1, r);
    } else {
      if (p.i[6]) gemm_tile<false, true>(p, a, b, m0, n0, k0, k1, r);
      else gemm_tile<false, false>(p, a, b, m0, n0, k0, k1, r);
    }
  }
#define ROW(l, op) op(4 * l, r[l].x) op(4 * l + 1, r[l].y) op(4 * l + 2, r[l].z) op(4 * l + 3, r[l].w)
  if (S == 1) {
    if (!used) return;
#define STORE(e, v) gemm_store(p, z, m0, n0, e, v);
    ROW(0, STORE) ROW(1, STORE) ROW(2, STORE) ROW(3, STORE)
    return;
  }
#define KEEP(e, v) part[TID * 16 + e] = v;
  ROW(0, KEEP) ROW(1, KEEP) ROW(2, KEEP) ROW(3, KEEP)
  __syncthreads();
  if (!used) return;
  for (int e = me; e < 16; e += S) {  // the elements of the tile are summed by different work-items
    float v = 0.f;
    for (int j = 0; j < S; ++j) v += part[(tile * S + j) * 16 + e];
    gemm_store(p, z, m0, n0, e, v);
  }
}

// y[j] = op(a[..], b[..]).  i: op, size[4], strides of a[4], strides of b[4], n, all dense
KERNEL ew(Args p) {
  const int g = GID, n = p.i[13];
  if (g >= n) return;
  int ia = g, ib = g;
  if (!p.i[14]) {
    u32 r = (u32)g;
    const u32 w = r % (u32)p.i[4]; r /= (u32)p.i[4];
    const u32 h = r % (u32)p.i[3]; r /= (u32)p.i[3];
    const u32 c = r % (u32)p.i[2]; r /= (u32)p.i[2];
    ia = r * p.i[5] + c * p.i[6] + h * p.i[7] + w * p.i[8];
    ib = r * p.i[9] + c * p.i[10] + h * p.i[11] + w * p.i[12];
  }
  const float x = p.a[ia];
  float v = x;
  switch (p.i[0]) {
    case 0: v = x + p.b[ib]; break;
    case 1: v = x - p.b[ib]; break;
    case 2: v = x * p.b[ib]; break;
    case 3: v = x / p.b[ib]; break;
    case 4: v = x * p.f[0] + p.f[1]; break;
    case 5: v = expf(x); break;
    case 6: v = x >= 0.f ? x : x * p.f[0]; break;
    case 7: v = 0.5f * x * erfcf(x * -0.70710678118654752f); break;
    case 8: v = fabsf(x); break;
    case 9: v = x > 0.f ? 1.f : x < 0.f ? -1.f : 0.f; break;
    case 10: v = logf(x); break;
    case 11: v = floorf(x); break;
    case 12: v = sinf(x); break;
    case 13: v = rintf(x); break;
    case 14: v = x < p.f[0] ? p.f[0] : x > p.f[1] ? p.f[1] : x; break;
  }
  p.y[g] = v;
}

// Convolution input as a matrix: y[(c, ky, k)][(yo, t)] = x[c][yo * sh - pt + ky][t * s - pl + k * d], 0 outside.
// i: C, H, T, KH, K, Ho, To, stride h, stride w, dilation, pad t, pad l, wide
KERNEL unfold(Args p) {
  const int KH = p.i[3], K = p.i[4], To = p.i[6], L = p.i[5] * To;
  int row, l;
  if (p.i[12]) {  // one row per group in y
    row = blockIdx.y;
    l = GID;
    if (l >= L) return;
  } else {
    const int g = GID;
    if (g >= p.i[0] * KH * K * L) return;
    row = g / L;
    l = g - row * L;
  }
  const int ck = row / K, k = row - ck * K, c = ck / KH, ky = ck - c * KH;
  const int yo = p.i[5] == 1 ? 0 : l / To, t = l - yo * To;
  const int h = yo * p.i[7] - p.i[10] + ky, u = t * p.i[8] - p.i[11] + k * p.i[9];
  const bool in = h >= 0 && h < p.i[1] && u >= 0 && u < p.i[2];
  p.y[(size_t)row * L + l] = in ? p.a[((size_t)c * p.i[1] + h) * p.i[2] + u] : 0.f;
}

// Transposed convolution, second half: sums the products a[(o, ky, k)][(yi, t)] that fall on each output, + bias, act.
// i: O, Hi, Ti, KH, K, Ho, To, stride h, stride w, dilation, pad t, pad l, act, bias given
KERNEL fold(Args p) {
  const int g = GID, Hi = p.i[1], Ti = p.i[2], KH = p.i[3], K = p.i[4], Ho = p.i[5], To = p.i[6];
  if (g >= p.i[0] * Ho * To) return;
  const int oh = g / To, u = g - oh * To, o = oh / Ho, yo = oh - o * Ho;
  float s = p.i[13] ? p.b[o] : 0.f;
  for (int ky = 0; ky < KH; ++ky) {
    const int hh = yo + p.i[10] - ky;
    if (hh < 0 || hh % p.i[7]) continue;
    const int yi = hh / p.i[7];
    if (yi >= Hi) continue;
    for (int k = 0; k < K; ++k) {
      const int uu = u + p.i[11] - k * p.i[9];
      if (uu < 0 || uu % p.i[8]) continue;
      const int t = uu / p.i[8];
      if (t < Ti) s += p.a[((size_t)(o * KH + ky) * K + k) * (Hi * Ti) + yi * Ti + t];
    }
  }
  p.y[g] = activation(p.i[12], p.f[0], s);
}

// two tensors behind each other.  i: rows, na, nb (elements per row)
KERNEL join(Args p) {
  const int g = GID, na = p.i[1], w = na + p.i[2];
  if (g >= p.i[0] * w) return;
  const int r = g / w, j = g - r * w;
  p.y[g] = j < na ? p.a[(size_t)r * na + j] : p.b[(size_t)r * p.i[2] + j - na];
}

// part of every row, zeros outside.  i: rows, elements per input row, first element, elements per output row
KERNEL window(Args p) {
  const int g = GID, wo = p.i[3];
  if (g >= p.i[0] * wo) return;
  const int r = g / wo, j = g - r * wo + p.i[2];
  p.y[g] = j >= 0 && j < p.i[1] ? p.a[(size_t)r * p.i[1] + j] : 0.f;
}

// maximum / sum over the last axis.  i: rows, elements per row, max
KERNEL reduce(Args p) {
  const int g = GID, w = p.i[1];
  if (g >= p.i[0]) return;
  const float* x = p.a + (size_t)g * w;
  float v = p.i[2] ? -__builtin_huge_valf() : 0.f;
  for (int j = 0; j < w; ++j) v = p.i[2] ? fmaxf(v, x[j]) : v + x[j];
  p.y[g] = v;
}

// (x - mean) / sqrt(var + eps) * gamma + beta; one group per set of statistics.
// i: elements per set, their stride, stride between sets, gamma index per element, sets per gamma value (axis 3)
__device__ inline float group_sum(float v, float* s, float* q) {
  s[TID] = v;
  __syncthreads();
  if (TID < 16) {
    float t = 0.f;
    for (int j = 0; j < 16; ++j) t += s[TID * 16 + j];
    q[TID] = t;
  }
  __syncthreads();
  if (TID == 0) {
    float t = 0.f;
    for (int j = 0; j < 16; ++j) t += q[j];
    q[16] = t;
  }
  __syncthreads();
  return q[16];
}
KERNEL norm(Args p) {
  __shared__ float s[256];
  __shared__ float q[17];
  const int n = p.i[0], st = p.i[1], set = blockIdx.x;
  const float* x = p.a + (size_t)set * p.i[2];
  float* y = p.y + (size_t)set * p.i[2];
  float v = 0.f;
  for (int j = TID; j < n; j += 256) v += x[(size_t)j * st];
  const float m = group_sum(v, s, q) / (float)n;
  v = 0.f;
  for (int j = TID; j < n; j += 256) {
    const float d = x[(size_t)j * st] - m;
    v += d * d;
  }
  const float inv = 1.0f / sqrtf(group_sum(v, s, q) / (float)n + p.f[0]);
  for (int j = TID; j < n; j += 256) {
    const int c = p.i[3] ? j : set / p.i[4];
    y[(size_t)j * st] = (x[(size_t)j * st] - m) * inv * p.b[c] + p.c[c];
  }
}

// Recurrent part of the bidirectional GRU; one group per direction, H <= 512.
// a: [T][2 * 3H] input products, b: [2][3H][H], c: [2][6H], y: [T][2][H].  i: T, H
KERNEL gru(Args p) {
  __shared__ float h[512];
  const int T = p.i[0], H = p.i[1], dir = blockIdx.x;
  const float* R = p.b + (size_t)dir * 3 * H * H;
  const float* B = p.c + (size_t)dir * 6 * H;
  for (int j = TID; j < H; j += 256) h[j] = 0.f;
  __syncthreads();
  for (int step = 0; step < T; ++step) {
    const int t = dir ? T - 1 - step : step;
    const float* gi = p.a + ((size_t)t * 2 + dir) * 3 * H;
    float* y = p.y + ((size_t)t * 2 + dir) * H;
    float keep[2];
    int m = 0;
    for (int j = TID; j < H; j += 256, ++m) {
      const float* r0 = R + (size_t)j * H;
      const float* r1 = r0 + (size_t)H * H;
      const float* r2 = r1 + (size_t)H * H;
      float s0 = 0.f, s1 = 0.f, s2 = 0.f;
      int k = 0;
      f4 v0 = 0.f, v1 = 0.f, v2 = 0.f;
      for (; k + 16 <= H; k += 16) {
        f4 w0[4], w1[4], w2[4];
        for (int l = 0; l < 4; ++l) {
          w0[l] = LOAD4(r0 + k + 4 * l);
          w1[l] = LOAD4(r1 + k + 4 * l);
          w2[l] = LOAD4(r2 + k + 4 * l);
        }
        for (int l = 0; l < 4; ++l) {
          const int e = k + 4 * l;
          const f4 hh = {h[e], h[e + 1], h[e + 2], h[e + 3]};
          v0 += w0[l] * hh;
          v1 += w1[l] * hh;
          v2 += w2[l] * hh;
        }
      }
      for (; k < H; ++k) {
        s0 += r0[k] * h[k];
        s1 += r1[k] * h[k];
        s2 += r2[k] * h[k];
      }
      s0 += v0.x + v0.y + v0.z + v0.w;
      s1 += v1.x + v1.y + v1.z + v1.w;
      s2 += v2.x + v2.y + v2.z + v2.w;
      const float z = activation(3, 0.f, gi[j] + B[j] + s0 + B[3 * H + j]);
      const float r = activation(3, 0.f, gi[H + j] + B[H + j] + s1 + B[4 * H + j]);
      const float nn = tanhf(gi[2 * H + j] + B[2 * H + j] + r * (s2 + B[5 * H + j]));
      keep[m] = (1.0f - z) * nn + z * h[j];
    }
    __syncthreads();
    m = 0;
    for (int j = TID; j < H; j += 256, ++m) y[j] = h[j] = keep[m];
    __syncthreads();
  }
}
)KERNEL";

}  // namespace rvcn::rocm
