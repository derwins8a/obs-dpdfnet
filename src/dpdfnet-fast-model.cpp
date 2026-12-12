// SPDX-License-Identifier: GPL-2.0-or-later

#include "dpdfnet-fast-model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define DPDFNET_X86_64 1
#else
#define DPDFNET_X86_64 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DPDFNET_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define DPDFNET_AVX2_TARGET
#endif

namespace {

#ifdef DPDFNET_DEBUG_RMS
void dbg_rms_line(const char *tag, const float *p, size_t n) {
  double s = 0.0;
  float mx = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    s += double(p[i]) * p[i];
    if (std::isfinite(p[i]))
      mx = std::max(mx, std::abs(p[i]));
    else
      mx = std::numeric_limits<float>::infinity();
  }
  std::printf("DBG %-20s rms=%.6e max=%.6e\n", tag, std::sqrt(s / n), mx);
}
#endif

constexpr char kMagic[8] = {'D', 'P', 'D', 'F', '2', 'B', 'I', 'N'};
constexpr uint32_t kVersion = 1;

#ifdef DPDFNET_PROFILE
namespace {
double fast_prof_now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch())
      .count();
}
const char *kFastProfNames[24] = {"preprocess",   "erb_encoder", "dprnn_erb",
                                  "df_encoder",   "dprnn_df",    "emb+gru_dec",
                                  "erb_decoder",  "df_decoder",  "df_op",
                                  "dp_intra_gru", "dp_intra_fc", "dp_inter_erb",
                                  "dp_intra_df",  "dp_inter_df", "dec3",
                                  "dec2",         "gru_r_gemv",  "gru_gates",
                                  "conv_pw",      "conv3x3",     "conv_dw1x3",
                                  "gemm_nt",      "-",           "-"};
struct FastProfData {
  double ms[24] = {};
  long long hops = 0;
  ~FastProfData() {
    if (!hops)
      return;
    std::fprintf(stderr, "\n[fast-profile] %lld hops, mean ms/hop:\n", hops);
    double sum = 0.0;
    for (int i = 0; i < 24; ++i) {
      if (ms[i] == 0.0)
        continue;
      std::fprintf(stderr, "  %-14s %7.3f\n", kFastProfNames[i], ms[i] / hops);
      sum += ms[i] / hops;
    }
    std::fprintf(stderr, "  %-14s %7.3f\n", "sum", sum);
  }
};
FastProfData &fast_prof() {
  static FastProfData data;
  return data;
}
} // namespace
#define PROF_DECL() double prof_t = fast_prof_now_ms()
#define PROF_MARK(i)                                                           \
  do {                                                                         \
    const double n = fast_prof_now_ms();                                       \
    fast_prof().ms[i] += n - prof_t;                                           \
    prof_t = n;                                                                \
  } while (0)
#define PROF_T0() const double prof_tm_ = fast_prof_now_ms()
#define PROF_T1(i) (fast_prof().ms[i] += fast_prof_now_ms() - prof_tm_)
#else
#define PROF_DECL()                                                            \
  do {                                                                         \
  } while (0)
#define PROF_MARK(i)                                                           \
  do {                                                                         \
  } while (0)
#define PROF_T0()                                                              \
  do {                                                                         \
  } while (0)
#define PROF_T1(i)                                                             \
  do {                                                                         \
  } while (0)
#endif

#if DPDFNET_X86_64
bool cpu_has_avx2_fma() {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif defined(_MSC_VER)
  int cpu[4] = {};
  __cpuid(cpu, 1);
  const bool osxsave = (cpu[2] & (1 << 27)) != 0;
  const bool avx = (cpu[2] & (1 << 28)) != 0;
  const bool fma = (cpu[2] & (1 << 12)) != 0;
  if (!osxsave || !avx || !fma)
    return false;
  const unsigned long long xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6u) != 0x6u)
    return false;
  __cpuid(cpu, 7);
  return (cpu[1] & (1 << 5)) != 0; // AVX2
#else
  return false;
#endif
}
#endif // DPDFNET_X86_64

template <typename T> T read_pod(std::ifstream &in) {
  T val{};
  in.read(reinterpret_cast<char *>(&val), sizeof(T));
  if (!in)
    throw std::runtime_error("Unexpected EOF reading .fbin header");
  return val;
}

std::vector<float> read_tensor(std::ifstream &in) {
  const uint64_t count = read_pod<uint64_t>(in);
  std::vector<float> data(static_cast<size_t>(count));
  if (count > 0) {
    in.read(reinterpret_cast<char *>(data.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!in)
      throw std::runtime_error("Unexpected EOF reading .fbin tensor");
  }
  return data;
}

// ---------- Portable scalar kernels ----------

inline float sigmoid_scalar(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

void gemv_scalar(const float *W, const float *x, float *y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float *wr = W + r * cols;
    float s = 0.0f;
    for (int c = 0; c < cols; ++c)
      s += wr[c] * x[c];
    y[r] = s;
  }
}

// Weights are stored as unsigned 7-bit values (w + 64) so that
// vpmaddubsw(u8, s8) never saturates: 127 * 127 * 2 < 32767. The +64 bias is
// removed with one scalar term per output vector (64 * sum of activations).
void gemv_int8_scalar(const int8_t *W, const float *scales, const float *x,
                      float *y, int rows, int cols) {
  float xmax = 0.0f;
  for (int c = 0; c < cols; ++c)
    xmax = std::max(xmax, std::abs(x[c]));
  const float inv = xmax > 0.0f ? 127.0f / xmax : 0.0f;
  const float xs = xmax > 0.0f ? xmax / 127.0f : 1.0f;
  std::vector<int8_t> xq(static_cast<size_t>(cols));
  int32_t xsum = 0;
  for (int c = 0; c < cols; ++c) {
    long q = static_cast<long>(std::lround(x[c] * inv));
    q = std::clamp(q, -127L, 127L);
    xq[static_cast<size_t>(c)] = static_cast<int8_t>(q);
    xsum += static_cast<int32_t>(q);
  }
  const int32_t bias = 64 * xsum;
  for (int r = 0; r < rows; ++r) {
    const int8_t *wr = W + r * cols;
    int32_t dot = 0;
    for (int c = 0; c < cols; ++c)
      dot += static_cast<int32_t>(wr[c]) * static_cast<int32_t>(xq[c]);
    y[r] = static_cast<float>(dot - bias) * scales[r] * xs;
  }
}

// ---------- AVX2 + FMA kernels ----------

#if DPDFNET_X86_64

DPDFNET_AVX2_TARGET inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

DPDFNET_AVX2_TARGET inline __m256 fast_exp256(__m256 x) {
  x = _mm256_max_ps(_mm256_set1_ps(-88.0f),
                    _mm256_min_ps(_mm256_set1_ps(88.0f), x));
  const __m256 log2e = _mm256_set1_ps(1.44269504089f);
  const __m256 c1 = _mm256_set1_ps(0.693359375f);
  const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
  __m256 fx = _mm256_round_ps(
      _mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 z = _mm256_fnmadd_ps(fx, c1, x);
  z = _mm256_fnmadd_ps(fx, c2, z);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(5.0000001201e-1f));
  __m256 z2 = _mm256_mul_ps(z, z);
  p = _mm256_fmadd_ps(p, z2, z);
  p = _mm256_add_ps(p, _mm256_set1_ps(1.0f));
  __m256i emm0 = _mm256_cvttps_epi32(fx);
  emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
  emm0 = _mm256_slli_epi32(emm0, 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(emm0));
}

DPDFNET_AVX2_TARGET inline __m256 fast_sigmoid256(__m256 x) {
  __m256 e = fast_exp256(_mm256_sub_ps(_mm256_setzero_ps(), x));
  return _mm256_div_ps(_mm256_set1_ps(1.0f),
                       _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

DPDFNET_AVX2_TARGET inline __m256 fast_tanh256(__m256 x) {
  __m256 e2 = fast_exp256(_mm256_mul_ps(_mm256_set1_ps(-2.0f), x));
  return _mm256_div_ps(_mm256_sub_ps(_mm256_set1_ps(1.0f), e2),
                       _mm256_add_ps(_mm256_set1_ps(1.0f), e2));
}

DPDFNET_AVX2_TARGET void gemv_avx2(const float *W, const float *x, float *y,
                                   int rows, int cols) {
  int r = 0;
  for (; r + 7 < rows; r += 8) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
    __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 7 < cols; c += 8) {
      __m256 xv = _mm256_loadu_ps(x + c);
      s0 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 0) * cols + c), xv, s0);
      s1 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 1) * cols + c), xv, s1);
      s2 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 2) * cols + c), xv, s2);
      s3 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 3) * cols + c), xv, s3);
      s4 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 4) * cols + c), xv, s4);
      s5 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 5) * cols + c), xv, s5);
      s6 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 6) * cols + c), xv, s6);
      s7 = _mm256_fmadd_ps(_mm256_loadu_ps(W + (r + 7) * cols + c), xv, s7);
    }
    float tail[8] = {0};
    for (; c < cols; ++c) {
      const float xc = x[c];
      for (int k = 0; k < 8; ++k)
        tail[k] += W[(r + k) * cols + c] * xc;
    }
    y[r + 0] = hsum256(s0) + tail[0];
    y[r + 1] = hsum256(s1) + tail[1];
    y[r + 2] = hsum256(s2) + tail[2];
    y[r + 3] = hsum256(s3) + tail[3];
    y[r + 4] = hsum256(s4) + tail[4];
    y[r + 5] = hsum256(s5) + tail[5];
    y[r + 6] = hsum256(s6) + tail[6];
    y[r + 7] = hsum256(s7) + tail[7];
  }
  for (; r < rows; ++r) {
    __m256 s = _mm256_setzero_ps();
    int c = 0;
    for (; c + 7 < cols; c += 8)
      s = _mm256_fmadd_ps(_mm256_loadu_ps(W + r * cols + c),
                          _mm256_loadu_ps(x + c), s);
    float acc = hsum256(s);
    for (; c < cols; ++c)
      acc += W[r * cols + c] * x[c];
    y[r] = acc;
  }
}

DPDFNET_AVX2_TARGET void gemm_nt_avx2(const float *A, const float *B, float *C,
                                      int M, int N, int K) {
  PROF_T0();
  int m = 0;
  for (; m + 3 < M; m += 4) {
    const float *a0 = A + (m + 0) * K;
    const float *a1 = A + (m + 1) * K;
    const float *a2 = A + (m + 2) * K;
    const float *a3 = A + (m + 3) * K;
    int n = 0;
    for (; n + 1 < N; n += 2) {
      const float *b0 = B + (n + 0) * K;
      const float *b1 = B + (n + 1) * K;
      __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
      __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
      __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
      __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
      for (int k = 0; k < K; k += 8) {
        __m256 vb0 = _mm256_loadu_ps(b0 + k);
        __m256 vb1 = _mm256_loadu_ps(b1 + k);
        __m256 va0 = _mm256_loadu_ps(a0 + k);
        __m256 va1 = _mm256_loadu_ps(a1 + k);
        __m256 va2 = _mm256_loadu_ps(a2 + k);
        __m256 va3 = _mm256_loadu_ps(a3 + k);
        c00 = _mm256_fmadd_ps(va0, vb0, c00);
        c01 = _mm256_fmadd_ps(va0, vb1, c01);
        c10 = _mm256_fmadd_ps(va1, vb0, c10);
        c11 = _mm256_fmadd_ps(va1, vb1, c11);
        c20 = _mm256_fmadd_ps(va2, vb0, c20);
        c21 = _mm256_fmadd_ps(va2, vb1, c21);
        c30 = _mm256_fmadd_ps(va3, vb0, c30);
        c31 = _mm256_fmadd_ps(va3, vb1, c31);
      }
      C[(m + 0) * N + n + 0] = hsum256(c00);
      C[(m + 0) * N + n + 1] = hsum256(c01);
      C[(m + 1) * N + n + 0] = hsum256(c10);
      C[(m + 1) * N + n + 1] = hsum256(c11);
      C[(m + 2) * N + n + 0] = hsum256(c20);
      C[(m + 2) * N + n + 1] = hsum256(c21);
      C[(m + 3) * N + n + 0] = hsum256(c30);
      C[(m + 3) * N + n + 1] = hsum256(c31);
    }
    for (; n < N; ++n) {
      const float *b0 = B + n * K;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
      __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      for (int k = 0; k < K; k += 8) {
        __m256 vb = _mm256_loadu_ps(b0 + k);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + k), vb, c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + k), vb, c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + k), vb, c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + k), vb, c3);
      }
      C[(m + 0) * N + n] = hsum256(c0);
      C[(m + 1) * N + n] = hsum256(c1);
      C[(m + 2) * N + n] = hsum256(c2);
      C[(m + 3) * N + n] = hsum256(c3);
    }
  }
  for (; m < M; ++m)
    gemv_avx2(B, A + m * K, C + m * N, N, K);
  PROF_T1(21);
}

DPDFNET_AVX2_TARGET inline int32_t hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

DPDFNET_AVX2_TARGET void gemv_int8_avx2(const int8_t *W, const float *scales,
                                        const float *x, float *y, int rows,
                                        int cols) {
  // One scale for the activation vector, rounded to 8 bits.
  float xmax = 0.0f;
  for (int c = 0; c < cols; ++c)
    xmax = std::max(xmax, std::abs(x[c]));
  const float inv = xmax > 0.0f ? 127.0f / xmax : 0.0f;
  const float xs = xmax > 0.0f ? xmax / 127.0f : 1.0f;
  alignas(32) int8_t xq[1024];
  alignas(32) int32_t xi[1024];
  if (cols > 1024)
    return gemv_int8_scalar(W, scales, x, y, rows, cols);
  const __m256 vinv = _mm256_set1_ps(inv);
  const __m256i lo = _mm256_set1_epi32(-127);
  const __m256i hi = _mm256_set1_epi32(127);
  int c = 0;
  for (; c + 7 < cols; c += 8) {
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), vinv));
    q = _mm256_min_epi32(_mm256_max_epi32(q, lo), hi);
    _mm256_store_si256(reinterpret_cast<__m256i *>(xi + c), q);
  }
  for (; c < cols; ++c)
    xi[c] = static_cast<int32_t>(std::lrint(x[c] * inv));
  int32_t xsum = 0;
  for (c = 0; c < cols; ++c) {
    xq[c] = static_cast<int8_t>(xi[c]);
    xsum += xi[c];
  }
  const int32_t bias = 64 * xsum;
  const int full = cols & ~31;
  const __m256i ones = _mm256_set1_epi16(1);
  for (int r = 0; r < rows; ++r) {
    const int8_t *wr = W + r * cols;
    __m256i acc = _mm256_setzero_si256();
    for (int block = 0; block < full; block += 32) {
      const __m256i wv =
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + block));
      const __m256i av =
          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + block));
      acc = _mm256_add_epi32(
          acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, av), ones));
    }
    int32_t dot = hsum_epi32(acc);
    for (int tail = full; tail < cols; ++tail)
      dot += static_cast<int32_t>(wr[tail]) * static_cast<int32_t>(xq[tail]);
    y[r] = static_cast<float>(dot - bias) * scales[r] * xs;
  }
}

DPDFNET_AVX2_TARGET void gru_step_avx2(const float *wx, const float *b_ih,
                                       const float *R, const float *b_hh,
                                       float *h, float *rh, int H) {
#ifdef DPDFNET_PROFILE
  double prof_tm = fast_prof_now_ms();
#endif
  gemv_avx2(R, h, rh, 3 * H, H);
#ifdef DPDFNET_PROFILE
  {
    const double n = fast_prof_now_ms();
    fast_prof().ms[16] += n - prof_tm;
    prof_tm = n;
  }
#endif
  for (int i = 0; i < H; i += 8) {
    __m256 zv = fast_sigmoid256(_mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(wx + i), _mm256_loadu_ps(b_ih + i)),
        _mm256_add_ps(_mm256_loadu_ps(rh + i), _mm256_loadu_ps(b_hh + i))));
    __m256 rv = fast_sigmoid256(_mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(wx + H + i),
                      _mm256_loadu_ps(b_ih + H + i)),
        _mm256_add_ps(_mm256_loadu_ps(rh + H + i),
                      _mm256_loadu_ps(b_hh + H + i))));
    __m256 nv = fast_tanh256(_mm256_fmadd_ps(
        rv,
        _mm256_add_ps(_mm256_loadu_ps(rh + 2 * H + i),
                      _mm256_loadu_ps(b_hh + 2 * H + i)),
        _mm256_add_ps(_mm256_loadu_ps(wx + 2 * H + i),
                      _mm256_loadu_ps(b_ih + 2 * H + i))));
    __m256 hv = _mm256_loadu_ps(h + i);
    hv = _mm256_fmadd_ps(zv, _mm256_sub_ps(hv, nv), nv);
    _mm256_storeu_ps(h + i, hv);
  }
#ifdef DPDFNET_PROFILE
  fast_prof().ms[17] += fast_prof_now_ms() - prof_tm;
#endif
}

DPDFNET_AVX2_TARGET void gru_step_int8_avx2(const float *wx, const float *b_ih,
                                            const int8_t *R_q,
                                            const float *R_scale,
                                            const float *b_hh, float *h,
                                            float *rh, int H) {
  gemv_int8_avx2(R_q, R_scale, h, rh, 3 * H, H);
  for (int i = 0; i < H; i += 8) {
    __m256 zv = fast_sigmoid256(_mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(wx + i), _mm256_loadu_ps(b_ih + i)),
        _mm256_add_ps(_mm256_loadu_ps(rh + i), _mm256_loadu_ps(b_hh + i))));
    __m256 rv = fast_sigmoid256(_mm256_add_ps(
        _mm256_add_ps(_mm256_loadu_ps(wx + H + i),
                      _mm256_loadu_ps(b_ih + H + i)),
        _mm256_add_ps(_mm256_loadu_ps(rh + H + i),
                      _mm256_loadu_ps(b_hh + H + i))));
    __m256 nv = fast_tanh256(_mm256_fmadd_ps(
        rv,
        _mm256_add_ps(_mm256_loadu_ps(rh + 2 * H + i),
                      _mm256_loadu_ps(b_hh + 2 * H + i)),
        _mm256_add_ps(_mm256_loadu_ps(wx + 2 * H + i),
                      _mm256_loadu_ps(b_ih + 2 * H + i))));
    __m256 hv = _mm256_loadu_ps(h + i);
    hv = _mm256_fmadd_ps(zv, _mm256_sub_ps(hv, nv), nv);
    _mm256_storeu_ps(h + i, hv);
  }
}

#endif // DPDFNET_X86_64

void gru_step_scalar(const float *wx, const float *b_ih, const float *R,
                     const float *b_hh, float *h, float *rh, int H) {
  gemv_scalar(R, h, rh, 3 * H, H);
  for (int i = 0; i < H; ++i) {
    const float z = sigmoid_scalar(wx[i] + b_ih[i] + rh[i] + b_hh[i]);
    const float r =
        sigmoid_scalar(wx[H + i] + b_ih[H + i] + rh[H + i] + b_hh[H + i]);
    const float n = std::tanh(wx[2 * H + i] + b_ih[2 * H + i] +
                              r * (rh[2 * H + i] + b_hh[2 * H + i]));
    h[i] = (1.0f - z) * n + z * h[i];
  }
}

void gru_step_int8_scalar(const float *wx, const float *b_ih, const int8_t *R_q,
                          const float *R_scale, const float *b_hh, float *h,
                          float *rh, int H) {
  gemv_int8_scalar(R_q, R_scale, h, rh, 3 * H, H);
  for (int i = 0; i < H; ++i) {
    const float z = sigmoid_scalar(wx[i] + b_ih[i] + rh[i] + b_hh[i]);
    const float r =
        sigmoid_scalar(wx[H + i] + b_ih[H + i] + rh[H + i] + b_hh[H + i]);
    const float n = std::tanh(wx[2 * H + i] + b_ih[2 * H + i] +
                              r * (rh[2 * H + i] + b_hh[2 * H + i]));
    h[i] = (1.0f - z) * n + z * h[i];
  }
}

// 7-bit weights biased by +64 so vpmaddubsw stays inside int16 (W7A8).
void quantize_rows_int8(const std::vector<float> &src, int rows, int cols,
                        std::vector<int8_t> &dst, std::vector<float> &scales) {
  dst.resize(static_cast<size_t>(rows) * cols);
  scales.resize(static_cast<size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    const float *row = src.data() + r * cols;
    float max_abs = 0.0f;
    for (int c = 0; c < cols; ++c)
      max_abs = std::max(max_abs, std::abs(row[c]));
    const float scale = max_abs > 0.0f ? max_abs / 63.0f : 1.0f;
    const float inv = max_abs > 0.0f ? 63.0f / max_abs : 0.0f;
    scales[r] = scale;
    int8_t *qrow = dst.data() + r * cols;
    for (int c = 0; c < cols; ++c) {
      int q = static_cast<int>(std::lround(row[c] * inv));
      q = std::clamp(q, -63, 63);
      qrow[c] = static_cast<int8_t>(q + 64);
    }
  }
}

void layer_norm(const float *x, const float *gamma, const float *beta,
                float *y, int rows, int dim, float eps = 1e-5f) {
  for (int r = 0; r < rows; ++r) {
    const float *xr = x + r * dim;
    float *yr = y + r * dim;
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i)
      mean += xr[i];
    mean /= static_cast<float>(dim);
    float var = 0.0f;
    for (int i = 0; i < dim; ++i) {
      const float d = xr[i] - mean;
      var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
    for (int i = 0; i < dim; ++i)
      yr[i] = (xr[i] - mean) * inv_std * gamma[i] + beta[i];
  }
}

#if DPDFNET_X86_64
// Four output channels by two 8-wide columns: one x load feeds four FMAs per
// accumulator pair, which keeps the kernel FMA-bound instead of load-bound.
DPDFNET_AVX2_TARGET void conv_pw_avx2(const float *x, const float *w,
                                      const float *b, float *y, int in_c,
                                      int out_c, int width, bool relu) {
  PROF_T0();
  int oc = 0;
  for (; oc + 3 < out_c; oc += 4) {
    const float *w0 = w + (oc + 0) * in_c;
    const float *w1 = w + (oc + 1) * in_c;
    const float *w2 = w + (oc + 2) * in_c;
    const float *w3 = w + (oc + 3) * in_c;
    float *y0 = y + (oc + 0) * width;
    float *y1 = y + (oc + 1) * width;
    float *y2 = y + (oc + 2) * width;
    float *y3 = y + (oc + 3) * width;
    const __m256 b0 = _mm256_set1_ps(b[oc + 0]);
    const __m256 b1 = _mm256_set1_ps(b[oc + 1]);
    const __m256 b2 = _mm256_set1_ps(b[oc + 2]);
    const __m256 b3 = _mm256_set1_ps(b[oc + 3]);
    int i = 0;
    for (; i + 15 < width; i += 16) {
      __m256 c00 = b0, c01 = b0, c10 = b1, c11 = b1;
      __m256 c20 = b2, c21 = b2, c30 = b3, c31 = b3;
      for (int ic = 0; ic < in_c; ++ic) {
        const __m256 xa = _mm256_loadu_ps(x + ic * width + i);
        const __m256 xb = _mm256_loadu_ps(x + ic * width + i + 8);
        {
          const __m256 t = _mm256_set1_ps(w0[ic]);
          c00 = _mm256_fmadd_ps(t, xa, c00);
          c01 = _mm256_fmadd_ps(t, xb, c01);
        }
        {
          const __m256 t = _mm256_set1_ps(w1[ic]);
          c10 = _mm256_fmadd_ps(t, xa, c10);
          c11 = _mm256_fmadd_ps(t, xb, c11);
        }
        {
          const __m256 t = _mm256_set1_ps(w2[ic]);
          c20 = _mm256_fmadd_ps(t, xa, c20);
          c21 = _mm256_fmadd_ps(t, xb, c21);
        }
        {
          const __m256 t = _mm256_set1_ps(w3[ic]);
          c30 = _mm256_fmadd_ps(t, xa, c30);
          c31 = _mm256_fmadd_ps(t, xb, c31);
        }
      }
      if (relu) {
        const __m256 z = _mm256_setzero_ps();
        c00 = _mm256_max_ps(c00, z); c01 = _mm256_max_ps(c01, z);
        c10 = _mm256_max_ps(c10, z); c11 = _mm256_max_ps(c11, z);
        c20 = _mm256_max_ps(c20, z); c21 = _mm256_max_ps(c21, z);
        c30 = _mm256_max_ps(c30, z); c31 = _mm256_max_ps(c31, z);
      }
      _mm256_storeu_ps(y0 + i, c00);
      _mm256_storeu_ps(y0 + i + 8, c01);
      _mm256_storeu_ps(y1 + i, c10);
      _mm256_storeu_ps(y1 + i + 8, c11);
      _mm256_storeu_ps(y2 + i, c20);
      _mm256_storeu_ps(y2 + i + 8, c21);
      _mm256_storeu_ps(y3 + i, c30);
      _mm256_storeu_ps(y3 + i + 8, c31);
    }
    for (; i + 7 < width; i += 8) {
      __m256 c0 = b0, c1 = b1, c2 = b2, c3 = b3;
      for (int ic = 0; ic < in_c; ++ic) {
        const __m256 xa = _mm256_loadu_ps(x + ic * width + i);
        c0 = _mm256_fmadd_ps(_mm256_set1_ps(w0[ic]), xa, c0);
        c1 = _mm256_fmadd_ps(_mm256_set1_ps(w1[ic]), xa, c1);
        c2 = _mm256_fmadd_ps(_mm256_set1_ps(w2[ic]), xa, c2);
        c3 = _mm256_fmadd_ps(_mm256_set1_ps(w3[ic]), xa, c3);
      }
      if (relu) {
        const __m256 z = _mm256_setzero_ps();
        c0 = _mm256_max_ps(c0, z);
        c1 = _mm256_max_ps(c1, z);
        c2 = _mm256_max_ps(c2, z);
        c3 = _mm256_max_ps(c3, z);
      }
      _mm256_storeu_ps(y0 + i, c0);
      _mm256_storeu_ps(y1 + i, c1);
      _mm256_storeu_ps(y2 + i, c2);
      _mm256_storeu_ps(y3 + i, c3);
    }
    for (; i < width; ++i) {
      float a0 = b[oc + 0], a1 = b[oc + 1], a2 = b[oc + 2], a3 = b[oc + 3];
      for (int ic = 0; ic < in_c; ++ic) {
        const float xv = x[ic * width + i];
        a0 += w0[ic] * xv;
        a1 += w1[ic] * xv;
        a2 += w2[ic] * xv;
        a3 += w3[ic] * xv;
      }
      y0[i] = (relu && a0 < 0.0f) ? 0.0f : a0;
      y1[i] = (relu && a1 < 0.0f) ? 0.0f : a1;
      y2[i] = (relu && a2 < 0.0f) ? 0.0f : a2;
      y3[i] = (relu && a3 < 0.0f) ? 0.0f : a3;
    }
  }
  for (; oc < out_c; ++oc) {
    const float *w_oc =
        w + static_cast<size_t>(oc) * static_cast<size_t>(in_c);
    float *y_oc = y + static_cast<size_t>(oc) * static_cast<size_t>(width);
    const __m256 bv = _mm256_set1_ps(b[oc]);
    int i = 0;
    for (; i + 7 < width; i += 8) {
      __m256 acc = bv;
      for (int ic = 0; ic < in_c; ++ic)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w_oc[ic]),
                              _mm256_loadu_ps(x + ic * width + i), acc);
      if (relu)
        acc = _mm256_max_ps(acc, _mm256_setzero_ps());
      _mm256_storeu_ps(y_oc + i, acc);
    }
    for (; i < width; ++i) {
      float acc = b[oc];
      for (int ic = 0; ic < in_c; ++ic)
        acc += w_oc[ic] * x[ic * width + i];
      y_oc[i] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
  }
  PROF_T1(18);
}

// One output sample of the 3x3 (three time taps) convolution, scalar.
inline float conv_3x3_t3_at(const float *x, const float *w, int in_c, int oc,
                            int width, int i) {
  float acc = 0.0f;
  for (int ic = 0; ic < in_c; ++ic) {
    const float *wic = w + (oc * in_c + ic) * 9;
    for (int kh = 0; kh < 3; ++kh) {
      const float *xk = x + (ic * 3 + kh) * width;
      acc += wic[kh * 3 + 0] * (i > 0 ? xk[i - 1] : 0.0f) +
             wic[kh * 3 + 1] * xk[i] +
             wic[kh * 3 + 2] * (i + 1 < width ? xk[i + 1] : 0.0f);
    }
  }
  return acc;
}

DPDFNET_AVX2_TARGET void conv_3x3_t3_avx2(const float *x, const float *w,
                                          const float *b, float *y, int in_c,
                                          int out_c, int width, bool relu) {
  for (int oc = 0; oc < out_c; ++oc) {
    float *yc = y + oc * width;
    {
      const float v = b[oc] + conv_3x3_t3_at(x, w, in_c, oc, width, 0);
      yc[0] = (relu && v < 0.0f) ? 0.0f : v;
    }
    int i = 1;
    for (; i + 8 <= width - 1; i += 8) {
      __m256 acc = _mm256_set1_ps(b[oc]);
      for (int ic = 0; ic < in_c; ++ic) {
        const float *wic = w + (oc * in_c + ic) * 9;
        for (int kh = 0; kh < 3; ++kh) {
          const float *xk = x + (ic * 3 + kh) * width;
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wic[kh * 3 + 0]),
                                _mm256_loadu_ps(xk + i - 1), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wic[kh * 3 + 1]),
                                _mm256_loadu_ps(xk + i), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wic[kh * 3 + 2]),
                                _mm256_loadu_ps(xk + i + 1), acc);
        }
      }
      if (relu)
        acc = _mm256_max_ps(acc, _mm256_setzero_ps());
      _mm256_storeu_ps(yc + i, acc);
    }
    for (; i < width; ++i) {
      float v = b[oc] + conv_3x3_t3_at(x, w, in_c, oc, width, i);
      yc[i] = (relu && v < 0.0f) ? 0.0f : v;
    }
  }
}

DPDFNET_AVX2_TARGET void conv_dw_1x1_avx2(const float *x, const float *w,
                                          const float *b, float *y,
                                          int channels, int width, bool relu) {
  const __m256 z = _mm256_setzero_ps();
  for (int c = 0; c < channels; ++c) {
    const float *xc = x + c * width;
    float *yc = y + c * width;
    const __m256 wv = _mm256_set1_ps(w[c]);
    const __m256 bv = _mm256_set1_ps(b[c]);
    int i = 0;
    for (; i + 7 < width; i += 8) {
      __m256 v = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xc + i), bv);
      if (relu)
        v = _mm256_max_ps(v, z);
      _mm256_storeu_ps(yc + i, v);
    }
    for (; i < width; ++i) {
      const float v = xc[i] * w[c] + b[c];
      yc[i] = (relu && v < 0.0f) ? 0.0f : v;
    }
  }
}

// conv0_out: [1, 64, 1, 3], pad_w = 1 -> one mask value per time slot.
DPDFNET_AVX2_TARGET void mask_conv0_out_avx2(const float *x, const float *w,
                                             float bias, float *mask,
                                             int channels, int width) {
  mask[0] = bias;
  mask[width - 1] = bias;
  for (int ic = 0; ic < channels; ++ic) {
    const float *xc = x + ic * width;
    const float *wc = w + ic * 3;
    mask[0] += wc[1] * xc[0] + wc[2] * xc[1];
    mask[width - 1] += wc[0] * xc[width - 2] + wc[1] * xc[width - 1];
  }
  int i = 1;
  for (; i + 8 <= width - 1; i += 8) {
    __m256 acc = _mm256_set1_ps(bias);
    for (int ic = 0; ic < channels; ++ic) {
      const float *xc = x + ic * width;
      const float *wc = w + ic * 3;
      acc = _mm256_fmadd_ps(_mm256_set1_ps(wc[0]),
                            _mm256_loadu_ps(xc + i - 1), acc);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(wc[1]),
                            _mm256_loadu_ps(xc + i), acc);
      acc = _mm256_fmadd_ps(_mm256_set1_ps(wc[2]),
                            _mm256_loadu_ps(xc + i + 1), acc);
    }
    _mm256_storeu_ps(mask + i, acc);
  }
  for (; i < width - 1; ++i) {
    float v = bias;
    for (int ic = 0; ic < channels; ++ic) {
      const float *xc = x + ic * width;
      const float *wc = w + ic * 3;
      v += wc[0] * xc[i - 1] + wc[1] * xc[i] + wc[2] * xc[i + 1];
    }
    mask[i] = v;
  }
}

// df_convp_0: Conv(64->10, 5x1, group=2) over 96 bins.
DPDFNET_AVX2_TARGET void df_convp0_avx2(const float *x, const float *w,
                                        float *y, int groups, int out_per_g,
                                        int in_per_g, int taps, int width) {
  for (int g = 0; g < groups; ++g) {
    for (int oc = 0; oc < out_per_g; ++oc) {
      const int oc_abs = g * out_per_g + oc;
      float *yo = y + oc_abs * width;
      int f = 0;
      for (; f + 7 < width; f += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int ic = 0; ic < in_per_g; ++ic) {
          const int ic_abs = g * in_per_g + ic;
          const float *wc = w + (oc_abs * in_per_g + ic) * taps;
          for (int t = 0; t < taps; ++t)
            acc = _mm256_fmadd_ps(
                _mm256_set1_ps(wc[t]),
                _mm256_loadu_ps(x + (ic_abs * taps + t) * width + f), acc);
        }
        _mm256_storeu_ps(yo + f, acc);
      }
      for (; f < width; ++f) {
        float acc = 0.0f;
        for (int ic = 0; ic < in_per_g; ++ic) {
          const int ic_abs = g * in_per_g + ic;
          const float *wc = w + (oc_abs * in_per_g + ic) * taps;
          for (int t = 0; t < taps; ++t)
            acc += wc[t] * x[(ic_abs * taps + t) * width + f];
        }
        yo[f] = acc;
      }
    }
  }
}
#endif

// Conv2d for 1x1 pointwise: input [in_c, W], weight [out_c, in_c], output [out_c, W]
void conv_pw(const float *x, const float *w, const float *b, float *y,
             int in_c, int out_c, int width, bool relu, bool avx2) {
#if DPDFNET_X86_64
  if (avx2 && width % 8 == 0) {
    conv_pw_avx2(x, w, b, y, in_c, out_c, width, relu);
    return;
  }
#else
  (void)avx2;
#endif
  for (int oc = 0; oc < out_c; ++oc) {
    const float *w_oc = w + oc * in_c;
    float *y_oc = y + oc * width;
    for (int i = 0; i < width; ++i) {
      float acc = b[oc];
      for (int ic = 0; ic < in_c; ++ic)
        acc += w_oc[ic] * x[ic * width + i];
      y_oc[i] = (relu && acc < 0.0f) ? 0.0f : acc;
    }
  }
}

// Depthwise 1x3 conv with pad_w=1, stride_w=stride
void conv_dw_1x3(const float *x, const float *w, float *y, int channels,
                 int in_w, int stride_w) {
  PROF_T0();
  const int out_w = (in_w + 2 - 3) / stride_w + 1;
  for (int c = 0; c < channels; ++c) {
    const float *xc = x + c * in_w;
    const float *wc = w + c * 3;
    float *yc = y + c * out_w;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2];
    for (int ow = 0; ow < out_w; ++ow) {
      const int iw = ow * stride_w - 1;
      float acc = w1 * xc[iw + 1];
      if (iw >= 0)
        acc += w0 * xc[iw];
      if (iw + 2 < in_w)
        acc += w2 * xc[iw + 2];
      yc[ow] = acc;
    }
  }
  PROF_T1(20);
}

// Depthwise 1x1 conv (scale + bias)
void conv_dw_1x1(const float *x, const float *w, const float *b, float *y,
                 int channels, int width, bool relu, bool avx2) {
#if DPDFNET_X86_64
  if (avx2 && width % 8 == 0) {
    conv_dw_1x1_avx2(x, w, b, y, channels, width, relu);
    return;
  }
#else
  (void)avx2;
#endif
  for (int c = 0; c < channels; ++c) {
    const float *xc = x + c * width;
    float *yc = y + c * width;
    const float wc = w[c], bc = b[c];
    for (int i = 0; i < width; ++i) {
      const float v = xc[i] * wc + bc;
      yc[i] = (relu && v < 0.0f) ? 0.0f : v;
    }
  }
}

// 3x3 conv with H=3 -> 1, pad_w=1, stride=1
void conv_3x3_t3(const float *x, const float *w, const float *b, float *y,
                 int in_c, int out_c, int width, bool relu, bool avx2) {
  PROF_T0();
#if DPDFNET_X86_64
  if (avx2 && width % 8 == 0) {
    conv_3x3_t3_avx2(x, w, b, y, in_c, out_c, width, relu);
    PROF_T1(19);
    return;
  }
#else
  (void)avx2;
#endif
  for (int oc = 0; oc < out_c; ++oc) {
    float *yc = y + oc * width;
    std::fill_n(yc, width, b[oc]);
    for (int ic = 0; ic < in_c; ++ic) {
      const float *wic = w + (oc * in_c + ic) * 9;
      for (int kh = 0; kh < 3; ++kh) {
        const float *xk = x + (ic * 3 + kh) * width;
        const float k0 = wic[kh * 3 + 0];
        const float k1 = wic[kh * 3 + 1];
        const float k2 = wic[kh * 3 + 2];
        yc[0] += k1 * xk[0] + k2 * xk[1];
        for (int i = 1; i + 1 < width; ++i)
          yc[i] += k0 * xk[i - 1] + k1 * xk[i] + k2 * xk[i + 1];
        yc[width - 1] += k0 * xk[width - 2] + k1 * xk[width - 1];
      }
    }
    if (relu) {
      for (int i = 0; i < width; ++i)
        if (yc[i] < 0.0f)
          yc[i] = 0.0f;
    }
  }
  PROF_T1(19);
}

} // namespace

bool DpdfnetFastModel::is_supported_fbin(const std::filesystem::path &fbin_path) {
  std::ifstream in(fbin_path, std::ios::binary);
  if (!in)
    return false;
  char magic[8]{};
  in.read(magic, 8);
  if (!in || std::memcmp(magic, kMagic, 8) != 0)
    return false;
  const uint32_t ver = read_pod<uint32_t>(in);
  return ver == kVersion;
}

DpdfnetFastModel::DpdfnetFastModel(const std::filesystem::path &fbin_path,
                                   bool quantize_h256_int8)
    : DpdfnetInference(fbin_path, DpdfnetBackend::Onnx) {
  int8_ = quantize_h256_int8;
  std::ifstream in(fbin_path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open .fbin model: " + fbin_path.u8string());

  char magic[8]{};
  in.read(magic, 8);
  if (!in || std::memcmp(magic, kMagic, 8) != 0)
    throw std::runtime_error("Invalid .fbin magic");

  const uint32_t ver = read_pod<uint32_t>(in);
  if (ver != kVersion)
    throw std::runtime_error("Unsupported .fbin version");

  sample_rate_ = static_cast<int>(read_pod<uint32_t>(in));
  n_fft_ = static_cast<int>(read_pod<uint32_t>(in));
  hop_size_ = static_cast<int>(read_pod<uint32_t>(in));
  freq_bins_ = static_cast<int>(read_pod<uint32_t>(in));
  output_delay_hops_ = static_cast<int>(read_pod<uint32_t>(in));
  const int state_size = static_cast<int>(read_pod<uint32_t>(in));
  const uint32_t num_tensors = read_pod<uint32_t>(in);
  wnorm_ = read_pod<float>(in);
  inv_wnorm_ = read_pod<float>(in);
  profile_ = "dpdfnet2_48khz_hr";
  name_ = "dpdfnet2_48khz_hr";

  initial_state_.assign(static_cast<size_t>(state_size), 0.0f);
  in.read(reinterpret_cast<char *>(initial_state_.data()),
          static_cast<std::streamsize>(481 * sizeof(float)));
  in.read(reinterpret_cast<char *>(initial_state_.data() + 481),
          static_cast<std::streamsize>(96 * sizeof(float)));
  if (!in)
    throw std::runtime_error("Unexpected EOF reading .fbin norm inits");

  auto load_conv = [&](ConvWeights &c, int out_c, int in_c, int kh, int kw,
                       int groups, int stride_w, int pad_w, bool has_bias) {
    c.out_c = out_c;
    c.in_c = in_c;
    c.kh = kh;
    c.kw = kw;
    c.groups = groups;
    c.stride_w = stride_w;
    c.pad_w = pad_w;
    c.W = read_tensor(in);
    c.B = has_bias ? read_tensor(in) : std::vector<float>(out_c, 0.0f);
    if (!has_bias) {
      // exporter still wrote a zero bias tensor for convs
      (void)read_tensor(in);
    }
  };
  auto load_conv_raw = [&](ConvWeights &c, int out_c, int in_c, int kh, int kw,
                           int groups, int stride_w, int pad_w, bool read_b) {
    c.out_c = out_c;
    c.in_c = in_c;
    c.kh = kh;
    c.kw = kw;
    c.groups = groups;
    c.stride_w = stride_w;
    c.pad_w = pad_w;
    c.W = read_tensor(in);
    if (read_b)
      c.B = read_tensor(in);
  };

  auto load_gru = [&](GruWeights &g, int dirs, int in_dim, int hidden,
                      bool allow_int8) {
    g.dirs = dirs;
    g.in_dim = in_dim;
    g.hidden = hidden;
    g.W = read_tensor(in);
    g.R = read_tensor(in);
    g.B = read_tensor(in);
    if (allow_int8 && quantize_h256_int8) {
      g.is_int8 = true;
      quantize_rows_int8(g.R, dirs * 3 * hidden, hidden, g.R_q, g.R_scale);
    }
  };

  auto load_lin = [&](LinearWeights &l, int groups, int out_dim, int in_dim) {
    l.groups = groups;
    l.out_dim = out_dim;
    l.in_dim = in_dim;
    l.W = read_tensor(in);
    l.B = read_tensor(in);
  };

  auto load_ln = [&](LayerNormWeights &ln, int dim) {
    ln.dim = dim;
    ln.gamma = read_tensor(in);
    ln.beta = read_tensor(in);
  };

  (void)load_conv;
  erb_norm_denom_ = read_tensor(in);

  load_conv_raw(erb_conv0_, 64, 1, 3, 3, 1, 1, 1, true);
  load_conv_raw(erb_conv1_dw_, 64, 64, 1, 3, 64, 3, 1, true);
  load_conv_raw(erb_conv1_pw_, 64, 64, 1, 1, 1, 1, 0, true);
  load_conv_raw(erb_conv2_dw_, 64, 64, 1, 3, 64, 2, 1, true);
  load_conv_raw(erb_conv2_pw_, 64, 64, 1, 1, 1, 1, 0, true);
  load_conv_raw(erb_conv3_dw_, 64, 64, 1, 3, 64, 2, 1, true);
  load_conv_raw(erb_conv3_pw_, 64, 64, 1, 1, 1, 1, 0, true);

  for (int b = 0; b < 2; ++b) {
    load_gru(dprnn_erb_[b].intra_gru, 2, 64, 64, true);
    load_lin(dprnn_erb_[b].fc_intra, 1, 64, 128);
    load_ln(dprnn_erb_[b].ln_intra, 64);
    load_gru(dprnn_erb_[b].inter_gru, 1, 64, 64, true);
    load_lin(dprnn_erb_[b].fc_inter, 1, 64, 64);
    load_ln(dprnn_erb_[b].ln_inter, 64);
  }

  load_conv_raw(df_conv0_, 64, 2, 3, 3, 1, 1, 1, true);
  load_conv_raw(df_conv1_dw_, 64, 64, 1, 3, 64, 2, 1, true);
  load_conv_raw(df_conv1_pw_, 64, 64, 1, 1, 1, 1, 0, true);

  for (int b = 0; b < 2; ++b) {
    load_gru(dprnn_df_[b].intra_gru, 2, 64, 64, true);
    load_lin(dprnn_df_[b].fc_intra, 1, 64, 128);
    load_ln(dprnn_df_[b].ln_intra, 64);
    load_gru(dprnn_df_[b].inter_gru, 1, 64, 64, true);
    load_lin(dprnn_df_[b].fc_inter, 1, 64, 64);
    load_ln(dprnn_df_[b].ln_inter, 64);
  }

  load_lin(df_fc_emb_, 32, 16, 96);
  load_lin(erb_fc_emb_, 32, 16, 80);
  load_lin(enc_emb_lin_in_, 16, 16, 64);
  load_gru(enc_emb_gru_, 1, 256, 256, true);
  load_lin(enc_emb_lin_out_, 16, 32, 16);

  load_lin(erb_dec_lin_in_, 16, 16, 32);
  load_gru(erb_dec_gru_[0], 1, 256, 256, true);
  load_gru(erb_dec_gru_[1], 1, 256, 256, true);
  load_lin(erb_dec_lin_out_, 16, 32, 16);
  load_lin(erb_dec_fc_, 32, 80, 16);

  load_conv_raw(conv3p_, 64, 64, 1, 1, 64, 1, 0, true);
  load_conv_raw(convt3_0_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt3_1_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt3_pw_, 64, 64, 1, 1, 1, 1, 0, true);

  load_conv_raw(conv2p_, 64, 64, 1, 1, 64, 1, 0, true);
  load_conv_raw(convt2_0_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt2_1_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt2_pw_, 64, 64, 1, 1, 1, 1, 0, true);

  load_conv_raw(conv1p_, 64, 64, 1, 1, 64, 1, 0, true);
  load_conv_raw(convt1_0_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt1_1_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt1_2_, 64, 64, 1, 3, 64, 1, 1, true);
  load_conv_raw(convt1_pw_, 64, 64, 1, 1, 1, 1, 0, true);

  load_conv_raw(conv0p_, 64, 64, 1, 1, 64, 1, 0, true);
  load_conv_raw(conv0_out_, 1, 64, 1, 3, 1, 1, 1, true);

  load_lin(df_dec_lin_in_, 8, 32, 64);
  load_gru(df_dec_gru_[0], 1, 256, 256, true);
  load_gru(df_dec_gru_[1], 1, 256, 256, true);
  load_lin(df_dec_skip_, 16, 16, 32);
  load_conv_raw(df_convp_0_, 10, 64, 5, 1, 2, 1, 0, false);
  load_conv_raw(df_convp_1_, 10, 10, 1, 1, 1, 1, 0, true);
  load_lin(df_dec_out_, 16, 60, 16);

  (void)num_tensors;
  allocate_buffers();

  // Preallocate scratch buffers
  spec_wnorm_.resize(481 * 2);
  erb_feat_.resize(481);
  df_feat_.resize(2 * 96);
  erb_conv_buf_.resize(3 * 480);
  df_conv_buf_.resize(2 * 3 * 96);
  buf_64x480_a_.resize(64 * 480);
  buf_64x480_b_.resize(64 * 480);
  buf_64x160_.resize(64 * 160);
  buf_64x80_.resize(64 * 80);
  buf_64x40_.resize(64 * 40);
  buf_64x96_.resize(64 * 96);
  buf_64x48_.resize(64 * 48);
  buf_dprnn_a_.resize(48 * 64);
  buf_dprnn_b_.resize(48 * 64);
  buf_intra_out_.resize(48 * 128);
  buf_gru_wx_.resize(48 * 768);
  buf_gru_rh_.resize(768);
  buf_emb_df_.resize(512);
  buf_emb_erb_.resize(512);
  buf_256_a_.resize(256);
  buf_256_b_.resize(256);
  buf_256_c_.resize(256);
  buf_512_.resize(1024);
  buf_2560_.resize(2560);
  buf_convt_cat_.resize(192 * 160);
  buf_mask_.resize(481);
  buf_df_convp_in_.resize(64 * 5 * 96);
  buf_df_10x96_.resize(10 * 96);
  buf_df_960_.resize(960);
  buf_df_coefs_.resize(5 * 96 * 2);
  buf_masked_.resize(481 * 2);
}

void DpdfnetFastModel::run(std::vector<float> &next_state) {
#if DPDFNET_X86_64
  const char *force_scalar = std::getenv("DPDFNET_FORCE_SCALAR");
  if ((!force_scalar || std::string_view(force_scalar) != "1") &&
      cpu_has_avx2_fma()) {
    run_avx2(next_state.data());
    return;
  }
#endif
  run_impl<false>(next_state.data());
}

#if DPDFNET_X86_64
DPDFNET_AVX2_TARGET void DpdfnetFastModel::run_avx2(float *next_s) {
  run_impl<true>(next_s);
}
#endif

template <bool UseAvx2>
void DpdfnetFastModel::run_impl(float *next_s) {
  constexpr bool avx2 = UseAvx2;
  PROF_DECL();
  const float *prev_s = recurrent_state().data();
#ifdef DPDFNET_DEBUG_RMS
  static std::FILE *dump_file = [] {
    const char *p = std::getenv("DPDFNET_DUMP");
    return p ? std::fopen(p, "wb") : nullptr;
  }();
  if (dump_file)
    std::fwrite(in_spec_.data(), sizeof(float), 962, dump_file);
#endif

  auto gemm = [&](const float *A, const float *B, float *C, int M, int N,
                  int K) {
#if DPDFNET_X86_64
    if (avx2 && K % 8 == 0) {
      gemm_nt_avx2(A, B, C, M, N, K);
      return;
    }
#endif
    for (int m = 0; m < M; ++m)
      gemv_scalar(B, A + m * K, C + m * N, N, K);
  };

  auto run_lin = [&](const LinearWeights &l, const float *x, float *y,
                     bool relu) {
    for (int g = 0; g < l.groups; ++g) {
      const float *wg = l.W.data() + g * l.out_dim * l.in_dim;
      const float *xg = x + g * l.in_dim;
      float *yg = y + g * l.out_dim;
#if DPDFNET_X86_64
      if (avx2 && l.in_dim % 8 == 0) {
        gemv_avx2(wg, xg, yg, l.out_dim, l.in_dim);
      } else
#endif
      {
        gemv_scalar(wg, xg, yg, l.out_dim, l.in_dim);
      }
      const float *bg = l.B.data() + g * l.out_dim;
      for (int i = 0; i < l.out_dim; ++i) {
        const float v = yg[i] + bg[i];
        yg[i] = (relu && v < 0.0f) ? 0.0f : v;
      }
    }
  };

  auto run_gru = [&](const GruWeights &g, const float *x, int steps,
                     const float *h_in, float *y_out, float *h_out) {
    const int H = g.hidden;
    const int in_dim = g.in_dim;
    for (int d = 0; d < g.dirs; ++d) {
      const float *W_d = g.W.data() + d * 3 * H * in_dim;
      const float *R_d = g.R.data() + d * 3 * H * H;
      const float *B_d = g.B.data() + d * 6 * H;
      const float *b_ih = B_d;
      const float *b_hh = B_d + 3 * H;

      if (g.is_int8) {
        const int8_t *Rq_d = g.R_q.data() + d * 3 * H * H;
        const float *Rs_d = g.R_scale.data() + d * 3 * H;
        // The input projection stays FP32: it feeds the recurrent loop, and
        // quantizing it costs more accuracy than the matvec saves time. A
        // batched GEMM is also faster than one int8 matvec per step.
        gemm(x, W_d, buf_gru_wx_.data(), steps, 3 * H, in_dim);
        float *h_cur = h_out + d * H;
        std::copy_n(h_in + d * H, H, h_cur);
        for (int s = 0; s < steps; ++s) {
          const int t = (d == 0) ? s : (steps - 1 - s);
#if DPDFNET_X86_64
          if (avx2) {
            gru_step_int8_avx2(buf_gru_wx_.data() + t * 3 * H, b_ih, Rq_d, Rs_d,
                               b_hh, h_cur, buf_gru_rh_.data(), H);
          } else
#endif
          {
            gru_step_int8_scalar(buf_gru_wx_.data() + t * 3 * H, b_ih, Rq_d,
                                 Rs_d, b_hh, h_cur, buf_gru_rh_.data(), H);
          }
          if (y_out) {
            if (g.dirs == 1)
              std::copy_n(h_cur, H, y_out + t * H);
            else
              std::copy_n(h_cur, H, y_out + t * 2 * H + d * H);
          }
        }
      } else {
        gemm(x, W_d, buf_gru_wx_.data(), steps, 3 * H, in_dim);
        float *h_cur = h_out + d * H;
        std::copy_n(h_in + d * H, H, h_cur);
        for (int s = 0; s < steps; ++s) {
          const int t = (d == 0) ? s : (steps - 1 - s);
#if DPDFNET_X86_64
          if (avx2 && H % 8 == 0) {
            gru_step_avx2(buf_gru_wx_.data() + t * 3 * H, b_ih, R_d, b_hh,
                          h_cur, buf_gru_rh_.data(), H);
          } else
#endif
          {
            gru_step_scalar(buf_gru_wx_.data() + t * 3 * H, b_ih, R_d, b_hh,
                            h_cur, buf_gru_rh_.data(), H);
          }
          if (y_out) {
            if (g.dirs == 1)
              std::copy_n(h_cur, H, y_out + t * H);
            else
              std::copy_n(h_cur, H, y_out + t * 2 * H + d * H);
          }
        }
      }
    }
  };

  // 1. Scale input spectrum + erb_norm + spec_norm
  for (int i = 0; i < 481 * 2; ++i)
    spec_wnorm_[i] = in_spec_[i] * wnorm_;

  // erb_norm: state[0..481)
  for (int i = 0; i < 481; ++i) {
    const float re = spec_wnorm_[2 * i];
    const float im = spec_wnorm_[2 * i + 1];
    const float mag = std::sqrt(re * re + im * im);
    const float db = 10.0f * std::log10(mag + 1e-10f);
    const float st = 0.9800000190734863f * prev_s[i] +
                     0.019999999552965164f * db;
    next_s[i] = st;
    erb_feat_[i] = (db - st) / erb_norm_denom_[i];
#ifdef DPDFNET_DEBUG_RMS
    if (!std::isfinite(erb_feat_[i])) {
      std::printf("NAN erb i=%d re=%g im=%g mag=%g db=%g prev=%g st=%g den=%g\n",
                  i, re, im, mag, db, prev_s[i], st, erb_norm_denom_[i]);
      break;
    }
#endif
  }
#ifdef DPDFNET_DEBUG_RMS
  {
    size_t bad = 0;
    for (int i = 0; i < 481 * 2; ++i)
      if (!std::isfinite(spec_wnorm_[i]))
        ++bad;
    std::printf("DBG spec_wnorm_bad=%zu prev_bad=%d\n", bad,
                (int)!std::isfinite(prev_s[0]));
  }
#endif

  // spec_norm: state[481..577)
  for (int i = 0; i < 96; ++i) {
    const float re = spec_wnorm_[2 * i];
    const float im = spec_wnorm_[2 * i + 1];
    const float mag = std::sqrt(re * re + im * im);
    const float st = 0.9800000190734863f * prev_s[481 + i] +
                     0.019999999552965164f * mag;
    next_s[481 + i] = st;
    const float inv = 1.0f / std::sqrt(st + 9.999999960041972e-13f);
    df_feat_[i] = re * inv;
    df_feat_[96 + i] = im * inv;
  }
  PROF_MARK(0);

  // 2. erb_conv0_buffer: state[577..2020) = [3, 481]
  // Next state shifts [1..2] -> [0..1], [2] = erb_feat_
  std::copy_n(prev_s + 577 + 481, 2 * 481, next_s + 577);
  std::copy_n(erb_feat_.data(), 481, next_s + 577 + 2 * 481);
  // Input to erb_conv0 is [prev[0..2] (oldest 3 of concat = prev[1], prev[2], curr)] sliced to [0..480)
  for (int t = 0; t < 3; ++t)
    std::copy_n(next_s + 577 + t * 481, 480, erb_conv_buf_.data() + t * 480);

  conv_3x3_t3(erb_conv_buf_.data(), erb_conv0_.W.data(), erb_conv0_.B.data(),
              buf_64x480_a_.data(), 1, 64, 480, true, avx2);
  conv_dw_1x3(buf_64x480_a_.data(), erb_conv1_dw_.W.data(),
              buf_convt_cat_.data(), 64, 480, 3);
  conv_pw(buf_convt_cat_.data(), erb_conv1_pw_.W.data(), erb_conv1_pw_.B.data(),
          buf_64x160_.data(), 64, 64, 160, true, avx2);
  conv_dw_1x3(buf_64x160_.data(), erb_conv2_dw_.W.data(), buf_convt_cat_.data(),
              64, 160, 2);
  conv_pw(buf_convt_cat_.data(), erb_conv2_pw_.W.data(), erb_conv2_pw_.B.data(),
          buf_64x80_.data(), 64, 64, 80, true, avx2);
  conv_dw_1x3(buf_64x80_.data(), erb_conv3_dw_.W.data(), buf_convt_cat_.data(),
              64, 80, 2);
  conv_pw(buf_convt_cat_.data(), erb_conv3_pw_.W.data(), erb_conv3_pw_.B.data(),
          buf_64x40_.data(), 64, 64, 40, true, avx2);
  PROF_MARK(1);

  // 3. dprnn_erb: transpose [64, 40] -> [40, 64]
  // Note: buf_64x40_ holds erb_conv3 output (needed by conv3p skip connection!)
  for (int f = 0; f < 40; ++f)
    for (int c = 0; c < 64; ++c)
      buf_dprnn_a_[f * 64 + c] = buf_64x40_[c * 40 + f];

  float zero_h_intra[128] = {0};
  for (int blk = 0; blk < 2; ++blk) {
    const auto &b = dprnn_erb_[blk];
    float dummy_h[128];
    run_gru(b.intra_gru, buf_dprnn_a_.data(), 40, zero_h_intra,
            buf_intra_out_.data(), dummy_h);
    PROF_MARK(9);
#ifdef DPDFNET_DEBUG_RMS
    dbg_rms_line("dprnn_erb_intra", buf_intra_out_.data(), 40 * 128);
#endif
    gemm(buf_intra_out_.data(), b.fc_intra.W.data(), buf_dprnn_b_.data(), 40,
         64, 128);
    for (int f = 0; f < 40; ++f)
      for (int c = 0; c < 64; ++c)
        buf_dprnn_b_[f * 64 + c] += b.fc_intra.B[c];
    layer_norm(buf_dprnn_b_.data(), b.ln_intra.gamma.data(),
               b.ln_intra.beta.data(), buf_dprnn_b_.data(), 40, 64);
    for (int i = 0; i < 40 * 64; ++i)
      buf_dprnn_a_[i] += buf_dprnn_b_[i];
    PROF_MARK(10);
#ifdef DPDFNET_DEBUG_RMS
    dbg_rms_line("dprnn_erb_intra_res", buf_dprnn_a_.data(), 40 * 64);
#endif

    // inter_gru: 40 independent steps (batch=40, steps=1)
    const int st_off = (blk == 0) ? 2020 : 4580;
    const float *W = b.inter_gru.W.data();
    const float *R = b.inter_gru.R.data();
    const float *b_ih = b.inter_gru.B.data();
    const float *b_hh = b_ih + 192;
    gemm(buf_dprnn_a_.data(), W, buf_gru_wx_.data(), 40, 192, 64);
    std::copy_n(prev_s + st_off, 40 * 64, next_s + st_off);
    for (int f = 0; f < 40; ++f) {
      float *hf = next_s + st_off + f * 64;
#if DPDFNET_X86_64
      if (avx2) {
        gru_step_avx2(buf_gru_wx_.data() + f * 192, b_ih, R, b_hh, hf,
                      buf_gru_rh_.data(), 64);
      } else
#endif
      {
        gru_step_scalar(buf_gru_wx_.data() + f * 192, b_ih, R, b_hh, hf,
                        buf_gru_rh_.data(), 64);
      }
      std::copy_n(hf, 64, buf_dprnn_b_.data() + f * 64);
    }
#ifdef DPDFNET_DEBUG_RMS
    dbg_rms_line("dprnn_erb_inter_h", buf_dprnn_b_.data(), 40 * 64);
#endif
    gemm(buf_dprnn_b_.data(), b.fc_inter.W.data(), buf_gru_wx_.data(), 40, 64,
         64);
    for (int f = 0; f < 40; ++f)
      for (int c = 0; c < 64; ++c)
        buf_gru_wx_[f * 64 + c] += b.fc_inter.B[c];
    layer_norm(buf_gru_wx_.data(), b.ln_inter.gamma.data(),
               b.ln_inter.beta.data(), buf_dprnn_b_.data(), 40, 64);
    for (int i = 0; i < 40 * 64; ++i)
      buf_dprnn_a_[i] += buf_dprnn_b_[i];
    PROF_MARK(11);
#ifdef DPDFNET_DEBUG_RMS
    dbg_rms_line("dprnn_erb_blk_out", buf_dprnn_a_.data(), 40 * 64);
#endif
  }
#ifdef DPDFNET_DEBUG_RMS
  dbg_rms_line("dprnn_erb_final", buf_dprnn_a_.data(), 40 * 64);
#endif
  // The grouped embedding linears read frame-major [time, channel] (the
  // model flattens Transpose(0,2,3,1) output), so keep that layout.
  std::copy_n(buf_dprnn_a_.data(), 40 * 64, buf_64x480_b_.data());
  PROF_MARK(2);

  // 4. df_conv0_buffer: state[7140..7716) = [3, 2, 96]
  std::copy_n(prev_s + 7140 + 192, 2 * 192, next_s + 7140);
  std::copy_n(df_feat_.data(), 192, next_s + 7140 + 2 * 192);
  // Transpose [3, 2, 96] -> [2, 3, 96]
  for (int t = 0; t < 3; ++t) {
    for (int c = 0; c < 2; ++c) {
      std::copy_n(next_s + 7140 + t * 192 + c * 96, 96,
                  df_conv_buf_.data() + (c * 3 + t) * 96);
    }
  }
  conv_3x3_t3(df_conv_buf_.data(), df_conv0_.W.data(), df_conv0_.B.data(),
              buf_64x96_.data(), 2, 64, 96, true, avx2);
  // Save df_conv0 output into df_convp_buffer: state[15140..45860) = [5, 64, 96]
  std::copy_n(prev_s + 15140 + 64 * 96, 4 * 64 * 96, next_s + 15140);
  std::copy_n(buf_64x96_.data(), 64 * 96, next_s + 15140 + 4 * 64 * 96);

  conv_dw_1x3(buf_64x96_.data(), df_conv1_dw_.W.data(), buf_convt_cat_.data(),
              64, 96, 2);
  conv_pw(buf_convt_cat_.data(), df_conv1_pw_.W.data(), df_conv1_pw_.B.data(),
          buf_64x48_.data(), 64, 64, 48, true, avx2);
  PROF_MARK(3);

  // 5. dprnn_df: transpose [64, 48] -> [48, 64]
  for (int f = 0; f < 48; ++f)
    for (int c = 0; c < 64; ++c)
      buf_dprnn_a_[f * 64 + c] = buf_64x48_[c * 48 + f];

  for (int blk = 0; blk < 2; ++blk) {
    const auto &b = dprnn_df_[blk];
    float dummy_h[128];
    run_gru(b.intra_gru, buf_dprnn_a_.data(), 48, zero_h_intra,
            buf_intra_out_.data(), dummy_h);
    PROF_MARK(12);
    gemm(buf_intra_out_.data(), b.fc_intra.W.data(), buf_dprnn_b_.data(), 48,
         64, 128);
    for (int f = 0; f < 48; ++f)
      for (int c = 0; c < 64; ++c)
        buf_dprnn_b_[f * 64 + c] += b.fc_intra.B[c];
    layer_norm(buf_dprnn_b_.data(), b.ln_intra.gamma.data(),
               b.ln_intra.beta.data(), buf_dprnn_b_.data(), 48, 64);
    for (int i = 0; i < 48 * 64; ++i)
      buf_dprnn_a_[i] += buf_dprnn_b_[i];

    const int st_off = (blk == 0) ? 7716 : 10788;
    const float *W = b.inter_gru.W.data();
    const float *R = b.inter_gru.R.data();
    const float *b_ih = b.inter_gru.B.data();
    const float *b_hh = b_ih + 192;
    gemm(buf_dprnn_a_.data(), W, buf_gru_wx_.data(), 48, 192, 64);
    std::copy_n(prev_s + st_off, 48 * 64, next_s + st_off);
    for (int f = 0; f < 48; ++f) {
      float *hf = next_s + st_off + f * 64;
#if DPDFNET_X86_64
      if (avx2) {
        gru_step_avx2(buf_gru_wx_.data() + f * 192, b_ih, R, b_hh, hf,
                      buf_gru_rh_.data(), 64);
      } else
#endif
      {
        gru_step_scalar(buf_gru_wx_.data() + f * 192, b_ih, R, b_hh, hf,
                        buf_gru_rh_.data(), 64);
      }
      std::copy_n(hf, 64, buf_dprnn_b_.data() + f * 64);
    }
    gemm(buf_dprnn_b_.data(), b.fc_inter.W.data(), buf_gru_wx_.data(), 48, 64,
         64);
    for (int f = 0; f < 48; ++f)
      for (int c = 0; c < 64; ++c)
        buf_gru_wx_[f * 64 + c] += b.fc_inter.B[c];
    layer_norm(buf_gru_wx_.data(), b.ln_inter.gamma.data(),
               b.ln_inter.beta.data(), buf_dprnn_b_.data(), 48, 64);
    for (int i = 0; i < 48 * 64; ++i)
      buf_dprnn_a_[i] += buf_dprnn_b_[i];
  }
  PROF_MARK(13);
  for (int f = 0; f < 48; ++f)
    for (int c = 0; c < 64; ++c)
      buf_64x48_[c * 48 + f] = buf_dprnn_a_[f * 64 + c];
  PROF_MARK(4);

  // 6. Bottleneck + enc/emb_gru
  run_lin(df_fc_emb_, buf_dprnn_a_.data(), buf_emb_df_.data(), true);
  run_lin(erb_fc_emb_, buf_64x480_b_.data(), buf_emb_erb_.data(), true);
  // The model concatenates [ERB, DF] along the last axis (1024), it does not
  // add them. enc_emb lin_in then treats that as 16 groups of 64.
  std::copy_n(buf_emb_erb_.data(), 512, buf_512_.data());
  std::copy_n(buf_emb_df_.data(), 512, buf_512_.data() + 512);

  run_lin(enc_emb_lin_in_, buf_512_.data(), buf_256_a_.data(), true);
#ifdef DPDFNET_DEBUG_RMS
  dbg_rms_line("enc_lin_in", buf_256_a_.data(), 256);
  dbg_rms_line("combine", buf_512_.data(), 1024);
#endif
  run_gru(enc_emb_gru_, buf_256_a_.data(), 1, prev_s + 13860, buf_256_b_.data(),
          next_s + 13860);
#ifdef DPDFNET_DEBUG_RMS
  dbg_rms_line("enc_gru_out", buf_256_b_.data(), 256);
#endif
  run_lin(enc_emb_lin_out_, buf_256_b_.data(), buf_512_.data(), true);

  // Save enc_emb_lin_out in buf_emb_df_ for df_dec (df_skip + df_gru)
  std::copy_n(buf_512_.data(), 512, buf_emb_df_.data());

  // 7. ERB Decoder
  run_lin(erb_dec_lin_in_, buf_512_.data(), buf_256_a_.data(), true);
  run_gru(erb_dec_gru_[0], buf_256_a_.data(), 1, prev_s + 14116,
          buf_256_b_.data(), next_s + 14116);
  run_gru(erb_dec_gru_[1], buf_256_b_.data(), 1, prev_s + 14372,
          buf_256_c_.data(), next_s + 14372);
  run_lin(erb_dec_lin_out_, buf_256_c_.data(), buf_512_.data(), true);
  run_lin(erb_dec_fc_, buf_512_.data(), buf_2560_.data(), true);
  PROF_MARK(5);

  // Reshape [40, 64] -> Transpose [64, 40] + conv3p(erb_conv3)
  conv_dw_1x1(buf_64x40_.data(), conv3p_.W.data(), conv3p_.B.data(),
              buf_64x480_b_.data(), 64, 40, true, avx2);
  for (int c = 0; c < 64; ++c)
    for (int f = 0; f < 40; ++f)
      buf_64x480_b_[c * 40 + f] += buf_2560_[f * 64 + c];

  // convt3: 40 -> 80
  conv_dw_1x3(buf_64x480_b_.data(), convt3_0_.W.data(), buf_convt_cat_.data(),
              64, 40, 1);
  conv_dw_1x3(buf_64x480_b_.data(), convt3_1_.W.data(),
              buf_convt_cat_.data() + 64 * 40, 64, 40, 1);
  for (int c = 0; c < 64; ++c) {
    for (int f = 0; f < 40; ++f) {
      buf_64x480_b_[c * 80 + 2 * f] = buf_convt_cat_[c * 40 + f];
      buf_64x480_b_[c * 80 + 2 * f + 1] = buf_convt_cat_[64 * 40 + c * 40 + f];
    }
  }
  conv_pw(buf_64x480_b_.data(), convt3_pw_.W.data(), convt3_pw_.B.data(),
          buf_convt_cat_.data(), 64, 64, 80, true, avx2);
  std::copy_n(buf_convt_cat_.data(), 64 * 80, buf_64x480_b_.data());
  PROF_MARK(14);

  // conv2p(erb_conv2) + convt2: 80 -> 160
  conv_dw_1x1(buf_64x80_.data(), conv2p_.W.data(), conv2p_.B.data(),
              buf_convt_cat_.data(), 64, 80, true, avx2);
  for (int i = 0; i < 64 * 80; ++i)
    buf_64x480_b_[i] += buf_convt_cat_[i];
  conv_dw_1x3(buf_64x480_b_.data(), convt2_0_.W.data(), buf_convt_cat_.data(),
              64, 80, 1);
  conv_dw_1x3(buf_64x480_b_.data(), convt2_1_.W.data(),
              buf_convt_cat_.data() + 64 * 80, 64, 80, 1);
  for (int c = 0; c < 64; ++c) {
    for (int f = 0; f < 80; ++f) {
      buf_64x480_b_[c * 160 + 2 * f] = buf_convt_cat_[c * 80 + f];
      buf_64x480_b_[c * 160 + 2 * f + 1] = buf_convt_cat_[64 * 80 + c * 80 + f];
    }
  }
  conv_pw(buf_64x480_b_.data(), convt2_pw_.W.data(), convt2_pw_.B.data(),
          buf_convt_cat_.data(), 64, 64, 160, true, avx2);
  std::copy_n(buf_convt_cat_.data(), 64 * 160, buf_64x480_b_.data());
  PROF_MARK(15);

  // conv1p(erb_conv1) + convt1: 160 -> 480
  conv_dw_1x1(buf_64x160_.data(), conv1p_.W.data(), conv1p_.B.data(),
              buf_convt_cat_.data(), 64, 160, true, avx2);
  for (int i = 0; i < 64 * 160; ++i)
    buf_64x480_b_[i] += buf_convt_cat_[i];
  conv_dw_1x3(buf_64x480_b_.data(), convt1_0_.W.data(), buf_convt_cat_.data(),
              64, 160, 1);
  conv_dw_1x3(buf_64x480_b_.data(), convt1_1_.W.data(),
              buf_convt_cat_.data() + 64 * 160, 64, 160, 1);
  conv_dw_1x3(buf_64x480_b_.data(), convt1_2_.W.data(),
              buf_convt_cat_.data() + 128 * 160, 64, 160, 1);
  for (int c = 0; c < 64; ++c) {
    for (int f = 0; f < 160; ++f) {
      buf_64x480_b_[c * 480 + 3 * f] = buf_convt_cat_[c * 160 + f];
      buf_64x480_b_[c * 480 + 3 * f + 1] =
          buf_convt_cat_[64 * 160 + c * 160 + f];
      buf_64x480_b_[c * 480 + 3 * f + 2] =
          buf_convt_cat_[128 * 160 + c * 160 + f];
    }
  }
  conv_pw(buf_64x480_b_.data(), convt1_pw_.W.data(), convt1_pw_.B.data(),
          buf_convt_cat_.data(), 64, 64, 480, true, avx2);
  std::copy_n(buf_convt_cat_.data(), 64 * 480, buf_64x480_b_.data());

  // conv0p(erb_conv0) + conv0_out: 480 -> 1x480 -> Sigmoid -> ReflectPad 481
  conv_dw_1x1(buf_64x480_a_.data(), conv0p_.W.data(), conv0p_.B.data(),
              buf_convt_cat_.data(), 64, 480, true, avx2);
  for (int i = 0; i < 64 * 480; ++i)
    buf_64x480_b_[i] += buf_convt_cat_[i];

  // conv0_out: [1, 64, 1, 3] with pad_w=1, stride=1 -> [480] + Sigmoid
#if DPDFNET_X86_64
  if (avx2) {
    mask_conv0_out_avx2(buf_64x480_b_.data(), conv0_out_.W.data(),
                        conv0_out_.B[0], buf_mask_.data(), 64, 480);
  } else
#endif
  {
    std::fill_n(buf_mask_.data(), 480, conv0_out_.B[0]);
    for (int ic = 0; ic < 64; ++ic) {
      const float *xc = buf_64x480_b_.data() + ic * 480;
      const float *wc = conv0_out_.W.data() + ic * 3;
      const float w0 = wc[0], w1 = wc[1], w2 = wc[2];
      buf_mask_[0] += w1 * xc[0] + w2 * xc[1];
      for (int i = 1; i < 479; ++i)
        buf_mask_[i] += w0 * xc[i - 1] + w1 * xc[i] + w2 * xc[i + 1];
      buf_mask_[479] += w0 * xc[478] + w1 * xc[479];
    }
  }
  for (int i = 0; i < 480; ++i)
    buf_mask_[i] = sigmoid_scalar(buf_mask_[i]);
  buf_mask_[480] = buf_mask_[478]; // ReflectPad(0, 1)
  PROF_MARK(6);

  // 8. DF Decoder (uses buf_emb_df_ = enc_emb_lin_out)
  run_lin(df_dec_lin_in_, buf_emb_df_.data(), buf_256_a_.data(), true);
  run_gru(df_dec_gru_[0], buf_256_a_.data(), 1, prev_s + 14628,
          buf_256_b_.data(), next_s + 14628);
  run_gru(df_dec_gru_[1], buf_256_b_.data(), 1, prev_s + 14884,
          buf_256_c_.data(), next_s + 14884);
  run_lin(df_dec_skip_, buf_emb_df_.data(), buf_256_a_.data(), false);
  for (int i = 0; i < 256; ++i)
    buf_256_c_[i] += buf_256_a_[i];
  run_lin(df_dec_out_, buf_256_c_.data(), buf_df_960_.data(), false);
  for (int i = 0; i < 960; ++i)
    buf_df_960_[i] = std::tanh(buf_df_960_[i]);

  // df_convp: input is next_s[15140..45860) = [5, 64, 96] -> transpose [64, 5, 96]
  for (int c = 0; c < 64; ++c)
    for (int t = 0; t < 5; ++t)
      std::copy_n(next_s + 15140 + (t * 64 + c) * 96, 96,
                  buf_df_convp_in_.data() + (c * 5 + t) * 96);

  // df_convp_0: Conv(64->10, 5x1, group=2) -> [10, 96]
#if DPDFNET_X86_64
  if (avx2) {
    df_convp0_avx2(buf_df_convp_in_.data(), df_convp_0_.W.data(),
                   buf_df_10x96_.data(), 2, 5, 32, 5, 96);
  } else
#endif
  {
    for (int g = 0; g < 2; ++g) {
      for (int oc = 0; oc < 5; ++oc) {
        const int oc_abs = g * 5 + oc;
        float *yo = buf_df_10x96_.data() + oc_abs * 96;
        std::fill_n(yo, 96, 0.0f);
        for (int ic = 0; ic < 32; ++ic) {
          const int ic_abs = g * 32 + ic;
          const float *w = df_convp_0_.W.data() + (oc_abs * 32 + ic) * 5;
          for (int t = 0; t < 5; ++t) {
            const float wt = w[t];
            const float *xi = buf_df_convp_in_.data() + (ic_abs * 5 + t) * 96;
            for (int f = 0; f < 96; ++f)
              yo[f] += wt * xi[f];
          }
        }
      }
    }
  }
  // df_convp_1: Conv(10->10, 1x1) + Relu -> [10, 96]
  conv_pw(buf_df_10x96_.data(), df_convp_1_.W.data(), df_convp_1_.B.data(),
          buf_convt_cat_.data(), 10, 10, 96, true, avx2);
  std::copy_n(buf_convt_cat_.data(), 10 * 96, buf_df_10x96_.data());

  // Add df_convp [10, 96] (transposed to [96, 10]) + df_out [96, 10],
  // then reshape [96, 5, 2] -> transpose [5, 96, 2]
  for (int f = 0; f < 96; ++f) {
    for (int tap = 0; tap < 5; ++tap) {
      for (int ri = 0; ri < 2; ++ri) {
        const int ch = tap * 2 + ri;
        buf_df_coefs_[(tap * 96 + f) * 2 + ri] =
            buf_df_10x96_[ch * 96 + f] + buf_df_960_[f * 10 + ch];
      }
    }
  }
  PROF_MARK(7);

  // 9. mask: state[45860..48746) = [3, 481, 2]
  std::copy_n(prev_s + 45860 + 481 * 2, 2 * 481 * 2, next_s + 45860);
  std::copy_n(spec_wnorm_.data(), 481 * 2, next_s + 45860 + 2 * 481 * 2);
  // Delayed spec is next_s[45860 + 0] (i.e. prev_s[45860 + 481*2] = 2 hops old)
  const float *mask_spec = next_s + 45860;
  for (int f = 0; f < 481; ++f) {
    buf_masked_[2 * f] = mask_spec[2 * f] * buf_mask_[f];
    buf_masked_[2 * f + 1] = mask_spec[2 * f + 1] * buf_mask_[f];
  }

  // 10. df_op:
  // coefs_buffer: state[48746..51626) = [3, 5, 96, 2]
  std::copy_n(prev_s + 48746 + 5 * 96 * 2, 2 * 5 * 96 * 2, next_s + 48746);
  std::copy_n(buf_df_coefs_.data(), 5 * 96 * 2, next_s + 48746 + 2 * 5 * 96 * 2);
  const float *coefs = next_s + 48746; // [5, 96, 2] (2 hops old)

  // spec_buffer: state[51626..56436) = [5, 481, 2]
  std::copy_n(prev_s + 51626 + 481 * 2, 4 * 481 * 2, next_s + 51626);
  std::copy_n(buf_masked_.data(), 481 * 2, next_s + 51626 + 4 * 481 * 2);
  const float *df_spec = next_s + 51626; // [5, 481, 2]

  // Deep filter bins 0..95
  for (int f = 0; f < 96; ++f) {
    float re = 0.0f, im = 0.0f;
    for (int t = 0; t < 5; ++t) {
      const float sr = df_spec[(t * 481 + f) * 2];
      const float si = df_spec[(t * 481 + f) * 2 + 1];
      const float cr = coefs[(t * 96 + f) * 2];
      const float ci = coefs[(t * 96 + f) * 2 + 1];
      re += sr * cr - si * ci;
      im += sr * ci + si * cr;
    }
    out_spec_[2 * f] = re * inv_wnorm_;
    out_spec_[2 * f + 1] = im * inv_wnorm_;
  }
  // Bins 96..480 from df_spec[2] (middle of 5-frame buffer)
  const float *mid_spec = df_spec + 2 * 481 * 2;
  for (int f = 96; f < 481; ++f) {
    out_spec_[2 * f] = mid_spec[2 * f] * inv_wnorm_;
    out_spec_[2 * f + 1] = mid_spec[2 * f + 1] * inv_wnorm_;
  }
  PROF_MARK(8);
#ifdef DPDFNET_PROFILE
  ++fast_prof().hops;
#endif
#ifdef DPDFNET_DEBUG_RMS
  auto dbg_rms = [](const char *tag, const float *p, size_t n) {
    double s = 0;
    float mx = 0;
    for (size_t i = 0; i < n; ++i) {
      s += double(p[i]) * p[i];
      mx = std::max(mx, std::abs(p[i]));
    }
    std::printf("DBG %-20s rms=%.6e max=%.6e\n", tag, std::sqrt(s / n), mx);
  };
  dbg_rms("erb_feat", erb_feat_.data(), 481);
  dbg_rms("erb_conv3", buf_64x40_.data(), 64 * 40);
  dbg_rms("df_conv0", buf_64x96_.data(), 64 * 96);
  dbg_rms("dprnn_df", buf_64x48_.data(), 64 * 48);
  dbg_rms("enc_emb_out", buf_emb_df_.data(), 512);
  dbg_rms("mask", buf_mask_.data(), 481);
  dbg_rms("df_coefs", buf_df_coefs_.data(), 5 * 96 * 2);
  dbg_rms("out_spec", out_spec_.data(), 481 * 2);
  if (dump_file) {
    std::fwrite(out_spec_.data(), sizeof(float), 962, dump_file);
    std::fflush(dump_file);
  }
#endif
}
