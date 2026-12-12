#include "hm_update.h"
#include "hm_cpu.h"
#include "hm_simd.h"

#include <cstddef>
#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HM_AVX_TARGET __attribute__((target("avx512f")))
#endif

namespace {
// Do not reassociate the FP32 row reductions. Only replace each independent
// product. Multiplication (including by zero) keeps the sign and NaN behavior.
template<bool Install>
void scalar(const uint8_t* bits, const float* a, const float* b, float* out, int k) {
    for (int i = 0; i < k; ++i)
        out[i] = Install ? *a * bits[i] + *b : a[i] * bits[i];
}

#ifdef HM_AVX_TARGET
template<bool Install>
HM_AVX_TARGET void wide(const uint8_t* bits, const float* a, const float* b, float* out, int k) {
    int i = 0;
    for (; i <= k-16; i += 16) {
        auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bits+i));
        auto mask = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
        auto v = _mm512_mul_ps(mask, Install ? _mm512_set1_ps(*a) : _mm512_loadu_ps(a+i));
        if (Install) v = _mm512_add_ps(v, _mm512_set1_ps(*b));
        _mm512_storeu_ps(out+i, v);
    }
    scalar<Install>(bits+i, Install ? a : a+i, b, out+i, k-i);
}

template<bool Install>
__attribute__((target("avx2")))
void medium(const uint8_t* bits, const float* a, const float* b, float* out, int k) {
    int i = 0;
    for (; i <= k-8; i += 8) {
        auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bits+i));
        auto mask = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        auto v = _mm256_mul_ps(mask, Install ? _mm256_set1_ps(*a) : _mm256_loadu_ps(a+i));
        if (Install) v = _mm256_add_ps(v, _mm256_set1_ps(*b));
        _mm256_storeu_ps(out+i, v);
    }
    scalar<Install>(bits+i, Install ? a : a+i, b, out+i, k-i);
}

// OneMKL's FP32 TN kernel on the measured host uses independent 192-term
// FMA panels, added left to right. Each lane computes a separate dot. Never
// combine K lanes, seed a panel with the previous sum, or contract its add.

constexpr int width = 48;
// Transpose 48 MSB-first rows into a private 192 x 48 FP32 panel. Each
// gather loads an entire word per row. X86 is little-endian, so bit t lives
// at shift (t ^ 7) within its word. The checkpoint has a positive alpha.
// Keep the bit masks out of the FMA loop's register allocation. Inlining
// this helper makes GCC 14 spill a weight vector on every inner iteration.
HM_AVX_TARGET __attribute__((noinline))
void expand(const uint8_t* raw, const float* a, const float* b,
                          int k, float* panel) {
    auto offsets = _mm512_mullo_epi32(
        _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0), _mm512_set1_epi32(k/8));
    for (int v = 0; v < width; v += 16) {
        auto bias = _mm512_loadu_ps(b+v);
        auto lo = _mm512_add_ps(_mm512_setzero_ps(), bias);
        auto hi = _mm512_add_ps(_mm512_loadu_ps(a+v), bias);
        for (int p = 0; p < 192; p += 32) {
            auto bits = _mm512_i32gather_epi32(offsets, raw+(v*k+p)/8, 1);
            for (int t = 0; t < 32; ++t) {
                auto mask = _mm512_test_epi32_mask(bits, _mm512_set1_epi32(1u << (t^7)));
                _mm512_store_ps(panel+(p+t)*width+v, _mm512_mask_blend_ps(mask, lo, hi));
            }
        }
    }
}

// The trainable projections change between windows. Transpose only the
// current panel from the live [n,k] FP32 matrix, then reuse it for all 128
// inputs. The four shuffle stages transpose independent 16 x 16 squares.
HM_AVX_TARGET __attribute__((noinline))
void transpose_panel(const float* w, int k, float* panel) {
    for (int v = 0; v < width; v += 16) {
        for (int p = 0; p < 192; p += 16) {
            __m512 a[16], b[16];
            for (int i = 0; i < 16; ++i) a[i] = _mm512_loadu_ps(w + (v+i)*k + p);
            for (int i = 0; i < 16; i += 2) {
                b[i] = _mm512_unpacklo_ps(a[i], a[i+1]);
                b[i+1] = _mm512_unpackhi_ps(a[i], a[i+1]);
            }
            for (int i = 0; i < 16; i += 4) {
                a[i] = _mm512_shuffle_ps(b[i], b[i+2], 0x44);
                a[i+1] = _mm512_shuffle_ps(b[i], b[i+2], 0xee);
                a[i+2] = _mm512_shuffle_ps(b[i+1], b[i+3], 0x44);
                a[i+3] = _mm512_shuffle_ps(b[i+1], b[i+3], 0xee);
            }
            for (int i = 0; i < 4; ++i) {
                auto lo = _mm512_shuffle_f32x4(a[i], a[i+4], 0x44);
                auto hi = _mm512_shuffle_f32x4(a[i+8], a[i+12], 0x44);
                float* dst = panel+(p+i)*width+v;
                _mm512_store_ps(dst, _mm512_shuffle_f32x4(lo, hi, 0x88));
                _mm512_store_ps(dst+4*width, _mm512_shuffle_f32x4(lo, hi, 0xdd));
                lo = _mm512_shuffle_f32x4(a[i], a[i+4], 0xee);
                hi = _mm512_shuffle_f32x4(a[i+8], a[i+12], 0xee);
                _mm512_store_ps(dst+8*width, _mm512_shuffle_f32x4(lo, hi, 0x88));
                _mm512_store_ps(dst+12*width, _mm512_shuffle_f32x4(lo, hi, 0xdd));
            }
        }
    }
}

template<int panel, bool binary = false, bool transpose = false>
HM_AVX_TARGET void project(const float* x, const float* w, float* y,
                           int m, int n, int k, int threads,
                           const uint8_t* raw = nullptr, const float* alpha = nullptr,
                           const float* beta = nullptr) {
    // Schedule disjoint output tiles. A slow worker cannot stall an entire
    // column stripe and each dot retains its original panel order.
    constexpr int rows = 256;
#pragma omp parallel for num_threads(threads) collapse(2) schedule(dynamic, 1)
    for (int first = 0; first < m; first += rows)
    for (int i = 0; i < n; i += width) {
        alignas(64) float cache[panel * width];
        for (int j = 0; j < k; j += panel) {
            if constexpr (binary) expand(raw+(i*k+j)/8, alpha+i, beta+i, k, cache);
            if constexpr (transpose) transpose_panel(w+i*k+j, k, cache);
            for (int r = first; r < m && r < first + rows; r += 8) {
                const float* a = x + r*k + j;
                const float* b = binary || transpose ? cache : w + i*k + j*width;
                __m512 c[8][3] = {};
                for (int p = 0; p < panel; ++p, b += width) {
                    __m512 weight[3];
                    for (int v = 0; v < 3; ++v) weight[v] = _mm512_loadu_ps(b + 16*v);
                    for (int t = 0; t < 8; ++t) {
                        auto value = _mm512_set1_ps(a[t*k+p]);
                        for (int v = 0; v < 3; ++v)
                            c[t][v] = _mm512_fmadd_ps(value, weight[v], c[t][v]);
                    }
                }
                for (int t = 0; t < 8; ++t) {
                    for (int v = 0; v < 3; ++v) {
                        float* dst = y + (r+t)*n + i + v*16;
                        auto sum = c[t][v];
                        if (j) sum = _mm512_add_ps(sum, _mm512_loadu_ps(dst));
                        _mm512_storeu_ps(dst, sum);
                    }
                }
            }
        }
    }
}
#endif

template<bool Install>
int rows(const uint8_t* bits, const float* a, const float* b, float* out,
         int n, int k, int threads, int backend) {
    if (!bits || !a || (Install && !b) || !out || n <= 0 || k <= 0 || threads < 1)
        return -1;
    int id = hm_resolve_backend(backend);
    if (id < 0) return id;
    auto row = scalar<Install>;
#ifdef HM_AVX_TARGET
    if (id == HM_AVX512) row = wide<Install>;
    if (id == HM_AVX2) row = medium<Install>;
#elif defined(__arm__) || defined(__aarch64__)
    if (id == HM_NEON) row = hm_neon_row;
#endif
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int r = 0; r < n; ++r) {
        size_t pos = size_t(r)*k;
        row(bits+pos, a+(Install ? r : pos), Install ? b+r : nullptr, out+pos, k);
    }
    return 0;
}
#ifdef HM_AVX_TARGET
// Keep the PyTorch RMS and random stream. Only independent FP32 lanes are
// fused here. The engine builds with -ffp-contract=off, including gamma*e.
HM_AVX_TARGET int vote_row(uint8_t* bits, int8_t* evidence, const float* vote,
                           float rms, const float* random, int k,
                           float gamma, float eta, float scale) {
    int flips = 0;
    const auto zero = _mm512_setzero_si512();
    const auto one = _mm512_set1_epi32(1);
    for (int j = 0; j < k; j += 16) {
        auto load = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bits+j));
        auto state = _mm512_cvtepu8_epi32(load);
        auto prev = _mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(evidence+j)));
        auto neg = _mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(vote+j));
        auto g = _mm512_div_ps(neg, _mm512_set1_ps(rms));
        g = _mm512_max_ps(_mm512_set1_ps(-3), _mm512_min_ps(_mm512_set1_ps(3), g));
        auto inc = _mm512_mul_ps(_mm512_set1_ps(eta), _mm512_mul_ps(g, _mm512_set1_ps(scale)));
        auto val = _mm512_add_ps(_mm512_mul_ps(_mm512_set1_ps(gamma), _mm512_cvtepi32_ps(prev)), inc);
        auto lo = _mm512_floor_ps(val);
        auto round_up = _mm512_cmp_ps_mask(_mm512_loadu_ps(random+j), _mm512_sub_ps(val, lo), _CMP_LT_OQ);
        auto e = _mm512_cvttps_epi32(lo);
        e = _mm512_mask_add_epi32(e, round_up, e, one);
        e = _mm512_max_epi32(_mm512_set1_epi32(-127), _mm512_min_epi32(_mm512_set1_epi32(127), e));
        __mmask16 up = _mm512_cmpeq_epi32_mask(state, zero) &
                        _mm512_cmpge_epi32_mask(e, _mm512_set1_epi32(64));
        __mmask16 dn = _mm512_cmpeq_epi32_mask(state, one) &
                        _mm512_cmple_epi32_mask(e, _mm512_set1_epi32(-64));
        flips += __builtin_popcount(up | dn);
        state = _mm512_mask_xor_epi32(state, up | dn, state, one);
        e = _mm512_mask_set1_epi32(e, up, 32);
        e = _mm512_mask_set1_epi32(e, dn, -32);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(bits+j), _mm512_cvtepi32_epi8(state));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(evidence+j), _mm512_cvtepi32_epi8(e));
    }
    return flips;
}
#endif
} // namespace

extern "C" int hm_install_rows(const uint8_t* bits, const float* alpha, const float* beta,
                               float* out, int n, int k, int threads, int backend) {
    return rows<true>(bits, alpha, beta, out, n, k, threads, backend);
}

extern "C" int hm_mask_gradient(const uint8_t* bits, const float* g, float* out,
                                int n, int k, int threads, int backend) {
    return rows<false>(bits, g, nullptr, out, n, k, threads, backend);
}

extern "C" int hm_update_mm(const float* x, const float* w, float* y,
                          int m, int n, int k, int threads) {
    if (!x || !w || !y || threads < 1 ||
        (m != 128 && m != 1024 && m != 768 && m != 2304 && m != 3072) ||
        (n != 768 && n != 2304 && n != 3072) ||
        (k != 128 && k != 768 && k != 2304 && k != 3072)) return -1;
#ifdef HM_AVX_TARGET
    if (hm_resolve_backend(HM_AVX512) != HM_AVX512) return -2;
    if (k == 128) project<128>(x, w, y, m, n, k, threads);
    else project<192>(x, w, y, m, n, k, threads);
    return 0;
#else
    return -2;
#endif
}

extern "C" int hm_single_mm(const float* x, const float* w, const uint8_t* raw, const float* alpha,
                            const float* beta, float* y, int n, int k, int threads) {
    if (!x || !y || threads < 1 || (w ? (raw || alpha || beta) : (!raw || !alpha || !beta)) ||
        !((k == 768 && (n == 768 || n == 2304 || n == 3072)) || (k == 3072 && n == 768)))
        return -1;
#ifdef HM_AVX_TARGET
    if (hm_resolve_backend(HM_AVX512) != HM_AVX512) return -2;
    if (w) project<192, false, true>(x, w, y, 128, n, k, threads);
    else project<192, true>(x, nullptr, y, 128, n, k, threads, raw, alpha, beta);
    return 0;
#else
    return -2;
#endif
}

extern "C" int hm_prefix_mm(const float* x, const uint8_t* raw, const float* alpha, const float* beta,
                            float* y, int n, int k, int threads) {
    if (!x || !raw || !alpha || !beta || !y || threads < 1 ||
        !((k == 768 && (n == 768 || n == 2304 || n == 3072)) || (k == 3072 && n == 768)))
        return -1;
#ifdef HM_AVX_TARGET
    if (hm_resolve_backend(HM_AVX512) != HM_AVX512) return -2;
    project<192, true>(x, nullptr, y, 1024, n, k, threads, raw, alpha, beta);
    return 0;
#else
    return -2;
#endif
}

extern "C" int hm_vote_rows(uint8_t* bits, int8_t* evidence, const float* vote,
                            const float* rms, const float* random, int n, int k,
                            int threads, float gamma, float eta, float scale) {
    if (!bits || !evidence || !vote || !rms || !random || n <= 0 || k <= 0 ||
        k % 16 || n > 3072 || k > 3072 || threads <= 0) return -1;
#ifdef HM_AVX_TARGET
    if (hm_resolve_backend(HM_AVX512) != HM_AVX512) return -2;
    int flips = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:flips)
    for (int row = 0; row < n; ++row) {
        int pos = row*k;
        flips += vote_row(bits+pos, evidence+pos, vote+pos, rms[row], random+pos,
                          k, gamma, eta, scale);
    }
    return flips;
#else
    return -2;
#endif
}

#ifdef HM_AVX_TARGET
namespace {
// PyTorch CPU FP32 uniform draws take the low 24 bits of each tempered
// MT19937 word. Keep the single stream serial across tiles. Only vectorize
// independent words within the two ranges of the in-place twist.
constexpr int N = 624, M = 397;

HM_AVX_TARGET void twist(uint32_t* x) {
    auto next = [](uint32_t hi, uint32_t lo, uint32_t far) {
        uint32_t pair = (hi & 0x80000000u) | (lo & 0x7fffffffu);
        return far ^ (pair >> 1) ^ ((0u - (lo & 1u)) & 0x9908b0dfu);
    };
    for (int i = 0; i < N-M; ++i)
        x[i] = next(x[i], x[i+1], x[i+M]);
    for (int i = N-M; i < N-1; ++i)
        x[i] = next(x[i], x[i+1], x[i+M-N]);
    x[N-1] = next(x[N-1], x[0], x[M-1]);
}

HM_AVX_TARGET void uniform_words(const uint32_t* x, float* out, int count) {
    for (int i = 0; i < count; ++i) {
        uint32_t v = x[i];
        v ^= v >> 11;
        v ^= (v << 7) & 0x9d2c5680u;
        v ^= (v << 15) & 0xefc60000u;
        v ^= v >> 18;
        out[i] = float(v & 0xffffffu) * 0x1p-24f;
    }
}
} // namespace
#endif

extern "C" int hm_uniform_tile(uint8_t* state, int bytes, float* out, int count) {
    if (!state || bytes != 5056 || !out || count <= 0) return -1;
#ifdef HM_AVX_TARGET
    if (hm_resolve_backend(HM_AVX512) != HM_AVX512) return -2;
    // Work on a get_state() copy, never on a live Generator. The legacy
    // little-endian serialization uses 64-bit slots for 32-bit MT words.
    // Leave seed, seeded flag and all cached normal variates untouched.
    uint32_t left;
    uint64_t cursor, words[N];
    std::memcpy(&left, state+8, sizeof(left));
    std::memcpy(&cursor, state+16, sizeof(cursor));
    std::memcpy(words, state+24, sizeof(words));
    if (cursor > N || left != (cursor ? N+1-cursor : 1)) return -1;
    alignas(64) uint32_t x[N];
    for (int i = 0; i < N; ++i) x[i] = uint32_t(words[i]);
    int pos = cursor ? int(cursor) : N;
    while (count) {
        if (pos == N) {
            twist(x);
            pos = 0;
        }
        const int take = std::min(count, N-pos);
        uniform_words(x+pos, out, take);
        pos += take;
        out += take;
        count -= take;
    }
    cursor = pos;
    left = N+1-pos;
    for (int i = 0; i < N; ++i) words[i] = x[i];
    std::memcpy(state+8, &left, sizeof(left));
    std::memcpy(state+16, &cursor, sizeof(cursor));
    std::memcpy(state+24, words, sizeof(words));
    return 0;
#else
    return -2;
#endif
}
