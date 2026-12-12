#include "kernel.h"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

// K-block-major within each panel: five successive 64-byte B vectors (PR #36).
static inline void tile4x5(const std::uint64_t* a, const std::uint64_t* b,
                           std::uint32_t* c, std::size_t n,
                           std::size_t mr, std::size_t nr, std::size_t blocks) {
#define COLS(F, R) F(R,0) F(R,1) F(R,2) F(R,3) F(R,4)
#define ALL(F) COLS(F,0) COLS(F,1) COLS(F,2) COLS(F,3)
#define INIT(R,J) __m512i s##R##J = _mm512_setzero_si512();
    ALL(INIT)
#undef INIT
    for (std::size_t p = 0; p < blocks; ++p) {
        const __m512i a0 = _mm512_loadu_si512(a + 0*8);
        const __m512i a1 = _mm512_loadu_si512(a + 1*8);
        const __m512i a2 = _mm512_loadu_si512(a + 2*8);
        const __m512i a3 = _mm512_loadu_si512(a + 3*8);
#define UPDATE(R,J) s##R##J = _mm512_add_epi64(s##R##J, \
                                  _mm512_popcnt_epi64(_mm512_and_si512(a##R, w)));
#define WEIGHT(J) { const __m512i w = _mm512_loadu_si512(b + J*8); \
                    UPDATE(0,J) UPDATE(1,J) UPDATE(2,J) UPDATE(3,J) }
        WEIGHT(0) WEIGHT(1) WEIGHT(2) WEIGHT(3) WEIGHT(4)
#undef WEIGHT
#undef UPDATE
        a += MR*8;
        b += NR*8;
    }
#define STORE(R,J) if (mr > R && nr > J) c[R*n+J] = \
                        static_cast<std::uint32_t>(_mm512_reduce_add_epi64(s##R##J));
    ALL(STORE)
#undef STORE
#undef ALL
#undef COLS
}

void gemm(const Words& a, const Words& b, std::uint32_t* c,
          std::size_t m, std::size_t n, std::size_t k) {
    const std::size_t blocks = (k + KB - 1)/KB;
    for (std::size_t i = 0; i < m; i += MR)
        for (std::size_t j = 0; j < n; j += NR)
            tile4x5(a.data() + (i/MR)*blocks*MR*8,
                    b.data() + (j/NR)*blocks*NR*8, c + i*n+j, n,
                    m-i, n-j, blocks);
}

void gemm_avx512(const std::uint64_t* a, const std::uint64_t* b,
                 std::uint32_t* c, std::size_t m, std::size_t n,
                 std::size_t k, int num_threads) {
    if (m == 0 || n == 0) return;
    const std::size_t blocks = (k + KB - 1) / KB;
    const std::size_t m_tiles = (m + MR - 1) / MR;
    const std::size_t n_tiles = (n + NR - 1) / NR;

    if (num_threads <= 1) {
        if (m_tiles <= 16) {
            // Keep compact packed_a hot in L1D and stream packed_b once per call.
            for (std::size_t jt = 0; jt < n_tiles; ++jt) {
                const std::size_t j = jt * NR;
                const std::size_t nr = n - j;
                const std::uint64_t* bp = b + jt * blocks * NR * 8;
                for (std::size_t it = 0; it < m_tiles; ++it) {
                    const std::size_t i = it * MR;
                    tile4x5(a + it * blocks * MR * 8, bp,
                            c + i * n + j, n, m - i, nr, blocks);
                }
            }
        } else {
            for (std::size_t it = 0; it < m_tiles; ++it) {
                const std::size_t i = it * MR;
                const std::size_t mr = m - i;
                const std::uint64_t* ap = a + it * blocks * MR * 8;
                for (std::size_t jt = 0; jt < n_tiles; ++jt) {
                    const std::size_t j = jt * NR;
                    tile4x5(ap, b + jt * blocks * NR * 8,
                            c + i * n + j, n, mr, n - j, blocks);
                }
            }
        }
        return;
    }

    if (m_tiles >= static_cast<std::size_t>(num_threads * 2)) {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (std::size_t it = 0; it < m_tiles; ++it) {
            const std::size_t i = it * MR;
            const std::size_t mr = m - i;
            const std::uint64_t* ap = a + it * blocks * MR * 8;
            for (std::size_t jt = 0; jt < n_tiles; ++jt) {
                const std::size_t j = jt * NR;
                tile4x5(ap, b + jt * blocks * NR * 8,
                        c + i * n + j, n, mr, n - j, blocks);
            }
        }
    } else {
        // 4 NR-panels = 20 uint32_t columns = 80 bytes (>= 64B cache line -> no false sharing).
        constexpr std::size_t J_CHUNK = 4;
        const std::size_t n_chunks = (n_tiles + J_CHUNK - 1) / J_CHUNK;
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (std::size_t jc = 0; jc < n_chunks; ++jc) {
            const std::size_t jt_begin = jc * J_CHUNK;
            const std::size_t jt_end = std::min(n_tiles, jt_begin + J_CHUNK);
            for (std::size_t jt = jt_begin; jt < jt_end; ++jt) {
                const std::size_t j = jt * NR;
                const std::size_t nr = n - j;
                const std::uint64_t* bp = b + jt * blocks * NR * 8;
                for (std::size_t it = 0; it < m_tiles; ++it) {
                    const std::size_t i = it * MR;
                    tile4x5(a + it * blocks * MR * 8, bp,
                            c + i * n + j, n, m - i, nr, blocks);
                }
            }
        }
    }
}

// FMA changes half-way cases, especially at 24 planes. Compile with FP
// contraction disabled so full groups, tails and the LUT use scalar rounding.
static inline __m512i quantize16(const float* x, float xmin, float scale, unsigned max_q) {
    const auto centered = _mm512_sub_ps(_mm512_loadu_ps(x), _mm512_set1_ps(xmin));
    const auto scaled = _mm512_mul_ps(centered, _mm512_set1_ps(scale));
    const auto rounded = _mm512_add_ps(_mm512_max_ps(scaled, _mm512_setzero_ps()),
                                       _mm512_set1_ps(0.5f));
    return _mm512_min_epu32(_mm512_cvttps_epi32(rounded), _mm512_set1_epi32(max_q));
}

void pack_activations_avx512(const float* x, std::size_t m, std::size_t k,
                             int bitplanes, std::uint64_t* packed_a,
                             TokenQuantMeta* meta, int num_threads) {
    const std::size_t rows = m * static_cast<std::size_t>(bitplanes);
    const std::size_t blocks = (k + KB - 1) / KB;
    const std::size_t total_words = ((rows + MR - 1) / MR) * blocks * MR * 8;
    std::memset(packed_a, 0, total_words * sizeof(std::uint64_t));
    if (m == 0 || k == 0) return;

    const std::uint32_t max_q = (1u << bitplanes) - 1u;
    const std::size_t groups64 = (k + 63) / 64;

    auto pack_one_token = [&](std::size_t tok) {
        const float* xm = x + tok * k;
        float xmin = xm[0], xmax = xm[0];
        for (std::size_t c = 1; c < k; ++c) {
            if (xm[c] < xmin) xmin = xm[c];
            if (xm[c] > xmax) xmax = xm[c];
        }
        const float span = xmax - xmin;
        const float delta = (span > 0.0f) ? static_cast<float>(static_cast<double>(span) / static_cast<double>(max_q)) : 0.0f;
        const float inv_delta = (span > 0.0f) ? static_cast<float>(static_cast<double>(max_q) / static_cast<double>(span)) : 0.0f;

        std::uint64_t q_sum = 0;
        alignas(64) std::uint32_t qbuf[64];

        for (std::size_t g = 0; g < groups64; ++g) {
            const std::size_t c0 = g * 64;
            const std::size_t valid = std::min<std::size_t>(64, k - c0);
            if (valid == 64 && span > 0.0f) {
                for (int v = 0; v < 64; v += 16) {
                    _mm512_store_si512(qbuf + v, quantize16(xm + c0 + v, xmin, inv_delta, max_q));
                }
                for (int u = 0; u < 64; ++u) q_sum += qbuf[u];
            } else {
                std::memset(qbuf, 0, sizeof(qbuf));
                if (span > 0.0f) {
                    for (std::size_t u = 0; u < valid; ++u) {
                        float sc = (xm[c0 + u] - xmin) * inv_delta;
                        if (sc < 0.0f) sc = 0.0f;
                        std::uint32_t qc = static_cast<std::uint32_t>(sc + 0.5f);
                        if (qc > max_q) qc = max_q;
                        qbuf[u] = qc;
                        q_sum += qc;
                    }
                }
            }

            const __m512i z0 = _mm512_load_si512(qbuf + 0);
            const __m512i z1 = _mm512_load_si512(qbuf + 16);
            const __m512i z2 = _mm512_load_si512(qbuf + 32);
            const __m512i z3 = _mm512_load_si512(qbuf + 48);

            const std::size_t blk = g / 8;
            const std::size_t w_in_blk = g % 8;
            for (int b = 0; b < bitplanes; ++b) {
                const __m512i mb = _mm512_set1_epi32(static_cast<int>(1u << b));
                const std::uint64_t m0 = static_cast<std::uint16_t>(_mm512_test_epi32_mask(z0, mb));
                const std::uint64_t m1 = static_cast<std::uint16_t>(_mm512_test_epi32_mask(z1, mb));
                const std::uint64_t m2 = static_cast<std::uint16_t>(_mm512_test_epi32_mask(z2, mb));
                const std::uint64_t m3 = static_cast<std::uint16_t>(_mm512_test_epi32_mask(z3, mb));
                const std::uint64_t word = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                const std::size_t r = tok * static_cast<std::size_t>(bitplanes) + static_cast<std::size_t>(b);
                const std::size_t idx = ((r / MR) * blocks + blk) * MR * 8 + (r % MR) * 8 + w_in_blk;
                packed_a[idx] = word;
            }
        }

        meta[tok].xmin = xmin;
        meta[tok].delta = delta;
        meta[tok].s_tilde = static_cast<float>(
            static_cast<double>(k) * static_cast<double>(xmin) +
            static_cast<double>(delta) * static_cast<double>(q_sum));
    };

    if (num_threads > 1 && m >= 4 && (bitplanes % static_cast<int>(MR) == 0)) {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (std::size_t tok = 0; tok < m; ++tok) {
            pack_one_token(tok);
        }
    } else {
        for (std::size_t tok = 0; tok < m; ++tok) {
            pack_one_token(tok);
        }
    }
}

// Eight vectors cover 128 output rows. Each weight word supplies eight
// four-bit indices, so one load of the word suffices for 32 input columns.
static inline void lookup_tile(const std::uint32_t* words, std::size_t k,
                               const std::uint32_t* tables, std::uint32_t* sums) {
    constexpr int vectors = LUT_ROWS / 16;
    __m512i acc[vectors] = {};
    for (std::size_t col = 0; col < k; col += 32, words += LUT_ROWS) {
        __m512i index[vectors];
        #pragma GCC unroll 8
        for (int r = 0; r < vectors; ++r) index[r] = _mm512_loadu_si512(words + r*16);
        for (int group = 0; group < 8; ++group) {
            const __m512i table = _mm512_loadu_si512(tables);
            tables += 16;
            #pragma GCC unroll 8
            for (int r = 0; r < vectors; ++r) {
                // VPERMD reads the low four bits of each index.
                const __m512i selected = _mm512_permutexvar_epi32(index[r], table);
                acc[r] = _mm512_add_epi32(acc[r], selected);
                index[r] = _mm512_srli_epi32(index[r], 4);
            }
        }
    }
    for (int r = 0; r < vectors; ++r) _mm512_storeu_si512(sums + 16*r, acc[r]);
}

TokenQuantMeta subset_sum_avx512(const float* x, const std::uint32_t* weights,
                                 std::size_t k, std::size_t n, int bitplanes,
                                 std::uint32_t* tables, std::uint32_t* sums, int threads) {
    float xmin = x[0], xmax = x[0];
    for (std::size_t i = 1; i < k; ++i) {
        xmin = std::min(xmin, x[i]);
        xmax = std::max(xmax, x[i]);
    }
    const unsigned max_q = (1u << bitplanes) - 1u;
    const float span = xmax - xmin;
    const float delta = span > 0 ? static_cast<float>(double(span) / max_q) : 0.0f;
    const float scale = span > 0 ? static_cast<float>(double(max_q) / span) : 0.0f;
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < k; i += 16) {
        alignas(64) std::uint32_t q[16];
        _mm512_store_si512(q, quantize16(x + i, xmin, scale, max_q));
        for (int j = 0; j < 16; j += 4) {
            // Lane mask m selects the sum of q[j+b] for every set bit b in m.
            const auto a = _mm512_maskz_set1_epi32(0xaaaa, q[j]);
            const auto b = _mm512_maskz_set1_epi32(0xcccc, q[j+1]);
            const auto c = _mm512_maskz_set1_epi32(0xf0f0, q[j+2]);
            const auto d = _mm512_maskz_set1_epi32(0xff00, q[j+3]);
            const auto table = _mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, d));
            _mm512_storeu_si512(tables + (i+j)*4, table);
            total += q[j] + q[j+1] + q[j+2] + q[j+3];
        }
    }
    const auto tile = [&](std::size_t r) {
        lookup_tile(weights + r * (k / 32), k, tables, sums + r);
    };
    if (threads > 1) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (std::size_t r = 0; r < n; r += LUT_ROWS) tile(r);
    } else {
        for (std::size_t r = 0; r < n; r += LUT_ROWS) tile(r);
    }
    return {xmin, delta, static_cast<float>(double(k)*xmin + double(delta)*total)};
}
