#include "kernel.h"
#include <algorithm>
#include <cstring>

#if defined(__x86_64__)
#include <cpuid.h>
#endif

bool cpu_has_avx512_vpopcntdq() {
#if defined(__x86_64__)
    if (!avx512_compiled) return false;
    unsigned a, b, c, d;
    constexpr unsigned required = bit_AVX | bit_OSXSAVE;
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & required) != required) return false;
    // XGETBV itself is illegal without OSXSAVE. Check XMM, YMM, opmask
    // and both ZMM state components before calling into the vector object.
    __asm__("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    if ((a & 0xe6) != 0xe6) return false;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
           (b & bit_AVX512F) && (c & bit_AVX512VPOPCNTDQ);
#else
    return false;
#endif
}

// Pure 64-bit SWAR popcount fallback when hardware POPCNT is unavailable.
static inline std::uint32_t swar_popcnt64(std::uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<std::uint32_t>((x * 0x0101010101010101ULL) >> 56);
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("popcnt,no-avx,no-avx2,no-avx512f"), optimize("no-tree-vectorize")))
static void tile4x5_scalar_hwpopcnt(const std::uint64_t* a, const std::uint64_t* b,
                                    std::uint32_t* c, std::size_t n,
                                    std::size_t mr, std::size_t nr,
                                    std::size_t blocks, std::size_t last_words) {
    std::uint32_t s[MR][NR] = {};
    for (std::size_t p = 0; p < blocks; ++p) {
        const std::size_t w_end = (p + 1 == blocks) ? last_words : 8;
        for (std::size_t w = 0; w < w_end; ++w) {
            const std::uint64_t a0 = a[0 * 8 + w];
            const std::uint64_t a1 = a[1 * 8 + w];
            const std::uint64_t a2 = a[2 * 8 + w];
            const std::uint64_t a3 = a[3 * 8 + w];

            const std::uint64_t b0 = b[0 * 8 + w];
            const std::uint64_t b1 = b[1 * 8 + w];
            const std::uint64_t b2 = b[2 * 8 + w];
            const std::uint64_t b3 = b[3 * 8 + w];
            const std::uint64_t b4 = b[4 * 8 + w];

            s[0][0] += static_cast<std::uint32_t>(__builtin_popcountll(a0 & b0));
            s[0][1] += static_cast<std::uint32_t>(__builtin_popcountll(a0 & b1));
            s[0][2] += static_cast<std::uint32_t>(__builtin_popcountll(a0 & b2));
            s[0][3] += static_cast<std::uint32_t>(__builtin_popcountll(a0 & b3));
            s[0][4] += static_cast<std::uint32_t>(__builtin_popcountll(a0 & b4));

            s[1][0] += static_cast<std::uint32_t>(__builtin_popcountll(a1 & b0));
            s[1][1] += static_cast<std::uint32_t>(__builtin_popcountll(a1 & b1));
            s[1][2] += static_cast<std::uint32_t>(__builtin_popcountll(a1 & b2));
            s[1][3] += static_cast<std::uint32_t>(__builtin_popcountll(a1 & b3));
            s[1][4] += static_cast<std::uint32_t>(__builtin_popcountll(a1 & b4));

            s[2][0] += static_cast<std::uint32_t>(__builtin_popcountll(a2 & b0));
            s[2][1] += static_cast<std::uint32_t>(__builtin_popcountll(a2 & b1));
            s[2][2] += static_cast<std::uint32_t>(__builtin_popcountll(a2 & b2));
            s[2][3] += static_cast<std::uint32_t>(__builtin_popcountll(a2 & b3));
            s[2][4] += static_cast<std::uint32_t>(__builtin_popcountll(a2 & b4));

            s[3][0] += static_cast<std::uint32_t>(__builtin_popcountll(a3 & b0));
            s[3][1] += static_cast<std::uint32_t>(__builtin_popcountll(a3 & b1));
            s[3][2] += static_cast<std::uint32_t>(__builtin_popcountll(a3 & b2));
            s[3][3] += static_cast<std::uint32_t>(__builtin_popcountll(a3 & b3));
            s[3][4] += static_cast<std::uint32_t>(__builtin_popcountll(a3 & b4));
        }
        a += MR * 8;
        b += NR * 8;
    }
    const std::size_t rmax = std::min(mr, MR);
    const std::size_t jmax = std::min(nr, NR);
    for (std::size_t r = 0; r < rmax; ++r) {
        for (std::size_t j = 0; j < jmax; ++j) {
            c[r * n + j] = s[r][j];
        }
    }
}
#endif

__attribute__((optimize("no-tree-vectorize")))
static void tile4x5_scalar_swar(const std::uint64_t* a, const std::uint64_t* b,
                                std::uint32_t* c, std::size_t n,
                                std::size_t mr, std::size_t nr,
                                std::size_t blocks, std::size_t last_words) {
    std::uint32_t s[MR][NR] = {};
    for (std::size_t p = 0; p < blocks; ++p) {
        const std::size_t w_end = (p + 1 == blocks) ? last_words : 8;
        for (std::size_t w = 0; w < w_end; ++w) {
            for (std::size_t r = 0; r < MR; ++r) {
                const std::uint64_t ar = a[r * 8 + w];
                for (std::size_t j = 0; j < NR; ++j) {
                    s[r][j] += swar_popcnt64(ar & b[j * 8 + w]);
                }
            }
        }
        a += MR * 8;
        b += NR * 8;
    }
    const std::size_t rmax = std::min(mr, MR);
    const std::size_t jmax = std::min(nr, NR);
    for (std::size_t r = 0; r < rmax; ++r) {
        for (std::size_t j = 0; j < jmax; ++j) {
            c[r * n + j] = s[r][j];
        }
    }
}

void gemm_scalar(const std::uint64_t* a, const std::uint64_t* b,
                 std::uint32_t* c, std::size_t m, std::size_t n,
                 std::size_t k, int num_threads) {
    if (m == 0 || n == 0 || k == 0) return;
    const std::size_t blocks = (k + KB - 1) / KB;
    const std::size_t last_words = ((k - (blocks - 1) * KB) + 63) / 64;
    const std::size_t m_tiles = (m + MR - 1) / MR;
    const std::size_t n_tiles = (n + NR - 1) / NR;

#if defined(__x86_64__) || defined(_M_X64)
    const bool has_popcnt = __builtin_cpu_supports("popcnt");
    auto tile_fn = has_popcnt ? tile4x5_scalar_hwpopcnt : tile4x5_scalar_swar;
#else
    auto tile_fn = tile4x5_scalar_swar;
#endif

    if (num_threads <= 1) {
        if (m_tiles <= 16) {
            for (std::size_t jt = 0; jt < n_tiles; ++jt) {
                const std::size_t j = jt * NR;
                const std::size_t nr = n - j;
                const std::uint64_t* bp = b + jt * blocks * NR * 8;
                for (std::size_t it = 0; it < m_tiles; ++it) {
                    const std::size_t i = it * MR;
                    tile_fn(a + it * blocks * MR * 8, bp,
                            c + i * n + j, n, m - i, nr, blocks, last_words);
                }
            }
        } else {
            for (std::size_t it = 0; it < m_tiles; ++it) {
                const std::size_t i = it * MR;
                const std::size_t mr = m - i;
                const std::uint64_t* ap = a + it * blocks * MR * 8;
                for (std::size_t jt = 0; jt < n_tiles; ++jt) {
                    const std::size_t j = jt * NR;
                    tile_fn(ap, b + jt * blocks * NR * 8,
                            c + i * n + j, n, mr, n - j, blocks, last_words);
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
                tile_fn(ap, b + jt * blocks * NR * 8,
                        c + i * n + j, n, mr, n - j, blocks, last_words);
            }
        }
    } else {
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
                    tile_fn(a + it * blocks * MR * 8, bp,
                            c + i * n + j, n, m - i, nr, blocks, last_words);
                }
            }
        }
    }
}

void pack_activations_scalar(const float* x, std::size_t m, std::size_t k,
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
        std::uint64_t planes[24];

        for (std::size_t g = 0; g < groups64; ++g) {
            for (int b = 0; b < bitplanes; ++b) planes[b] = 0;
            const std::size_t c0 = g * 64;
            const std::size_t valid = std::min<std::size_t>(64, k - c0);
            if (span > 0.0f) {
                for (std::size_t u = 0; u < valid; ++u) {
                    float sc = (xm[c0 + u] - xmin) * inv_delta;
                    if (sc < 0.0f) sc = 0.0f;
                    std::uint32_t qc = static_cast<std::uint32_t>(sc + 0.5f);
                    if (qc > max_q) qc = max_q;
                    q_sum += qc;
                    std::uint32_t rem = qc;
                    int b = 0;
                    while (rem != 0) {
                        planes[b] |= static_cast<std::uint64_t>(rem & 1u) << u;
                        rem >>= 1;
                        ++b;
                    }
                }
            }
            const std::size_t blk = g / 8;
            const std::size_t w_in_blk = g % 8;
            for (int b = 0; b < bitplanes; ++b) {
                const std::size_t r = tok * static_cast<std::size_t>(bitplanes) + static_cast<std::size_t>(b);
                const std::size_t idx = ((r / MR) * blocks + blk) * MR * 8 + (r % MR) * 8 + w_in_blk;
                packed_a[idx] = planes[b];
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
