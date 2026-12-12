#include "kernel.h"
#include <immintrin.h>

// Fused 16-plane projection. Each byte of a weight panel contains two
// successive K nibbles for one of 32 output rows. A byte shuffle looks up
// the weighted XNOR popcount for four planes and four input bits at once.
namespace {
constexpr std::size_t width = XNOR16_ROWS;

struct NibbleCounts {
    alignas(16) std::uint8_t count[16][16] = {};
    constexpr NibbleCounts() {
        for (int a = 0; a < 16; ++a)
            for (int b = 0; b < 16; ++b)
                for (int bit = 0; bit < 4; ++bit)
                    count[a][b] += ((15 ^ a ^ b) >> bit) & 1;
    }
};
constexpr NibbleCounts xnor{};

struct Tables {
    // 4 groups of 4 planes, one 16-entry lookup per 4 input bits.
    __m128i lut[4][XNOR16_MAX_K / 4];
    std::uint32_t sum = 0;

    Tables(const std::uint64_t* a, std::size_t k) {
        const std::size_t blocks = (k + KB - 1) / KB;
        for (int group = 0; group < 4; ++group) {
            for (std::size_t col = 0; col < k; col += 64) {
                const auto* panel = a + (group * blocks + col / KB) * MR * 8 + col % KB / 64;
                std::uint64_t planes[4];
                for (int i = 0; i < 4; ++i) planes[i] = panel[i * 8];
                for (int shift = 0; shift < 64; shift += 4) {
                    auto counts = [&](int plane) {
                        const auto nibble = (planes[plane] >> shift) & 15;
                        return _mm_load_si128(reinterpret_cast<const __m128i*>(xnor.count[nibble]));
                    };
                    // No carry between bytes. A lookup is at most 4 * 15.
                    const auto lo = _mm_add_epi8(counts(0), _mm_slli_epi16(counts(1), 1));
                    const auto hi = _mm_add_epi8(counts(2), _mm_slli_epi16(counts(3), 1));
                    const auto v = _mm_add_epi8(lo, _mm_slli_epi16(hi, 2));
                    lut[group][(col + shift) / 4] = v;
                    // Matching all-one weights counts the activation's set bits.
                    sum += _mm_extract_epi8(v, 15) << (4 * group);
                }
            }
        }
    }
};

inline __m256i lookup(const __m128i* lut, __m256i indices) {
    return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(*lut), indices);
}

void project(const Tables& t, const std::uint8_t* weights, const std::uint32_t* row_popcnt,
             std::uint32_t* out, std::size_t k) {
    const auto mask = _mm256_set1_epi8(15);
    const auto zero = _mm256_setzero_si256();
    __m256i acc[4] = {};
    for (int group = 0; group < 4; ++group) {
        auto low = zero, high = zero;
        for (std::size_t i = 0; i < k / 4; i += 4) {
            const auto* w = reinterpret_cast<const __m256i*>(weights + i / 2 * width);
            const auto u = _mm256_loadu_si256(w);
            const auto v = _mm256_loadu_si256(w + 1);
            const auto* l = t.lut[group] + i;
            const auto a = _mm256_add_epi8(lookup(l, _mm256_and_si256(u, mask)),
                lookup(l + 1, _mm256_and_si256(_mm256_srli_epi16(u, 4), mask)));
            const auto b = _mm256_add_epi8(lookup(l + 2, _mm256_and_si256(v, mask)),
                lookup(l + 3, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask)));
            // 4 * 60 <= 255 and 4096 * 15 <= 65535.
            const auto total = _mm256_add_epi8(a, b);
            low = _mm256_add_epi16(low, _mm256_unpacklo_epi8(total, zero));
            high = _mm256_add_epi16(high, _mm256_unpackhi_epi8(total, zero));
        }
        // Undo the lane-local unpacks before widening to 32-bit sums.
        const __m256i halves[] = {_mm256_permute2x128_si256(low, high, 0x20),
                                  _mm256_permute2x128_si256(low, high, 0x31)};
        for (int j = 0; j < 4; ++j) {
            const auto x = j % 2 ? _mm256_extracti128_si256(halves[j/2], 1)
                                 : _mm256_castsi256_si128(halves[j/2]);
            acc[j] = _mm256_add_epi32(acc[j], _mm256_sll_epi32(_mm256_cvtepu16_epi32(x), _mm_cvtsi32_si128(4*group)));
        }
    }
    // 2 * dot(q,B) = weighted matches + sum(q) - 65535 * zeros(B).
    for (int j = 0; j < 4; ++j) {
        const auto ones = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_popcnt + j*8));
        const auto zeros = _mm256_sub_epi32(_mm256_set1_epi32(k), ones);
        const auto bias = _mm256_mullo_epi32(zeros, _mm256_set1_epi32(65535));
        const auto twice = _mm256_sub_epi32(_mm256_add_epi32(acc[j], _mm256_set1_epi32(t.sum)), bias);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j*8), _mm256_srli_epi32(twice, 1));
    }
}
} // namespace

void xnor16_avx2(const std::uint64_t* a, const std::uint8_t* weights,
                 const std::uint32_t* row_popcnt, std::uint32_t* out,
                 std::size_t m, std::size_t n, std::size_t k, int threads) {
    const auto stride = 16 * ((k + KB - 1) / KB) * 8;
    auto token = [&](std::size_t i) {
        const Tables t(a + i * stride, k);
        auto panel = [&](std::size_t j) {
            project(t, weights + j * (k / 8), row_popcnt + j, out + i * n + j, k);
        };
        if (threads > 1 && m == 1) {
            #pragma omp parallel for schedule(static) num_threads(threads)
            for (std::size_t j = 0; j < n; j += width) panel(j);
        } else {
            for (std::size_t j = 0; j < n; j += width) panel(j);
        }
    };
    if (threads > 1 && m > 1) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (std::size_t i = 0; i < m; ++i) token(i);
    } else {
        for (std::size_t i = 0; i < m; ++i) token(i);
    }
}
