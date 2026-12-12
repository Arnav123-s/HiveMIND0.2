#include "kernel.h"
#include <algorithm>
#include <immintrin.h>

namespace {
constexpr std::size_t tile_rows = MR;
constexpr std::size_t words = KB / 64;
// Two 256-bit vectors per block, at most 16 set bits per byte accumulator.
constexpr std::size_t max_blocks = UINT8_MAX / (KB / 32);

inline __m256i load(const std::uint64_t* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline __m256i byte_counts(__m256i x) {
    const auto lut = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
                                      0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const auto mask = _mm256_set1_epi8(15);
    const auto lo = _mm256_and_si256(x, mask);
    const auto hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}

inline std::uint32_t sum_bytes(__m256i v) {
    const auto s = _mm256_sad_epu8(v, _mm256_setzero_si256());
    const auto pair = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return _mm_cvtsi128_si32(_mm_add_epi64(pair, _mm_srli_si128(pair, 8)));
}

template<std::size_t Rows>
void row_counts(const std::uint64_t* panel, std::size_t depth, std::uint32_t* out) {
    for (std::size_t r = 0; r < Rows; ++r) {
        auto sum = _mm256_setzero_si256();
        for (std::size_t p = 0; p < depth; ++p)
            for (std::size_t w = 0; w < words; w += 4)
                sum = _mm256_add_epi8(sum, byte_counts(load(panel + (p * Rows + r) * words + w)));
        out[r] = sum_bytes(sum);
    }
}

void tile(const std::uint64_t* a, const std::uint64_t* b, std::uint32_t* c,
          std::size_t n, std::size_t mr, std::size_t nr, std::size_t depth,
          const std::uint32_t* a_ones, const std::uint32_t* b_ones, bool add) {
    for (std::size_t r = 0; r < mr; ++r) {
        __m256i matches[NR] = {};
        for (std::size_t p = 0; p < depth; ++p) {
            for (std::size_t w = 0; w < words; w += 4) {
                const auto inverted = _mm256_xor_si256(load(a + (p*MR + r)*words + w),
                                                       _mm256_set1_epi8(-1));
                for (std::size_t j = 0; j < NR; ++j) {
                    const auto xnor = _mm256_xor_si256(inverted, load(b + (p*NR + j)*words + w));
                    matches[j] = _mm256_add_epi8(matches[j], byte_counts(xnor));
                }
            }
        }
        // Every zero-padded bit contributes a match, so subtract padded K.
        for (std::size_t j = 0; j < nr; ++j) {
            const auto total = sum_bytes(matches[j]) + a_ones[r] + b_ones[j];
            auto& dst = c[r*n + j];
            dst = (add ? dst : 0u) + (total - depth * KB) / 2;
        }
    }
}
} // namespace

#include "xnor_tiles.inc"

void gemm_avx2(const std::uint64_t* a, const std::uint64_t* b,
               std::uint32_t* c, std::size_t m, std::size_t n,
               std::size_t k, int num_threads) {
    xnor_tiles(a, b, c, m, n, k, num_threads);
}
