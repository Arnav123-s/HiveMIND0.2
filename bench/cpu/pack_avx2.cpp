#include "kernel.h"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

namespace {

// Narrow one byte of 32 quantized values, undoing the lane-local pack order.
inline __m256i gather_bytes(const __m256i* q, int shift) {
    auto byte = [shift](__m256i v) {
        return _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(shift)), _mm256_set1_epi32(255));
    };
    const auto lo = _mm256_packus_epi32(byte(q[0]), byte(q[1]));
    const auto hi = _mm256_packus_epi32(byte(q[2]), byte(q[3]));
    return _mm256_permutevar8x32_epi32(_mm256_packus_epi16(lo, hi),
                                       _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

} // namespace

void pack_activations_avx2(const float* x, std::size_t m, std::size_t k,
                           int bitplanes, std::uint64_t* packed_a,
                           TokenQuantMeta* meta, int num_threads) {
    if (!m || !k) return;
    const std::size_t blocks = (k + KB - 1) / KB;
    const std::size_t tiles = (m * bitplanes + MR - 1) / MR;
    std::memset(packed_a, 0, tiles * blocks * MR * 8 * sizeof(*packed_a));
    const std::uint32_t max_q = (1u << bitplanes) - 1;

    auto pack_token = [&](std::size_t t) {
        const float* row = x + t * k;
        float xmin = row[0], xmax = row[0];
        for (std::size_t i = 1; i < k; ++i) {
            xmin = std::min(xmin, row[i]);
            xmax = std::max(xmax, row[i]);
        }
        const float span = xmax - xmin;
        const float delta = span > 0 ? float(double(span) / max_q) : 0.0f;
        const float scale = span > 0 ? float(double(max_q) / span) : 0.0f;
        const auto vmin = _mm256_set1_ps(xmin);
        const auto vscale = _mm256_set1_ps(scale);
        std::uint64_t sum = 0;
        for (std::size_t col = 0; col < k && span > 0; col += 64) {
            // Padding with xmin contributes zero to the planes and the sum.
            const float* src = row + col;
            alignas(32) float tail[64];
            if (k - col < 64) {
                std::fill_n(tail, 64, xmin);
                std::copy_n(src, k - col, tail);
                src = tail;
            }
            __m256i q[8];
            __m256i partial = _mm256_setzero_si256();
            for (int i = 0; i < 8; ++i) {
                const auto diff = _mm256_sub_ps(_mm256_loadu_ps(src + i * 8), vmin);
                // As in scalar, round the FP32 product before adding 0.5.
                const auto scaled = _mm256_mul_ps(diff, vscale);
                const auto rounded = _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_set1_ps(0.5f)));
                q[i] = _mm256_min_epu32(rounded, _mm256_set1_epi32(max_q));
                partial = _mm256_add_epi32(partial, q[i]);
            }
            // Eight 24-bit values fit in each lane. Widen before the next group.
            alignas(32) std::uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), partial);
            for (auto lane : lanes) sum += lane;

            for (int base = 0; base < bitplanes; base += 8) {
                auto lo = gather_bytes(q, base);
                auto hi = gather_bytes(q + 4, base);
                for (int b = base + 7; b >= base; --b) {
                    if (b < bitplanes) {
                        const auto low = std::uint32_t(_mm256_movemask_epi8(lo));
                        const auto high = std::uint32_t(_mm256_movemask_epi8(hi));
                        const std::size_t r = t * bitplanes + b;
                        const std::size_t tile = (r / MR) * blocks + col / KB;
                        packed_a[(tile * MR + r % MR) * 8 + (col % KB) / 64] =
                            low | (std::uint64_t(high) << 32);
                    }
                    lo = _mm256_add_epi8(lo, lo);
                    hi = _mm256_add_epi8(hi, hi);
                }
            }
        }
        meta[t] = {xmin, delta, float(double(k) * xmin + double(delta) * sum)};
    };

    if (num_threads > 1 && m >= 4 && bitplanes % MR == 0) {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (std::size_t t = 0; t < m; ++t) pack_token(t);
    } else {
        for (std::size_t t = 0; t < m; ++t) pack_token(t);
    }
}
