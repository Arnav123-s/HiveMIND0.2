#include "kernel.h"
#include <algorithm>
#include <arm_neon.h>

namespace {
constexpr std::size_t words = KB / 64;
// Four 128-bit vectors per block, each contributing at most 16 per u16 lane.
constexpr std::size_t max_blocks = UINT16_MAX / (KB / 8);

inline std::uint32_t sum_lanes(uint16x8_t v) {
#if defined(__aarch64__)
    return vaddlvq_u16(v);
#else
    const uint64x2_t pair = vpaddlq_u32(vpaddlq_u16(v));
    return static_cast<std::uint32_t>(vgetq_lane_u64(pair, 0) + vgetq_lane_u64(pair, 1));
#endif
}

inline uint8x16_t load_bytes(const std::uint64_t* p) {
    return vreinterpretq_u8_u64(vld1q_u64(p));
}

template<std::size_t Rows>
void row_counts(const std::uint64_t* panel, std::size_t depth, std::uint32_t* out) {
    uint16x8_t sums[Rows] = {};
    for (std::size_t p = 0; p < depth; ++p, panel += Rows * words)
        for (std::size_t r = 0; r < Rows; ++r)
            for (std::size_t w = 0; w < words; w += 2) {
                const auto bits = load_bytes(panel + r * words + w);
                sums[r] = vpadalq_u8(sums[r], vcntq_u8(bits));
            }
    for (std::size_t r = 0; r < Rows; ++r) out[r] = sum_lanes(sums[r]);
}

// Process half the four-row panel at once so the compiler can keep the
// ten accumulators, inputs and popcount temporaries in vector registers.
constexpr std::size_t tile_rows = MR / 2;
void tile(const std::uint64_t* a, const std::uint64_t* b, std::uint32_t* c,
          std::size_t n, std::size_t mr, std::size_t nr, std::size_t depth,
          const std::uint32_t* a_ones, const std::uint32_t* b_ones, bool add) {
    uint16x8_t matches[tile_rows][NR] = {};
    for (std::size_t p = 0; p < depth; ++p) {
        for (std::size_t w = 0; w < words; w += 2) {
            uint8x16_t inverted[tile_rows];
            for (std::size_t r = 0; r < tile_rows; ++r)
                inverted[r] = vmvnq_u8(load_bytes(a + (p * MR + r) * words + w));
            for (std::size_t j = 0; j < NR; ++j) {
                const auto weight = load_bytes(b + (p * NR + j) * words + w);
                for (std::size_t r = 0; r < tile_rows; ++r) {
                    const auto xnor = veorq_u8(inverted[r], weight);
                    matches[r][j] = vpadalq_u8(matches[r][j], vcntq_u8(xnor));
                }
            }
        }
    }
    // 2*popcount(A & B) = matches + ones(A) + ones(B) - padded width.
    // Every zero-padded bit counts as one match and cancels here.
    for (std::size_t r = 0; r < mr; ++r)
        for (std::size_t j = 0; j < nr; ++j) {
            const auto total = sum_lanes(matches[r][j]) + a_ones[r] + b_ones[j];
            auto& dst = c[r * n + j];
            dst = (add ? dst : 0u) + (total - depth * KB) / 2;
        }
}
} // namespace

#include "xnor_tiles.inc"

void gemm_neon(const std::uint64_t* a, const std::uint64_t* b,
               std::uint32_t* c, std::size_t m, std::size_t n,
               std::size_t k, int num_threads) {
    xnor_tiles(a, b, c, m, n, k, num_threads);
}
