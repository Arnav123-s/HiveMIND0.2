#include "kernel.h"
#include <algorithm>
#include <cstring>

// Match pack_activations_scalar, including rounding the product in FP32
// before adding 0.5. Only the storage of the quantized values changes.
void pack_prefill16(const float* x, std::size_t m, std::size_t k, std::uint64_t* a,
                    TokenQuantMeta* meta, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && m >= 4)
    for (std::size_t t = 0; t < m; ++t) {
        const float* row = x + t*k;
        float lo = row[0], hi = row[0];
        for (std::size_t j = 1; j < k; ++j) {
            lo = std::min(lo, row[j]);
            hi = std::max(hi, row[j]);
        }
        const float span = hi - lo;
        const float delta = span > 0 ? float(double(span) / 65535) : 0;
        const float scale = span > 0 ? float(65535.0 / span) : 0;
        std::uint32_t sum = 0;
        for (std::size_t j = 0; j < k; j += 4) {
            std::int16_t centered[4];
            for (int i = 0; i < 4; ++i) {
                const float product = (row[j+i] - lo) * scale;
                const auto q = std::min(std::uint32_t(product + 0.5f), 65535u);
                sum += q;
                centered[i] = std::int16_t(int(q) - 32768);
            }
            std::memcpy(a + (t*k+j)/4, centered, sizeof(centered));
        }
        meta[t] = {lo, delta, float(double(k)*lo + double(delta)*sum)};
    }
}

// Scalar variant: keep a tile of four-token subset sums local. Each
// four-bit selection from B indexes the same combination for every token.
void prefill16_scalar(const std::uint64_t* a, const std::uint64_t* b,
                      const std::uint32_t* pop, std::uint32_t* out,
                      std::size_t m, std::size_t n, std::size_t k, int threads) {
    constexpr std::size_t depth = 128;
    const auto blocks = (k + KB - 1) / KB;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (std::size_t first = 0; first < m; first += MR) {
        const auto rows = std::min(MR, m - first);
        std::int32_t table[depth/4][16][MR];
        for (std::size_t start = 0; start < k; start += depth) {
            const auto len = std::min(depth, k - start);
            for (std::size_t p = 0; p < len/4; ++p) {
                for (std::size_t t = 0; t < rows; ++t) {
                    std::int16_t v[4];
                    std::memcpy(v, a + ((first+t)*k+start)/4 + p, sizeof(v));
                    table[p][0][t] = 0;
                    for (int i = 0; i < 4; ++i)
                        for (int u = 0; u < (1<<i); ++u)
                            table[p][(1<<i)+u][t] = table[p][u][t] + v[i];
                }
            }
            for (std::size_t r = 0; r < n; ++r) {
                const auto base = ((r/NR*blocks + start/KB)*NR + r%NR)*8 + start%KB/64;
                std::int32_t sums[MR] = {};
                for (std::size_t w = 0; w < len/64; ++w) {
                    auto bits = b[base+w];
                    for (int i = 0; i < 16; ++i, bits >>= 4) {
                        const auto* part = table[w*16+i][bits & 15];
                        for (std::size_t t = 0; t < rows; ++t) sums[t] += part[t];
                    }
                }
                for (std::size_t t = 0; t < rows; ++t) {
                    auto& dst = out[(first+t)*n+r];
                    dst = (start ? dst : 32768u*pop[r]) + sums[t];
                }
            }
        }
    }
}
