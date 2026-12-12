#include <algorithm>
#include <cstring>

// Compute one register tile directly from the existing NR=5 weight panel.
// SIMD lanes run along K. Expand each group of bits once for all live
// tokens. K <= 32768 bounds even an all-ones uncentered dot by INT32_MAX.
namespace {
template<int Rows>
inline void tile(const std::uint64_t* a, const std::uint64_t* b, const std::uint32_t* pop,
                 std::uint32_t* out, std::size_t n, std::size_t k, std::size_t cols) {
    Vec sums[Rows][NR] = {};
    for (std::size_t p = 0; p < k; p += KB, b += NR*8) {
        const auto end = std::min(KB, k-p);
        for (std::size_t j = 0; j < end; j += lanes) {
            Vec x[Rows];
            for (int t = 0; t < Rows; ++t) x[t] = load(a + (t*k+p+j)/4);
            for (std::size_t r = 0; r < NR; ++r) {
                unsigned bits = 0;
                std::memcpy(&bits, reinterpret_cast<const unsigned char*>(b+r*8) + j/8, lanes/8);
                const auto w = unpack(bits);
                for (int t = 0; t < Rows; ++t) sums[t][r] = update(sums[t][r], x[t], w);
            }
        }
    }
    for (int t = 0; t < Rows; ++t)
        for (std::size_t r = 0; r < cols; ++r)
            out[t*n+r] = 32768u*pop[r] + reduce(sums[t][r]);
}
} // namespace

void PREFILL(const std::uint64_t* a, const std::uint64_t* b,
             const std::uint32_t* pop, std::uint32_t* out,
             std::size_t m, std::size_t n, std::size_t k, int threads) {
    const auto blocks = (k + KB - 1) / KB;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
    for (std::size_t r = 0; r < n; r += NR) {
        const auto* weights = b + r * blocks * 8;
        const auto cols = std::min(NR, n-r);
        std::size_t t = 0;
        for (; t+height <= m; t += height)
            tile<height>(a+t*k/4, weights, pop+r, out+t*n+r, n, k, cols);
        if constexpr (height == 4) {
            if (m-t >= 2) {
                tile<2>(a+t*k/4, weights, pop+r, out+t*n+r, n, k, cols);
                t += 2;
            }
        }
        if (t < m) tile<1>(a+t*k/4, weights, pop+r, out+t*n+r, n, k, cols);
    }
}
