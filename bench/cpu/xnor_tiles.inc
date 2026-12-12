// Shared traversal for the AVX2 and NEON 4x5 kernels. Each ISA supplies
// row_counts, tile, tile_rows, words per block and a safe max_blocks depth.
static void xnor_tiles(const std::uint64_t* a, const std::uint64_t* b,
                       std::uint32_t* c, std::size_t m, std::size_t n,
                       std::size_t k, int num_threads) {
    if (!m || !n || !k) return;
    const std::size_t blocks = (k + KB - 1) / KB;
    // Reuse row counts across tiles without allocating a per-call workspace.
    constexpr std::size_t group_m = 16 * MR, group_n = 8 * NR;
#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static) num_threads(num_threads) if(num_threads > 1)
#else
    (void)num_threads;
#endif
    for (std::size_t row = 0; row < m; row += group_m) {
        for (std::size_t col = 0; col < n; col += group_n) {
            const auto rows = std::min(group_m, m - row);
            const auto cols = std::min(group_n, n - col);
            for (std::size_t p = 0; p < blocks; p += max_blocks) {
                const auto depth = std::min(max_blocks, blocks - p);
                const auto* ap = a + (row * blocks + p * MR) * words;
                std::uint32_t a_ones[group_m], b_ones[NR];
                for (std::size_t i = 0; i < rows; i += MR)
                    row_counts<MR>(ap + i * blocks * words, depth, a_ones + i);
                for (std::size_t j = 0; j < cols; j += NR) {
                    const auto* bp = b + ((col + j) * blocks + p * NR) * words;
                    row_counts<NR>(bp, depth, b_ones);
                    for (std::size_t i = 0; i < rows; i += tile_rows) {
                        const auto offset = (i / MR * MR * blocks + i % MR) * words;
                        tile(ap + offset, bp, c + (row + i) * n + col + j,
                             n, std::min(tile_rows, rows - i), std::min(NR, cols - j),
                             depth, a_ones + i, b_ones, p != 0);
                    }
                }
            }
        }
    }
}
