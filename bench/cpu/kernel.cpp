#include "kernel.h"
#include <immintrin.h>

// K-block-major within each panel: five successive 64-byte B vectors.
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
