#include "kernel.h"
#include <immintrin.h>

namespace {
using Vec = __m512i;
constexpr int lanes = 32, height = 4;

inline Vec unpack(unsigned bits) {
    return _mm512_maskz_set1_epi16(bits, 1);
}
inline Vec load(const void* p) { return _mm512_loadu_si512(p); }
inline Vec update(Vec s, Vec a, Vec b) {
    return _mm512_add_epi32(s, _mm512_madd_epi16(a, b));
}
inline int reduce(Vec s) { return _mm512_reduce_add_epi32(s); }
}

#define PREFILL prefill16_avx512
#include "prefill_simd.inc"
