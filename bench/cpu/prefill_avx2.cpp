#include "kernel.h"
#include <immintrin.h>

namespace {
using Vec = __m256i;
constexpr int lanes = 16, height = 2;

inline Vec unpack(unsigned bits) {
    const auto mask = _mm256_setr_epi16(1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,-32768);
    const auto present = _mm256_and_si256(mask, _mm256_set1_epi16(short(bits)));
    return _mm256_srli_epi16(_mm256_cmpeq_epi16(present, mask), 15);
}
inline Vec load(const void* p) { return _mm256_loadu_si256(static_cast<const Vec*>(p)); }
inline Vec update(Vec s, Vec a, Vec b) {
    return _mm256_add_epi32(s, _mm256_madd_epi16(a, b));
}
inline int reduce(Vec s) {
    auto v = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v, 4)));
}
}

#define PREFILL prefill16_avx2
#include "prefill_simd.inc"
