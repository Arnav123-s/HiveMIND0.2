// Count a 512-bit XNOR in chunks, then weight each of the 31 planes in
// 64-bit lanes. The high plane has a negative coefficient. The K limit in
// hm_create bounds both the partial and the horizontal sums.
#include "hm_simd.h"
#include "kernel.h"
constexpr size_t PLANES = 31;

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2")))
static inline __m256i count_bytes(__m256i x) {
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4));
    const __m256i mask = _mm256_set1_epi8(15);
    const __m256i lo = _mm256_and_si256(x,mask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x,4),mask);
    return _mm256_add_epi8(_mm256_shuffle_epi8(table,lo),_mm256_shuffle_epi8(table,hi));
}

__attribute__((target("avx2")))
int64_t hm_simd_xnor(const uint64_t* a, const uint64_t* b, size_t blocks) {
    __m256i sum = _mm256_setzero_si256();
    for (size_t block=0; block<blocks; ++block) {
        auto ap = reinterpret_cast<const __m256i*>(a+block*MR*PLANES*8);
        auto bp = reinterpret_cast<const __m256i*>(b+block*NR*8);
        const __m256i lo = _mm256_xor_si256(_mm256_loadu_si256(bp),_mm256_set1_epi8(-1));
        const __m256i hi = _mm256_xor_si256(_mm256_loadu_si256(bp+1),_mm256_set1_epi8(-1));
        for (size_t p=0; p<PLANES; ++p) {
            auto left = count_bytes(_mm256_xor_si256(_mm256_loadu_si256(ap+2*p),lo));
            auto right = count_bytes(_mm256_xor_si256(_mm256_loadu_si256(ap+2*p+1),hi));
            auto counts = _mm256_sad_epu8(_mm256_add_epi8(left,right),_mm256_setzero_si256());
            auto term = _mm256_sll_epi64(counts,_mm_cvtsi32_si128(int(p)));
            sum = p==PLANES-1 ? _mm256_sub_epi64(sum,term) : _mm256_add_epi64(sum,term);
        }
    }
    int64_t lanes[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes),sum);
    return lanes[0]+lanes[1]+lanes[2]+lanes[3];
}

#elif defined(__arm__) || defined(__aarch64__)
#include <arm_neon.h>

int64_t hm_simd_xnor(const uint64_t* a, const uint64_t* b, size_t blocks) {
    int64x2_t sum = vdupq_n_s64(0);
    for (size_t block=0; block<blocks; ++block) {
        auto ap = reinterpret_cast<const uint8_t*>(a+block*MR*PLANES*8);
        auto bp = reinterpret_cast<const uint8_t*>(b+block*NR*8);
        uint8x16_t inverted[4];
        for (int i=0; i<4; ++i) inverted[i] = vmvnq_u8(vld1q_u8(bp+16*i));
        for (size_t p=0; p<PLANES; ++p) {
            uint8x16_t bytes = vdupq_n_u8(0);
            for (int i=0; i<4; ++i) {
                auto xnor = veorq_u8(vld1q_u8(ap+p*64+16*i),inverted[i]);
                bytes = vaddq_u8(bytes,vcntq_u8(xnor)); // <= 32 per byte
            }
            auto counts = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(bytes)));
            auto term = vreinterpretq_s64_u64(vshlq_u64(counts,vdupq_n_s64(p)));
            sum = p==PLANES-1 ? vsubq_s64(sum,term) : vaddq_s64(sum,term);
        }
    }
    return vgetq_lane_s64(sum,0)+vgetq_lane_s64(sum,1);
}

// ARMv7 NEON flushes subnormals, even when scalar VFP preserves them.
// Form the two rounded row levels in scalar FP, then select by bit.
// For a gradient a set bit copies the original FP32 representation, and
// a clear bit multiplies by zero to retain its sign and propagate NaNs.
void hm_neon_row(const uint8_t* bits, const float* a, const float* b, float* out, int k) {
    const float clear = b ? *a * 0.f + *b : 0.f;
    const float set = b ? *a + *b : 0.f;
    int i = 0;
    for (; i <= k-8; i += 8) {
        auto bytes = vmovl_u8(vld1_u8(bits+i));
        auto half = [&](uint16x4_t x, int offset) {
            auto mask = vceqq_u32(vmovl_u16(x),vdupq_n_u32(1));
            auto on = b ? vdupq_n_f32(set) : vld1q_f32(a+offset);
            auto off = b ? vdupq_n_f32(clear) : vmulq_n_f32(on,0.f);
            vst1q_f32(out+offset,vbslq_f32(mask,on,off));
        };
        half(vget_low_u16(bytes), i);
        half(vget_high_u16(bytes), i+4);
    }
    for (; i < k; ++i)
        out[i] = b ? *a * bits[i] + *b : a[i] * bits[i];
}
#endif
