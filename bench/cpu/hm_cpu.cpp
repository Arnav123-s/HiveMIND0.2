// Inference variant of PR36's 4x5, K-block-major AVX512 popcount microkernel.
// Float activations are not sign-quantized by the training reference. Encode
// each FP32 row as 31 signed fixed-point bitplanes with a power-of-two unit.
// Matching bits are accumulated in integers before one final float rounding.
#include "hm_cpu.h"
#include "hm_simd.h"
#include "kernel.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>
#if HM_X86
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace {
constexpr size_t P = 31;
constexpr uint64_t MASK31 = (uint64_t{1} << P) - 1;
struct Weight {
    size_t n, k, blocks, panels;
    Words packed;
    std::vector<int64_t> count;
};
struct Row {
    double unit = 0;
    double sum = 0;
    int64_t qsum = 0;
};
constexpr size_t LIM_K = size_t(1) << 29; // keep every signed-int64 dot safe.
size_t product(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a)
        throw std::length_error("matrix size overflow");
    return a*b;
}
size_t ceildiv(size_t a, size_t b) { return a/b + (a%b != 0); }
unsigned popcount(uint64_t x) {
    // ISO C++ software popcount, independent of AVX512 or CPUID flags.
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) +
        ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return unsigned((x * UINT64_C(0x0101010101010101)) >> 56);
}
inline size_t a_index(size_t panel, size_t block, size_t r, size_t plane,
                      size_t blocks) {
    return (((panel*blocks+block)*MR+r)*P+plane)*8;
}
inline void finish(int64_t weighted_xnor, const Row& row, const Weight& w,
                   size_t j, float* dst, const float* w1, const float* w0) {
    // For one plane: 2*AND = XNOR + popcount(A) + popcount(B) - Kpad.
    // Sum with signed two's-complement plane coefficients (sum = -1):
    // 2*integer dot = weighted XNOR + sum(q) + Kpad - popcount(B).
    const int64_t twice = weighted_xnor + row.qsum + int64_t(w.blocks*KB) - w.count[j];
    const double dot = double(twice/2) * row.unit;
    *dst = float(w1 ? dot * (double(w1[j])-double(w0[j])) + row.sum*double(w0[j]) : dot);
}

void scalar_tile(const uint64_t* a, const uint64_t* b, float* y,
                 const Row* rows, const Weight& w, size_t start_j,
                 size_t mr, size_t nr, const float* w1, const float* w0) {
    for (size_t r=0; r<mr; ++r)
        for (size_t j=0; j<nr; ++j) {
            int64_t weighted=0;
            for (size_t block=0; block<w.blocks; ++block) {
                const uint64_t* ap=a+(block*MR+r)*P*8;
                const uint64_t* bp=b+(block*NR+j)*8;
                int64_t part=0;
                // Horner recurrence in signed int64 from sign bit down.
                for (size_t p=P; p-- > 0;) {
                    unsigned count=0;
                    for (size_t word=0; word<8; ++word)
                        count += popcount(~(ap[p*8+word]^bp[word]));
                    part = p==P-1 ? -int64_t(count) : 2*part+count;
                }
                weighted+=part;
            }
            finish(weighted, rows[r], w, start_j+j,
                   y+r*w.n+j, w1,w0);
        }
}

#if HM_X86
HM_TARGET("avx512f")
inline int64_t sum_lanes(__m512i v) {
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC does not provide the non-instruction reduction helper.
    int64_t lanes[8], sum = 0;
    _mm512_storeu_si512(lanes, v);
    for (auto lane : lanes) sum += lane;
    return sum;
#else
    return int64_t(_mm512_reduce_add_epi64(v));
#endif
}

// Same 4x5 column interleaving and twenty ZMM lane accumulators as PR36.
// Keep each B vector resident while processing all signed bitplanes of A.
// All AVX512 instructions live in a target-qualified function, never in the
// dispatcher or scalar fallback, so merely loading the .so is ISA-safe.
template<size_t R>
HM_TARGET("avx512f,avx512vpopcntdq")
void avx_tile(const uint64_t* a, const uint64_t* b, float* y,
              const Row* rows, const Weight& w, size_t start_j, size_t nr,
              const float* w1, const float* w0) {
#define COLS(F, I) F(I,0) F(I,1) F(I,2) F(I,3) F(I,4)
#define ALL(F) COLS(F,0) COLS(F,1) COLS(F,2) COLS(F,3)
#define INIT(I,J) __m512i s##I##J = _mm512_setzero_si512();
    ALL(INIT)
#undef INIT
    // Block outer: each weight vector per K-block, with zero padding on tails.
    // Accumulate lane counts times the signed power-of-two coefficient.
    for (size_t block=0; block<w.blocks; ++block) {
        const uint64_t* ap=a+block*MR*P*8;
        const uint64_t* bp=b+block*NR*8;
        const __m512i ones=_mm512_set1_epi64(-1);
        for (size_t p=0; p<P; ++p) {
            const __m128i shift=_mm_cvtsi32_si128(int(p));
            const __m512i a0=_mm512_loadu_si512(ap+(0*P+p)*8);
            const __m512i a1=R>1?_mm512_loadu_si512(ap+(1*P+p)*8):_mm512_setzero_si512();
            const __m512i a2=R>2?_mm512_loadu_si512(ap+(2*P+p)*8):_mm512_setzero_si512();
            const __m512i a3=R>3?_mm512_loadu_si512(ap+(3*P+p)*8):_mm512_setzero_si512();
#define UPDATE(I,J) if constexpr (R>I) { \
    __m512i cnt=_mm512_sll_epi64(_mm512_popcnt_epi64( \
        _mm512_xor_si512(_mm512_xor_si512(a##I,bv),ones)),shift); \
    s##I##J = p==P-1?_mm512_sub_epi64(s##I##J,cnt):_mm512_add_epi64(s##I##J,cnt); }
#define WEIGHT(J) { const __m512i bv = _mm512_loadu_si512(bp+J*8); \
    UPDATE(0,J) UPDATE(1,J) UPDATE(2,J) UPDATE(3,J) }
            WEIGHT(0) WEIGHT(1) WEIGHT(2) WEIGHT(3) WEIGHT(4)
#undef WEIGHT
#undef UPDATE
        }
    }
#define STORE(I,J) if constexpr (R>I) { if (nr>J) finish( \
    sum_lanes(s##I##J),rows[I],w,start_j+J, \
    y+I*w.n+J,w1,w0); }
    ALL(STORE)
#undef STORE
#undef ALL
#undef COLS
}
#endif
} // namespace

// The AVX2 and NEON kernels live in a separate object. Both produce the
// same signed XNOR sum as scalar_tile, including zero-padded K blocks.

namespace {
int linear_impl(const Weight& w, const float* x, float* y, size_t m,
                int threads, int backend, const float* w1,const float* w0) {
    if (!x || !y || !m || threads<1) return -1;
    backend = hm_resolve_backend(backend);
    if (backend < 0) return backend;
    if (w1)
        for (size_t j=0;j<w.n;++j)
            if (!std::isfinite(w1[j]) || !std::isfinite(w0[j])) return -3;
    const size_t panels=ceildiv(m,MR);
    const size_t tiles=product(panels,w.panels);
    product(m,w.k); product(m,w.n);
    if (m>size_t(INT64_MAX) || tiles>size_t(INT64_MAX)) return -1;
    Words a(product(product(panels,w.blocks),MR*P*8),0);
    std::vector<Row> rows(m);
    int invalid=0;
#pragma omp parallel for num_threads(threads) reduction(|:invalid) schedule(static)
    for (int64_t i=0;i<int64_t(m);++i) {
        const float* src=x+size_t(i)*w.k;
        float mx=0;
        for (size_t p=0;p<w.k;++p) {
            if (!std::isfinite(src[p])) invalid=1;
            mx=std::max(mx,std::abs(src[p]));
        }
        if (!std::isfinite(mx)) continue;
        if (mx==0.f) continue; // a all zeros; integer dot and float sum zero.
        int exp;
        std::frexp(double(mx),&exp);
        const double unit=std::ldexp(1.,exp-30);
        const double inv=1./unit;
        Row& row=rows[size_t(i)];
        row.unit=unit;
        for (size_t p=0;p<w.k;++p) {
            if (!std::isfinite(src[p])) continue;
            row.sum+=double(src[p]);
            const int64_t q=std::llround(double(src[p])*inv);
            row.qsum+=q;
            uint64_t u=uint64_t(q)&MASK31;
            auto* dst=a.data()+a_index(size_t(i)/MR,p/KB,size_t(i)%MR,0,w.blocks)+(p%KB)/64;
            const uint64_t bit=uint64_t{1}<<(p%64);
            while(u) {
#if defined(_MSC_VER) && defined(_M_X64)
                unsigned long s;
                _BitScanForward64(&s, u);
#else
                const unsigned s=__builtin_ctzll(u);
#endif
                dst[s*8]|=bit;
                u &= u-1;
            }
        }
    }
    if (invalid) return -3;

#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t tile=0;tile<int64_t(tiles);++tile) {
        size_t i=size_t(tile)/w.panels*MR, j=size_t(tile)%w.panels*NR;
        const size_t mr=std::min(MR,m-i),nr=std::min(NR,w.n-j);
        const auto* ap=a.data()+a_index(i/MR,0,0,0,w.blocks);
        const auto* bp=w.packed.data()+(j/NR)*w.blocks*NR*8;
        float* dst=y+i*w.n+j;
#if HM_X86
        if (backend == HM_AVX512) {
            if (mr==4) avx_tile<4>(ap,bp,dst,rows.data()+i,w,j,nr,w1,w0);
            else if (mr==3) avx_tile<3>(ap,bp,dst,rows.data()+i,w,j,nr,w1,w0);
            else if (mr==2) avx_tile<2>(ap,bp,dst,rows.data()+i,w,j,nr,w1,w0);
            else avx_tile<1>(ap,bp,dst,rows.data()+i,w,j,nr,w1,w0);
            continue;
        }
#endif
#if HM_X86 || defined(__arm__) || defined(__aarch64__)
        if (backend == HM_AVX2 || backend == HM_NEON) {
            for (size_t r=0; r<mr; ++r)
                for (size_t c=0; c<nr; ++c) {
                    int64_t sum = hm_simd_xnor(ap+r*P*8, bp+c*8, w.blocks);
                    finish(sum,rows[i+r],w,j+c,dst+r*w.n+c,w1,w0);
                }
            continue;
        }
#endif
        scalar_tile(ap,bp,dst,rows.data()+i,w,j,mr,nr,w1,w0);
    }
    return 0;
}
} // namespace

extern "C" void* hm_create(const uint8_t* bits,size_t n,size_t k) {
    if (!bits || !n || !k || k>LIM_K) return nullptr;
    try {
        auto w=std::make_unique<Weight>();
        w->n=n; w->k=k; w->blocks=ceildiv(k,KB); w->panels=ceildiv(n,NR);
        const size_t stride=ceildiv(k,8);
        product(n,stride);
        w->packed.resize(product(product(w->panels,w->blocks),NR*8));
        w->count.resize(n);
        for(size_t j=0;j<n;++j) {
            for(size_t byte=0;byte<stride;++byte) {
                uint8_t v=bits[j*stride+byte];
                if(byte+1==stride && k%8) v &= uint8_t((1u<<(k%8))-1);
                const size_t p=byte*8;
                size_t idx=((j/NR)*w->blocks+p/KB)*NR*8+(j%NR)*8+(p%KB)/64;
                w->packed[idx] |= uint64_t(v) << (p%64);
                w->count[j]+=popcount(v);
            }
        }
        return w.release();
    } catch (...) { return nullptr; }
}
extern "C" void hm_destroy(void* handle) { delete static_cast<Weight*>(handle); }
extern "C" int hm_linear_affine(void* handle,const float* x,float* y,size_t m,
                               int threads,int backend,const float* w1,const float* w0) {
    if (!handle || (bool(w1)!=bool(w0))) return -1;
    try { return linear_impl(*static_cast<Weight*>(handle),x,y,m,threads,backend,w1,w0); }
    catch (...) { return -4; }
}
extern "C" int hm_linear(void* handle,const float* x,float* y,size_t m,int threads,int backend) {
    return hm_linear_affine(handle,x,y,m,threads,backend,nullptr,nullptr);
}
