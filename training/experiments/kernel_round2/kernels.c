// Standalone binary GEMM and wgrad microbenchmark kernels (no trainer wiring).
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define X86 1
#else
#define X86 0
#endif

static int vnni(void) {
#if X86
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return 0;
#endif
}
static int bw(void) {
#if X86
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#else
    return 0;
#endif
}

// Each 128-bit block is two 64-bit masks, with four output rows interleaved.
// All benchmark dimensions are multiples of 128 and four.
static size_t mask_index(int r, int k, int cols) {
    return ((size_t)(r/4)*(cols/128)+k/128)*8+(r%4)*2+(k%128)/64;
}
static void pack(const uint8_t *b, uint64_t *p, int rows, int cols) {
    memset(p,0,(size_t)rows*cols/8);
    for(int r=0;r<rows;r++) for(int k=0;k<cols;k++)
        p[mask_index(r,k,cols)] |= (uint64_t)b[(size_t)r*cols+k] << (k%64);
}

#if X86
__attribute__((target("avx512f,avx512bw")))
static void binary512(const int8_t *x,const uint64_t *p,int32_t *y,int m,int r,int c) {
    const __m512i ones=_mm512_set1_epi16(1);
    for(int i=0;i<m;i++) for(int j=0;j<r;j+=4) {
        __m512i a[4]={0};
        for(int k=0;k<c;k+=128) {
            __m512i x0=_mm512_loadu_si512(x+(size_t)i*c+k);
            __m512i x1=_mm512_loadu_si512(x+(size_t)i*c+k+64);
            const uint64_t *q=p+mask_index(j,k,c);
            for(int t=0;t<4;t++) {
                __m512i w0=_mm512_movm_epi8(q[2*t]);
                __m512i w1=_mm512_movm_epi8(q[2*t+1]);
                // AND signed activation, then multiply unsigned ones by it.
                // Pair sums fit int16 even at full signed INT8 range.
                __m512i s0=_mm512_maddubs_epi16(_mm512_set1_epi8(1),_mm512_and_si512(x0,w0));
                __m512i s1=_mm512_maddubs_epi16(_mm512_set1_epi8(1),_mm512_and_si512(x1,w1));
                a[t]=_mm512_add_epi32(a[t],_mm512_madd_epi16(_mm512_add_epi16(s0,s1),ones));
            }
        }
        for(int t=0;t<4;t++) y[(size_t)i*r+j+t]=_mm512_reduce_add_epi32(a[t]);
    }
}
// Alternative: retain the packed layout but amortize expansion over four tokens.
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void binary_vnni512(const int8_t *x,const uint64_t *p,int32_t *y,int m,int r,int c) {
    for(int i=0;i<m;i+=4) for(int j=0;j<r;j+=4) {
        __m512i a[4][4]={0};
        int tokens=m-i<4?m-i:4;
        for(int k=0;k<c;k+=128) {
            const uint64_t *q=p+mask_index(j,k,c);
            for(int h=0;h<2;h++) {
                __m512i w[4];
                for(int t=0;t<4;t++) w[t]=_mm512_maskz_set1_epi8(q[2*t+h],1);
                for(int v=0;v<tokens;v++) {
                    __m512i xv=_mm512_loadu_si512(x+(size_t)(i+v)*c+k+64*h);
                    for(int t=0;t<4;t++) a[v][t]=_mm512_dpbusd_epi32(a[v][t],w[t],xv);
                }
            }
        }
        for(int v=0;v<tokens;v++) for(int t=0;t<4;t++)
            y[(size_t)(i+v)*r+j+t]=_mm512_reduce_add_epi32(a[v][t]);
    }
}
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void dense512(const int8_t *x,const uint8_t *w,int32_t *y,int m,int r,int c) {
    for(int i=0;i<m;i++) for(int j=0;j<r;j++) {
        __m512i a=_mm512_setzero_si512();
        int k=0;
        for(;k+64<=c;k+=64)
            a=_mm512_dpbusd_epi32(a,_mm512_loadu_si512(w+(size_t)j*c+k),
                                      _mm512_loadu_si512(x+(size_t)i*c+k));
        int z=_mm512_reduce_add_epi32(a);
        for(;k<c;k++) z+=x[(size_t)i*c+k]*w[(size_t)j*c+k];
        y[(size_t)i*r+j]=z;
    }
}
#endif
static void binary(const int8_t *x,const uint64_t *p,int32_t *y,int m,int r,int c) {
#if X86
    if(bw()) {binary512(x,p,y,m,r,c);return;}
#endif
    for(int i=0;i<m;i++) for(int j=0;j<r;j++) {
        int z=0;
        for(int k=0;k<c;k++) z+=x[(size_t)i*c+k]*(int)((p[mask_index(j,k,c)]>>(k%64))&1);
        y[(size_t)i*r+j]=z;
    }
}
static void binary_vnni(const int8_t*x,const uint64_t*p,int32_t*y,int m,int r,int c) {
#if X86
    if(vnni()) {binary_vnni512(x,p,y,m,r,c);return;}
#endif
    binary(x,p,y,m,r,c);
}
static void dense(const int8_t *x,const uint8_t *w,int32_t *y,int m,int r,int c) {
#if X86
    if(vnni()) {dense512(x,w,y,m,r,c);return;}
#endif
    for(int i=0;i<m;i++) for(int j=0;j<r;j++) {
        int z=0;
        for(int k=0;k<c;k++) z+=x[(size_t)i*c+k]*w[(size_t)j*c+k];
        y[(size_t)i*r+j]=z;
    }
}

// wgrad panel: X packed [16 columns][ceil(M/4)][16][4], dy offset
// to unsigned, padded with zero signed products. Correction 128*sum(X).
static void wg_pack(const int8_t*x,const int8_t*dy,int8_t*panel,uint8_t*u,
                    int32_t*cor,int m,int n,int k) {
    int blocks=(m+3)/4;
    for(int j=0;j<k;j++) {
        int sum=0;
        for(int t=0;t<m;t++) sum+=x[(size_t)t*k+j];
        cor[j]=128*sum;
        for(int b=0;b<blocks;b++) for(int q=0;q<4;q++)
            panel[((size_t)(j/16)*blocks+b)*64+(j%16)*4+q]=4*b+q<m?x[(size_t)(4*b+q)*k+j]:0;
    }
    for(int i=0;i<n;i++) for(int t=0;t<blocks*4;t++)
        u[(size_t)i*blocks*4+t]=t<m?(uint8_t)(dy[(size_t)t*n+i]+128):128;
}
#if X86
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void tile512(const int8_t*p,const uint8_t*u,const int32_t*cor,int blocks,int stride,int32_t*out) {
    __m512i a[4]={0};
    for(int b=0;b<blocks;b++) {
        __m512i x=_mm512_loadu_si512(p+(size_t)b*64);
        for(int r=0;r<4;r++) {
            int v;
            memcpy(&v,u+(size_t)r*blocks*4+b*4,4);
            a[r]=_mm512_dpbusd_epi32(a[r],_mm512_set1_epi32(v),x);
        }
    }
    __m512i c=_mm512_loadu_si512(cor);
    for(int r=0;r<4;r++) _mm512_storeu_si512(out+(size_t)r*stride,_mm512_sub_epi32(a[r],c));
}
#endif
static void tile(const int8_t*p,const uint8_t*u,const int32_t*cor,int blocks,int stride,int32_t*out) {
#if X86
    if(vnni()) {tile512(p,u,cor,blocks,stride,out);return;}
#endif
    for(int r=0;r<4;r++) for(int j=0;j<16;j++) {
        int z=-cor[j];
        for(int b=0;b<blocks;b++) for(int q=0;q<4;q++)
            z+=p[(size_t)b*64+j*4+q]*u[(size_t)r*blocks*4+b*4+q];
        out[(size_t)r*stride+j]=z;
    }
}
typedef struct {int64_t beta, dot, sq;} Stats;
static float vote(float g,double rms) {
    double z=-g/fmax(rms,1e-8);
    return (float)fmax(-3.0,fmin(3.0,z));
}
static void reduce_row(const int32_t*g,const uint8_t*b,Stats*s,int k) {
    for(int j=0;j<k;j++) {
        int64_t v=g[j];
        s->beta+=v; s->dot+=v*b[j]; s->sq+=v*v;
    }
}
static void wg_tuned(const int8_t*p,const uint8_t*u,const int32_t*c,int32_t*g,
                     int m,int n,int k) {
    int blocks=(m+3)/4;
    for(int i=0;i<n;i+=4) for(int j=0;j<k;j+=16)
        tile(p+(size_t)(j/16)*blocks*64,u+(size_t)i*blocks*4,c+j,blocks,k,g+(size_t)i*k+j);
}
static void wg_fused(const int8_t*p,const uint8_t*u,const int32_t*c,const uint8_t*b,
                     const int *alpha,Stats*s,double*ag,float*gt,int32_t*scratch,int m,int n,int k) {
    int blocks=(m+3)/4;
    for(int i=0;i<n;i+=4) {
        for(int r=0;r<4;r++) s[i+r]=(Stats){0};
        for(int j=0;j<k;j+=16) {
            tile(p+(size_t)(j/16)*blocks*64,u+(size_t)i*blocks*4,c+j,blocks,k,scratch+j);
            for(int r=0;r<4;r++)
                reduce_row(scratch+(size_t)r*k+j,b+(size_t)(i+r)*k+j,s+i+r,16);
        }
        for(int r=0;r<4;r++) {
            Stats t=s[i+r];
            ag[i+r]=(double)t.dot*alpha[i+r];
            double rms=sqrt((double)t.sq/k);
            for(int j=0;j<k;j++) gt[(size_t)(i+r)*k+j]=vote(scratch[(size_t)r*k+j],rms);
        }
    }
}
