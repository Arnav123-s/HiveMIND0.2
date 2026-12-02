// Round 3: same integer gradient/row-RMS contract as round 2.
// The uniform draws are explicit inputs, indexed in logical row-major order.
typedef struct { float gamma, eta; int tau; } Update;
static int updated_counter(int8_t old,float gt,float uniform,Update p) {
    float v=p.gamma*(float)old+p.eta*gt;
    float fl=floorf(v);
    int e=(int)fl+(uniform<v-fl);
    return e>127?127:e< -127?-127:e;
}
static void update_reference(const float *gt,const float *uniform,int8_t *e,
                             uint64_t *bits,int n,int k,Update p) {
    for(int i=0;i<n;i++)for(int j=0;j<k;j++){
        size_t z=(size_t)i*k+j,wi=mask_index(i,j,k);
        uint64_t bit=UINT64_C(1)<<(j%64);
        int v=updated_counter(e[z],gt[z],uniform[z],p);
        if(!(bits[wi]&bit)&&v>=p.tau){bits[wi]^=bit;v=32;}
        else if((bits[wi]&bit)&&v<=-p.tau){bits[wi]^=bit;v=-32;}
        e[z]=(int8_t)v;
    }
}
#if X86
__attribute__((target("avx512f,avx512bw")))
static __m512 vote16(const int32_t *g,double rms) {
    // Round 2 vote() casts g to float before double division; preserve order.
    __m512 gf=_mm512_cvtepi32_ps(_mm512_loadu_si512(g));
    __m512d denom=_mm512_set1_pd(fmax(rms,1e-8));
    __m512d lo=_mm512_div_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(gf)),denom);
    __m512d hi=_mm512_div_pd(_mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(gf),1))),denom);
    // Extract upper float half without changing the bits.
    lo=_mm512_max_pd(_mm512_set1_pd(-3),_mm512_min_pd(_mm512_set1_pd(3),_mm512_sub_pd(_mm512_setzero_pd(),lo)));
    hi=_mm512_max_pd(_mm512_set1_pd(-3),_mm512_min_pd(_mm512_set1_pd(3),_mm512_sub_pd(_mm512_setzero_pd(),hi)));
    __m512 gt=_mm512_castps256_ps512(_mm512_cvtpd_ps(lo));
    gt=_mm512_castpd_ps(_mm512_insertf64x4(_mm512_castps_pd(gt),_mm256_castps_pd(_mm512_cvtpd_ps(hi)),1));
    return gt;
}
__attribute__((target("avx512f,avx512bw")))
static void apply16(__m512 gt,const float *uniform,int8_t *e,uint64_t *word,int shift,Update p) {
    __m512 old=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)e)));
    __m512 v=_mm512_add_ps(_mm512_mul_ps(old,_mm512_set1_ps(p.gamma)),
                           _mm512_mul_ps(gt,_mm512_set1_ps(p.eta)));
    __m512 fl=_mm512_floor_ps(v);
    __mmask16 round=_mm512_cmplt_ps_mask(_mm512_loadu_ps(uniform),_mm512_sub_ps(v,fl));
    __m512i ev=_mm512_mask_add_epi32(_mm512_cvttps_epi32(fl),round,_mm512_cvttps_epi32(fl),_mm512_set1_epi32(1));
    ev=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),ev));
    __mmask16 b=(__mmask16)(*word>>shift);
    __mmask16 up=(~b)&_mm512_cmpge_epi32_mask(ev,_mm512_set1_epi32(p.tau));
    __mmask16 dn=b&_mm512_cmple_epi32_mask(ev,_mm512_set1_epi32(-p.tau));
    *word^=(uint64_t)(up|dn)<<shift;
    ev=_mm512_mask_set1_epi32(ev,up,32);
    ev=_mm512_mask_set1_epi32(ev,dn,-32);
    _mm_storeu_si128((__m128i*)e,_mm512_cvtepi32_epi8(ev));
}
__attribute__((target("avx512f,avx512bw")))
static void update16(const int32_t *g,double rms,const float *uniform,
                     int8_t *e,uint64_t *word,int shift,Update p) {
    apply16(vote16(g,rms),uniform,e,word,shift,p);
}
__attribute__((target("avx512f,avx512bw")))
static void materialized_simd(const float *gt,const float *uniform,int8_t *e,uint64_t *bits,int n,int k,Update p) {
    for(int i=0;i<n;i++)for(int j=0;j<k;j+=16){
        size_t z=(size_t)i*k+j;
        apply16(_mm512_loadu_ps(gt+z),uniform+z,e+z,bits+mask_index(i,j,k),j%64,p);
    }
}
__attribute__((target("avx512f,avx512bw")))
static void stats16(const int32_t *g,uint16_t bitmask,Stats *s) {
    // Float cast matches the materialized path even for values above 2^24.
    __m512i v=_mm512_cvttps_epi32(_mm512_cvtepi32_ps(_mm512_loadu_si512(g)));
    __m512i lo=_mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
    __m512i hi=_mm512_cvtepi32_epi64(_mm256_castpd_si256(_mm512_extractf64x4_pd(_mm512_castsi512_pd(v),1)));
    s->beta+=_mm512_reduce_add_epi64(lo)+_mm512_reduce_add_epi64(hi);
    s->dot+=_mm512_reduce_add_epi64(_mm512_maskz_mov_epi64((__mmask8)bitmask,lo))
           +_mm512_reduce_add_epi64(_mm512_maskz_mov_epi64((__mmask8)(bitmask>>8),hi));
    // Signed 32x32 products of even and odd lanes, accumulated in int64.
    __m512i even=_mm512_mul_epi32(v,v);
    __m512i odd=_mm512_srli_epi64(v,32);
    s->sq+=_mm512_reduce_add_epi64(_mm512_add_epi64(even,_mm512_mul_epi32(odd,odd)));
}

#endif
static void fused_update(const int8_t *panel,const uint8_t *u,const int32_t *cor,
                         const int *alpha,const float *uniform,int8_t *e,uint64_t *bits,
                         Stats *s,double *ag,int32_t *scratch,int m,int n,int k,Update p) {
    int blocks=(m+3)/4;
    for(int i=0;i<n;i+=4){
        for(int r=0;r<4;r++)s[i+r]=(Stats){0};
        for(int j=0;j<k;j+=16){
            tile(panel+(size_t)(j/16)*blocks*64,u+(size_t)i*blocks*4,cor+j,blocks,k,scratch+j);
            for(int r=0;r<4;r++){
                uint64_t word=bits[mask_index(i+r,j,k)];
#if X86
                if(bw()){stats16(scratch+(size_t)r*k+j,(uint16_t)(word>>(j%64)),s+i+r);continue;}
#endif
                for(int l=0;l<16;l++){
                    int64_t v=(int64_t)(float)scratch[(size_t)r*k+j+l];
                    s[i+r].beta+=v;s[i+r].dot+=v*((word>>((j+l)%64))&1);
                    s[i+r].sq+=v*v;
                }
            }
        }
        for(int r=0;r<4;r++){
            double rms=sqrt((double)s[i+r].sq/k);
            ag[i+r]=(double)s[i+r].dot*alpha[i+r];
            for(int j=0;j<k;j+=16){
                size_t z=(size_t)(i+r)*k+j;
                uint64_t *word=bits+mask_index(i+r,j,k);
#if X86
                if(bw()){update16(scratch+(size_t)r*k+j,rms,uniform+z,e+z,word,j%64,p);continue;}
#endif
                for(int l=0;l<16;l++){
                    uint64_t bit=UINT64_C(1)<<((j+l)%64);
                    int v=updated_counter(e[z+l],vote((float)scratch[(size_t)r*k+j+l],rms),uniform[z+l],p);
                    if(!(*word&bit)&&v>=p.tau){*word^=bit;v=32;}
                    else if((*word&bit)&&v<=-p.tau){*word^=bit;v=-32;}
                    e[z+l]=(int8_t)v;
                }
            }
        }
    }
}

static void update_separate(const float *gt,const float *uniform,int8_t *e,uint64_t *bits,int n,int k,Update p) {
#if X86
    if(bw()){materialized_simd(gt,uniform,e,bits,n,k,p);return;}
#endif
    update_reference(gt,uniform,e,bits,n,k,p);
}
