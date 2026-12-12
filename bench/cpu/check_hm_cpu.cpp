#include "hm_cpu.h"
#include "hm_update.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static void require(bool ok, const char* msg) {
    if (!ok) { std::cerr << "FAIL: " << msg << '\n'; std::exit(1); }
}

void check(size_t m,size_t n,size_t k,bool integer_inputs) {
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> f(-4,4);
    size_t stride=(k+7)/8;
    std::vector<uint8_t> bits(n*stride);
    for (auto& b:bits) b=uint8_t(rng()); // deliberately dirty tail padding.
    std::vector<float> x(m*k),y(m*n),scalar(m*n),w0(n),w1(n);
    for (size_t i=0;i<m;++i)
        for (size_t p=0;p<k;++p)
            x[i*k+p]=integer_inputs?float(int(rng()%1000)-500):f(rng);
    if(m>1) std::fill(x.begin(),x.begin()+k,0.f);
    for(size_t j=0;j<n;++j) {
        w0[j]=f(rng)*0.005f;
        w1[j]=w0[j]+f(rng)*0.005f; // rounded stored w1.
    }
    void* h=hm_create(bits.data(),n,k);
    require(h,"create handle");
    require(!hm_linear(h,x.data(),scalar.data(),m,1,1),"scalar dispatch");
    auto compare = [&](bool affine) {
        for (int id : {HM_AUTO, HM_AVX512, HM_AVX2, HM_NEON}) {
            std::fill(y.begin(),y.end(),std::numeric_limits<float>::quiet_NaN());
            int rc = affine
                ? hm_linear_affine(h,x.data(),y.data(),m,3,id,w1.data(),w0.data())
                : hm_linear(h,x.data(),y.data(),m,2,id);
            if (hm_resolve_backend(id)==-2) {
                require(rc==-2,"unavailable backend must refuse");
                require(std::isnan(y[0]),"unavailable backend wrote output");
            } else {
                require(rc==0,"supported backend failed");
                require(!std::memcmp(y.data(),scalar.data(),m*n*sizeof(float)),
                        "raw or affine output differs in bits");
            }
        }
    };
    compare(false);
    for (size_t i=0;i<m;++i)
        for(size_t j=0;j<n;++j) {
            double expected=0;
            for(size_t p=0;p<k;++p)
                if((bits[j*stride+p/8]>>(p%8))&1) expected+=double(x[i*k+p]);
            if(integer_inputs) {
                require(scalar[i*n+j]==float(expected),"integer dot exact");
            } else {
                require(std::abs(double(scalar[i*n+j])-expected) <=
                            0.000002*(1+std::abs(expected)) + double(k)*4e-9,
                        "float dot error against dense FP64");
            }
        }
    require(!hm_linear_affine(h,x.data(),scalar.data(),m,1,1,w1.data(),w0.data()),"scalar affine");
    compare(true);
    double max_error=0;
    for (size_t i=0;i<m;++i)
        for(size_t j=0;j<n;++j) {
            double expected=0;
            for(size_t p=0;p<k;++p)
                expected+=double(x[i*k+p])*((bits[j*stride+p/8]>>(p%8))&1?w1[j]:w0[j]);
            max_error=std::max(max_error,std::abs(double(scalar[i*n+j])-expected));
            require(std::abs(double(scalar[i*n+j])-expected) <=
                        0.000002*(1+std::abs(expected)) + double(k)*1e-9,
                    "affine error against dense FP64");
        }
    x[0]=std::numeric_limits<float>::quiet_NaN();
    require(hm_linear(h,x.data(),y.data(),m,1,0)==-3,"nonfinite rejection");
    require(hm_linear(h,x.data(),y.data(),m,0,0)==-1,"thread count rejection");
    require(hm_linear(h,x.data(),y.data(),m,1,5)==-1,"invalid backend rejection");
    hm_destroy(h);
    std::cout << "PASS " << m << 'x' << n << 'x' << k
              << " integer=" << integer_inputs << " affine max abs error "
              << max_error << '\n';
}
static void check_update(int k) {
    constexpr int n = 7;
    std::mt19937 rng(19);
    std::vector<uint8_t> bits(n*k);
    std::vector<float> alpha(n),beta(n),g(n*k),weights(n*k),masked(n*k),out(n*k);
    std::uniform_real_distribution<float> f(-1,1);
    for (int i=0; i<n; ++i) {
        alpha[i] = f(rng);
        beta[i] = f(rng);
        if (i==0) beta[i] = std::numeric_limits<float>::denorm_min();
        for (int j=i*k; j<(i+1)*k; ++j) {
            bits[j] = rng() & 1;
            g[j] = j%7 ? f(rng) : -0.f;
            if (j%5==1) g[j] = -std::numeric_limits<float>::denorm_min();
            weights[j] = alpha[i]*bits[j] + beta[i];
            masked[j] = g[j]*bits[j];
        }
    }
    for (int id : {HM_SCALAR, HM_AUTO, HM_AVX512, HM_AVX2, HM_NEON}) {
        int rc = hm_resolve_backend(id)==-2 ? -2 : 0;
        require(hm_install_rows(bits.data(),alpha.data(),beta.data(),out.data(),n,k,2,id)==rc,
                "install dispatch");
        if (!rc) require(!std::memcmp(out.data(),weights.data(),n*k*sizeof(float)),"install bits");
        require(hm_mask_gradient(bits.data(),g.data(),out.data(),n,k,3,id)==rc,"gradient dispatch");
        if (!rc) require(!std::memcmp(out.data(),masked.data(),n*k*sizeof(float)),"gradient bits");
    }
}

static void check_vote_mask() {
    // Every lane crosses a threshold. Check both halves of the 16-bit mask,
    // including the flip count returned by the compiler-specific popcount.
    uint8_t bits[16];
    int8_t evidence[16];
    float vote[16], random[16] = {}, rms = 1;
    for (int i=0; i<16; ++i) {
        bits[i] = i%2;
        evidence[i] = bits[i] ? -63 : 63;
        vote[i] = bits[i] ? 1.f : -1.f;
    }
    const int flips = hm_vote_rows(bits,evidence,vote,&rms,random,1,16,1,1,1,1);
    require(flips==(hm_has_avx512() ? 16 : -2), "vote dispatch and flip count");
    if (flips==16)
        for (int i=0; i<16; ++i)
            require(bits[i]==1-i%2 && evidence[i]==(bits[i] ? 32 : -32), "vote reset");
}

int main() {
    check_vote_mask();
    require(hm_resolve_backend(-1)==-1 && hm_resolve_backend(5)==-1,"bad ID");
    require(hm_resolve_backend(HM_SCALAR)==HM_SCALAR,"missing scalar");
    require(hm_has_avx512()==(hm_resolve_backend(HM_AVX512)==HM_AVX512),"legacy query");
    int expected = HM_SCALAR;
    for (int id : {HM_NEON, HM_AVX2, HM_AVX512}) {
        int actual = hm_resolve_backend(id);
        require(actual==id || actual==-2,"forced backend silently changed");
        if (actual==id) expected = id;
    }
    require(hm_resolve_backend(HM_AUTO)==expected,"auto priority");
    std::cout << "auto=" << expected << " avx512=" << hm_resolve_backend(HM_AVX512)
              << " avx2=" << hm_resolve_backend(HM_AVX2)
              << " neon=" << hm_resolve_backend(HM_NEON) << '\n';
    for (int k : {1,7,8,15,16,17,31,768,3072}) check_update(k);
    for(auto shape:{std::array<size_t,3>{1,1,1}, {2,3,7},{3,6,63},{4,5,64},
                    {5,7,511},{7,9,512},{9,11,513},{1,2304,768},
                    {2,768,768},{3,3072,768},{4,768,3072},{17,37,1025}}) {
        check(shape[0],shape[1],shape[2],true);
        check(shape[0],shape[1],shape[2],false);
    }
#ifdef _WIN32
    require(SetEnvironmentVariableA("HM_CPU_DISABLE", "avx512,avx2,neon"), "set process mask");
    require(hm_resolve_backend(HM_AUTO)==HM_SCALAR, "mask changed after DLL load");
#endif
}
