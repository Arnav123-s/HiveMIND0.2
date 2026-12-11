#include "hm_cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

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
    require(!hm_linear(h,x.data(),y.data(),m,3,0),"auto dispatch");
    require(y==scalar,"auto/scalar bit-exact agreement, raw dot");
    if(hm_has_avx512()) {
        require(!hm_linear(h,x.data(),y.data(),m,2,2),"forced AVX512");
        require(y==scalar,"forced AVX512/scalar bit-exact agreement, raw dot");
    }
    for (size_t i=0;i<m;++i)
        for(size_t j=0;j<n;++j) {
            double expected=0;
            for(size_t p=0;p<k;++p)
                if((bits[j*stride+p/8]>>(p%8))&1) expected+=double(x[i*k+p]);
            if(integer_inputs) {
                require(y[i*n+j]==float(expected),"integer dot exact");
            } else {
                require(std::abs(double(y[i*n+j])-expected) <=
                            0.000002*(1+std::abs(expected)) + double(k)*4e-9,
                        "float dot error against dense FP64");
            }
        }
    require(!hm_linear_affine(h,x.data(),scalar.data(),m,1,1,w1.data(),w0.data()),"scalar affine");
    require(!hm_linear_affine(h,x.data(),y.data(),m,3,0,w1.data(),w0.data()),"auto affine");
    require(y==scalar,"auto/scalar bit-exact agreement, affine");
    double max_error=0;
    for (size_t i=0;i<m;++i)
        for(size_t j=0;j<n;++j) {
            double expected=0;
            for(size_t p=0;p<k;++p)
                expected+=double(x[i*k+p])*((bits[j*stride+p/8]>>(p%8))&1?w1[j]:w0[j]);
            max_error=std::max(max_error,std::abs(double(y[i*n+j])-expected));
            require(std::abs(double(y[i*n+j])-expected) <=
                        0.000002*(1+std::abs(expected)) + double(k)*1e-9,
                    "affine error against dense FP64");
        }
    x[0]=std::numeric_limits<float>::quiet_NaN();
    require(hm_linear(h,x.data(),y.data(),m,1,0)==-3,"nonfinite rejection");
    require(hm_linear(h,x.data(),y.data(),m,0,0)==-1,"thread count rejection");
    hm_destroy(h);
    std::cout << "PASS " << m << 'x' << n << 'x' << k
              << " integer=" << integer_inputs << " affine max abs error "
              << max_error << '\n';
}
int main() {
    std::cout << "AVX512F+VPOPCNTDQ available: " << hm_has_avx512() << '\n';
    for(auto shape:{std::array<size_t,3>{1,1,1}, {2,3,7},{3,6,63},{4,5,64},
                    {5,7,511},{7,9,512},{9,11,513},{1,2304,768},
                    {4,768,3072},{17,37,1025}}) {
        check(shape[0],shape[1],shape[2],true);
        check(shape[0],shape[1],shape[2],false);
    }
}
