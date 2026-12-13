#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <sched.h>
#include <iomanip>

Words pack(const std::vector<std::uint8_t>& src, std::size_t rows,
           std::size_t k, std::size_t tile) {
    const std::size_t blocks = (k+KB-1)/KB;
    Words out(((rows+tile-1)/tile)*blocks*tile*8, 0);
    for (std::size_t r=0; r<rows; ++r)
        for (std::size_t p=0; p<k; ++p)
            out[((r/tile)*blocks+p/KB)*tile*8+(r%tile)*8+(p%KB)/64]
                |= std::uint64_t(src[r*k+p]) << (p%64);
    return out;
}

static std::vector<std::uint32_t> reference(const std::vector<std::uint8_t>& a,
        const std::vector<std::uint8_t>& b, std::size_t m, std::size_t n, std::size_t k) {
    std::vector<std::uint32_t> c(m*n);
    for (std::size_t i=0; i<m; ++i)
        for (std::size_t j=0; j<n; ++j) {
            std::uint32_t sum=0;
            for (std::size_t p=0; p<k; ++p) sum += a[i*k+p]*b[j*k+p];
            c[i*n+j]=sum;
        }
    return c;
}

static void fill(std::vector<std::uint8_t>& v, int pattern, std::mt19937& rng) {
    for (auto& x : v) x = pattern == 2 ? rng() & 1 : pattern;
}

static bool check(std::size_t m, std::size_t n, std::size_t k) {
    std::mt19937 rng(42);
    std::vector<std::uint8_t> a(m*k), b(n*k);
    std::vector<std::uint32_t> c(m*n);
    for (int pattern=0; pattern<3; ++pattern) {
        fill(a, pattern, rng); fill(b, pattern, rng);
        auto expected=reference(a,b,m,n,k);
        std::fill(c.begin(),c.end(),UINT32_MAX);
        gemm(pack(a,m,k,MR),pack(b,n,k,NR),c.data(),m,n,k);
        if (c != expected) {
            auto p=std::mismatch(c.begin(),c.end(),expected.begin());
            std::cerr << "Mismatch at " << p.first-c.begin()
                      << ": got " << *p.first << ", expected " << *p.second << '\n';
            return false;
        }
    }
    std::cout << "PASS " << m << 'x' << n << 'x' << k << " zeros/ones/random\n";
    return true;
}

static bool pin() {
    cpu_set_t allowed, chosen;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0,sizeof(allowed),&allowed)) { perror("sched_getaffinity"); return false; }
    for (int cpu=0; cpu<CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu,&allowed)) {
        CPU_ZERO(&chosen); CPU_SET(cpu,&chosen);
        if (sched_setaffinity(0,sizeof(chosen),&chosen)) { perror("sched_setaffinity"); return false; }
        std::cout << "Pinned logical CPU: " << cpu << '\n';
        return true;
    }
    return false;
}

static void benchmark() {
    constexpr std::size_t m=1024,n=1024,k=1024;
    std::mt19937 rng(42);
    std::vector<std::uint8_t> a(m*k), b(n*k);
    std::vector<std::uint32_t> c(m*n);
    fill(a,2,rng); fill(b,2,rng);
    auto pa=pack(a,m,k,MR), pb=pack(b,n,k,NR);
    for (int i=0; i<5; ++i) gemm(pa,pb,c.data(),m,n,k);
    std::vector<double> times;
    for (int i=0; i<30; ++i) {
        auto start=std::chrono::steady_clock::now();
        gemm(pa,pb,c.data(),m,n,k);
        auto end=std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double>(end-start).count());
    }
    std::sort(times.begin(),times.end());
    std::cout << "1024x1024x1024: 5 warmups, 30 timed runs (prepacked)\n";
    for (auto [label,seconds] : {std::pair{"median",(times[14]+times[15])/2},
                               std::pair{"best",times.front()}}) {
        double t = double(m)*n*k/(seconds*1e12);
        std::cout << std::fixed << std::setprecision(6) << label << ": "
                  << seconds*1000 << " ms, " << t << " T-bMAC/s, " << 2*t << " TOPS\n";
    }
    std::uint64_t checksum=0;
    for (auto x:c) checksum+=x;
    std::cout << "Checksum: " << checksum << "\nZen 4-class gate: median >= 1.1 T-bMAC/s; "
                 "requires independent hardware confirmation.\n";
}

int main(int argc, char** argv) {
    std::string mode=argc==2 ? argv[1] : "all";
    if (argc>2 || (mode!="all" && mode!="--check" && mode!="--bench")) {
        std::cerr << "Usage: cpu_bench [--check|--bench]\n"; return 2;
    }
    if (!pin()) return 1;
    // Baseline translation unit: GCC/Clang query CPUID and OS-enabled vector state.
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512vpopcntdq")) {
        std::cerr << "ERROR: AVX-512F + AVX-512 VPOPCNTDQ required (no scalar fallback).\n";
        return 1;
    }
    std::cout << "Runtime AVX-512F and VPOPCNTDQ: supported\n";
    if (mode!="--bench") {
        if (!check(1,1,1) || !check(4,5,512) || !check(7,9,63) ||
            !check(9,11,513) || !check(3,6,1025) || !check(1024,1024,1024)) return 1;
    }
    if (mode!="--check") benchmark();
}
