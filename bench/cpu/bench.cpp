#include "kernel.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#ifdef __linux__
#include <sched.h>
#endif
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

// Compare the AVX2 fused path against integer dots without using any
// vectorized packing, XNOR correction or bit-plane reconstruction as oracle.
static bool check_xnor16() {
    if (!backend_available(ExecBackend::AVX2)) return true;
    const auto kernel = select_backend(ExecBackend::AVX2).xnor16;
    if (!kernel || !pack_xnor16_weights({}, 33, 768).empty() ||
        !pack_xnor16_weights({}, 32, 65).empty() ||
        !pack_xnor16_weights({}, 32, 4160).empty()) {
        std::cerr << "Invalid fused kernel or shape selection\n";
        return false;
    }
    std::mt19937 rng(743);
    constexpr std::size_t n = 64;
    for (std::size_t k : {64, 768, 3072, 4096}) {
        std::vector<std::uint8_t> b(n * k);
        std::vector<std::uint32_t> ones(n);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t i = 0; i < k; ++i) {
                b[r*k+i] = r < 2 ? r : rng() & 1;
                ones[r] += b[r*k+i];
            }
        }
        const auto pb = pack_xnor16_weights(pack(b, n, k, NR), n, k);
        for (std::size_t m : {1, 5}) {
            std::vector<std::uint8_t> planes(m * 16 * k);
            std::vector<std::uint32_t> expected(m * n);
            for (std::size_t t = 0; t < m; ++t) {
                for (std::size_t i = 0; i < k; ++i) {
                    const std::uint32_t q = t == 1 ? 0 : t == 2 ? 65535 : rng() & 65535;
                    for (int bit = 0; bit < 16; ++bit)
                        planes[(t*16+bit)*k+i] = (q >> bit) & 1;
                    for (std::size_t r = 0; r < n; ++r) expected[t*n+r] += q * b[r*k+i];
                }
            }
            const auto pa = pack(planes, m*16, k, MR);
            for (int threads : {1, 2, 4}) {
                std::vector<std::uint32_t> got(m * n, UINT32_MAX);
                kernel(pa.data(), pb.data(), ones.data(), got.data(), m, n, k, threads);
                if (got != expected) {
                    std::cerr << "Fused XNOR mismatch for m=" << m << " k=" << k
                              << " threads=" << threads << '\n';
                    return false;
                }
            }
        }
    }
    std::cout << "PASS fused AVX2 XNOR vs dense 16-bit dots, 24 cases\n";
    return true;
}

static bool pin() {
#ifdef __linux__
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
#else
    return true;
#endif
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
    std::cout << "Runtime backend: " << backend_name(select_backend(ExecBackend::Auto).backend) << '\n';
    if (mode!="--bench") {
        if (!check_xnor16() || !check(1,1,1) || !check(4,5,512) || !check(7,9,63) ||
            !check(9,11,513) || !check(3,6,1025) || !check(1024,1024,1024)) return 1;
    }
    if (mode!="--check") benchmark();
}
