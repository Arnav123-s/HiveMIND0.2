#include "bmma1bit.cuh"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
#define CUDA(x) check((x), #x)

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t count) { CUDA(cudaMalloc(&p, count * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& v) {
        CUDA(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& v) {
        CUDA(cudaMemcpy(v.data(), p, v.size()*sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct Event {
    cudaEvent_t e{};
    Event() { CUDA(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
};

// Independent integer reference: AND then popcount, no XOR recovery or BMMA.
__global__ void reference(const uint32_t* a, const uint32_t* b, int* c,
                          int m, int n, int words) {
    size_t idx = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(m)*n) return;
    const size_t row = idx / n, col = idx % n;
    int sum = 0;
    for (int w = 0; w < words; ++w)
        sum += __popc(a[row*words+w] & b[col*words+w]);
    c[idx] = sum;
}

enum class Pattern { Random, Zero, One, Checker, Single };
const char* name(Pattern p) {
    switch (p) {
        case Pattern::Random: return "random";
        case Pattern::Zero: return "all-zero";
        case Pattern::One: return "all-one";
        case Pattern::Checker: return "checkerboard";
        case Pattern::Single: return "single-bit";
    }
    return "?";
}

static std::vector<uint32_t> make_bits(int count, int k, Pattern p, bool b) {
    const int words = k/32;
    std::vector<uint32_t> v(static_cast<size_t>(count)*words);
    std::mt19937 rng(b ? 0x12345678u : 0x87654321u);
    for (int r=0; r<count; ++r) {
        if (p == Pattern::Single) {
            // Cycle through word, BMMA-slice and stage boundaries, with
            // differing A/B indices to exercise zero as well as one outputs.
            const int bit = static_cast<int>((static_cast<int64_t>(r)*37 + (b ? 31 : 0)) % k);
            v[static_cast<size_t>(r)*words + bit/32] = uint32_t{1} << (bit%32);
        } else {
            for (int w=0; w<words; ++w) {
                uint32_t x = 0;
                if (p == Pattern::Random) x = rng();
                if (p == Pattern::One) x = ~uint32_t{0};
                if (p == Pattern::Checker) x = ((r + b) & 1) ? 0x55555555u : 0xaaaaaaaau;
                v[static_cast<size_t>(r)*words+w] = x;
            }
        }
    }
    return v;
}
static std::vector<int> counts(const std::vector<uint32_t>& v, int count, int words) {
    std::vector<int> out(count);
    for (int r=0; r<count; ++r)
        for (int w=0; w<words; ++w)
            out[r] += __builtin_popcount(v[static_cast<size_t>(r)*words+w]);
    return out;
}

struct Case {
    int m,n,k;
    size_t elements;
    Device<uint32_t> a,b;
    Device<int> rows,cols,c;
    Case(int m_, int n_, int k_, Pattern p)
        : m(m_), n(n_), k(k_), elements(static_cast<size_t>(m)*n),
          a(static_cast<size_t>(m)*(k/32)), b(static_cast<size_t>(n)*(k/32)),
          rows(m), cols(n), c(elements) {
        auto av = make_bits(m,k,p,false), bv = make_bits(n,k,p,true);
        a.upload(av); b.upload(bv);
        rows.upload(counts(av,m,k/32)); cols.upload(counts(bv,n,k/32));
    }
    void run() {
        launch_bmma(a.p,b.p,rows.p,cols.p,c.p,m,n,k);
        CUDA(cudaGetLastError());
    }
    bool verify(const char* label) {
        run();
        Device<int> ref(elements);
        reference<<<static_cast<unsigned>((elements+255)/256),256>>>(a.p,b.p,ref.p,m,n,k/32);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        std::vector<int> got(elements), want(elements);
        c.download(got); ref.download(want);
        size_t mismatches=0;
        int maxdiff=0;
        for (size_t i=0; i<elements; ++i) {
            if (got[i]!=want[i]) ++mismatches;
            maxdiff=std::max(maxdiff,std::abs(got[i]-want[i]));
        }
        std::cout << "Correctness " << m << "x" << n << "x" << k << " " << label
                  << ": " << (mismatches ? "FAIL" : "PASS")
                  << " mismatches=" << mismatches << " max_diff=" << maxdiff << std::endl;
        return mismatches==0;
    }
};

static void benchmark(Case& test, int warmup, int iterations) {
    for (int i=0; i<warmup; ++i) test.run();
    CUDA(cudaDeviceSynchronize());
    // Queue events in one stream; synchronize once after all measured launches.
    std::vector<Event> events(iterations+1);
    for (int i=0; i<iterations; ++i) {
        CUDA(cudaEventRecord(events[i].e));
        test.run();
    }
    CUDA(cudaEventRecord(events.back().e));
    CUDA(cudaEventSynchronize(events.back().e));
    std::vector<float> ms(iterations);
    for (int i=0; i<iterations; ++i)
        CUDA(cudaEventElapsedTime(&ms[i],events[i].e,events[i+1].e));
    const double mean=std::accumulate(ms.begin(),ms.end(),0.0)/iterations;
    std::sort(ms.begin(),ms.end());
    const double median=(ms[(iterations-1)/2]+ms[iterations/2])/2.0;
    const double tmac=double(test.m)*test.n*test.k/(mean*1e9);
    std::cout << std::fixed << std::setprecision(4)
              << "Benchmark " << test.m << "x" << test.n << "x" << test.k
              << " warmup=" << warmup << " iterations=" << iterations << "\n"
              << "ms/iteration mean=" << mean << " median=" << median
              << " min=" << ms.front() << " max=" << ms.back() << "\n"
              << "Throughput (mean): " << tmac << " T-bMAC/s; " << 2*tmac << " TOPS\n";
    if (test.m==4096 && test.n==4096 && test.k==4096)
        std::cout << "300 T-bMAC/s gate: " << (tmac>=300 ? "PASS" : "FAIL") << "\n";
    else
        std::cout << "300 T-bMAC/s gate: NOT EVALUATED (requires 4096 cubed)\n";
}

static int number(const char* s) {
    size_t pos=0;
    int v=std::stoi(s,&pos);
    if (s[pos]!='\0' || v<=0) throw std::runtime_error("expected positive integer");
    return v;
}

int main(int argc, char** argv) {
    try {
        int m=4096,n=4096,k=4096,iterations=100,warmup=20;
        bool check_only=false;
        for (int i=1; i<argc; ++i) {
            std::string arg=argv[i];
            if (arg=="--help") {
                std::cout << "bmma_bench [--check-only] [--m M --n N --k K] "
                             "[--iterations I (>=20)] [--warmup W]\n";
                return 0;
            }
            if (arg=="--check-only") { check_only=true; continue; }
            if (i+1==argc) throw std::runtime_error("missing value for "+arg);
            int v=number(argv[++i]);
            if (arg=="--m") m=v;
            else if (arg=="--n") n=v;
            else if (arg=="--k") k=v;
            else if (arg=="--iterations") iterations=v;
            else if (arg=="--warmup") warmup=v;
            else throw std::runtime_error("unknown option "+arg);
        }
        if (m%128 || n%128 || k%128 || iterations<20 ||
            m>32768 || n>32768 || k>32768 || iterations>100000)
            throw std::runtime_error("M,N,K must be multiples of 128 <=32768; iterations 20..100000");
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop,0));
        std::cout << "GPU: " << prop.name << " sm_" << prop.major << prop.minor << std::endl;
        if (prop.major!=7 || prop.minor!=5)
            throw std::runtime_error("requires a Turing sm_75 GPU");
        CUDA(configure_bmma());
        bool good=true;
        for (int s : {128,256,512}) {
            for (Pattern p : {Pattern::Random,Pattern::Zero,Pattern::One,Pattern::Checker,Pattern::Single}) {
                Case test(s,s,s,p);
                good = test.verify(name(p)) && good;
            }
        }
        { Case test(128,256,640,Pattern::Random); good=test.verify("random rectangular / K tail") && good; }
        { Case test(1152,384,640,Pattern::Random); good=test.verify("random tall rectangular / K tail") && good; }
        { Case test(384,1152,640,Pattern::Random); good=test.verify("raster partial N group / K tail") && good; }
        // Exercise all full K=4096 stages even in --check-only mode.
        for (Pattern p : {Pattern::Random,Pattern::Zero,Pattern::One,Pattern::Checker,Pattern::Single}) {
            Case test(128,256,4096,p);
            good = test.verify(name(p)) && good;
        }
        if (!good) { std::cout << "Correctness FAIL\n"; return 1; }
        if (check_only) { std::cout << "Correctness PASS\n"; return 0; }
        Case test(m,n,k,Pattern::Random);
        if (!test.verify("benchmark inputs")) { std::cout << "Correctness FAIL\n"; return 1; }
        std::cout << "Correctness PASS\n";
        benchmark(test,warmup,iterations);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 2;
    }
}
