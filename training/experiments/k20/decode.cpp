// Packed Engine B, unmodified upstream scalar backend (the AVX packer is excluded).
#include "engine.h"
#include "suffix.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
using Scores = std::vector<float>;
constexpr int T = 512, V = 256, Split = 480;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void exact(const Scores& a, const Scores& b, int tokens = T) {
    check(std::memcmp(a.data(), b.data(), tokens * V * sizeof(float)) == 0,
          "Engine B bitwise parity");
}

// The engine owns mutable KV. This stream also owns the visible bytes when
// enabled. A prefill replaces the prefix, including after a context slide.
struct Reader {
    BinaryTransformerEngine net;
    Bytes history;
    int used = 0;
    bool enabled = false;

    Reader() {
        EngineConfig cfg;
        cfg.backend = ExecBackend::Scalar;
        cfg.bitplanes = 24; // highest supported precision for both conditions
        net.load("packed.bin", "scales.json", "shared.bin", cfg);
        check(!net.using_avx512(), "unexpected backend");
    }

    void reset() {
        net.reset_kv_cache();
        history.clear();
        used = 0;
    }

    void prefill(const Bytes& x, int n, float* out) {
        if (n <= 0 || n > T || int(x.size()) < n) throw std::invalid_argument("bad prefill");
        // forward_sequence overwrites all reachable KV entries [0, n).
        net.forward_sequence(x.data(), n, out);
        history.clear();
        if (enabled) {
            history.reserve(T);
            history.assign(x.begin(), x.begin() + n);
            k20::apply(history.data(), n, 0, out);
        }
        used = n;
    }

    void step(uint8_t token, int pos, float* out) {
        if (pos != used || pos >= T) throw std::invalid_argument("stale, gapped or full");
        net.forward_step(token, pos, out);
        if (enabled) {
            history.push_back(token);
            k20::apply(history.data(), pos + 1, pos, out);
        }
        ++used;
    }
};

void reject(Reader& r, int pos) {
    Scores tmp(V);
    try {
        r.step(0, pos, tmp.data());
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("stale cache accepted");
}

void warm(Reader& r, const Bytes& x, Scores& altered) {
    // Observe physical invalidation, independently of the logical length guard.
    // A raw query at the last position can see all 511 prior keys and values.
    Scores clean(V), dirty(V), cleared(V);
    r.net.forward_step(x.back(), T - 1, clean.data());
    r.prefill(x, Split, altered.data());
    for (int i = Split; i < T; ++i)
        r.step(x[i], i, altered.data() + i * V);
    check(!r.enabled || r.history == x, "history not installed");
    r.net.forward_step(x.back(), T - 1, dirty.data());
    check(clean != dirty, "ineffective KV poison");
    r.reset();
    check(r.history.empty() && r.used == 0, "history not invalidated");
    reject(r, Split);
    r.net.forward_step(x.back(), T - 1, cleared.data());
    exact(clean, cleared, 1);
    r.reset();
}

void memory(const Bytes& x, bool on) {
    Reader r;
    r.enabled = on;
    Scores full(T * V), split(T * V);
    r.prefill(x, T, full.data());
    r.reset();
    r.prefill(x, Split, split.data());
    for (int i = Split; i < T; ++i)
        r.step(x[i], i, split.data() + i * V);
    exact(full, split);
    rusage stat{};
    check(getrusage(RUSAGE_SELF, &stat) == 0, "getrusage");
    std::ifstream status("/proc/self/status");
    std::string key;
    long swap = -1;
    while (status >> key) {
        if (key == "VmSwap:") {
            status >> swap;
            break;
        }
    }
    check(swap >= 0, "missing VmSwap");
    std::cout << R"({"peak_bytes":)" << stat.ru_maxrss * 1024
              << R"(,"swap_bytes":)" << swap * 1024 << "}\n";
}

struct Timing {
    double seconds[2][2]{};  // [arm][round]
    void report(int tokens) const {
        const double a = seconds[0][0] + seconds[0][1];
        const double b = seconds[1][0] + seconds[1][1];
        check(a > 0 && b > 0, "nonpositive elapsed");
        std::cout << R"({"rounds":2,"tokens_per_run":)" << tokens
                  << R"(,"control_s":)" << a << R"(,"treatment_s":)" << b
                  << R"(,"ratio":)" << b / a << R"(,"blocks_s":[[)"
                  << seconds[0][0] << "," << seconds[0][1] << "],["
                  << seconds[1][0] << "," << seconds[1][1] << "]]}";
    }
};

int main(int argc, char** argv) {
    Bytes x(T);
    std::ifstream file("tokens.bin", std::ios::binary);
    check(file.read(reinterpret_cast<char*>(x.data()), T) &&
          file.peek() == std::char_traits<char>::eof(), "expected 512 tokens");
    // Isolate the mechanism from differing native matmul reductions. Apply
    // the deployed operator to identical dense inputs, outside timing.
    if (argc == 2 && std::string(argv[1]) == "common") {
        Scores v(T * V);
        std::ifstream in("torch0.bin", std::ios::binary);
        check(bool(in.read(reinterpret_cast<char*>(v.data()), v.size()*sizeof(float))), "input");
        k20::apply(x.data(), T, 0, v.data());
        std::ofstream out("common.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(float));
        out.close();
        check(out.good(), "common output");
        return 0;
    }
    if (argc == 2) {
        memory(x, std::stoi(argv[1]) == 1);
        return 0;
    }
    Reader readers[2];
    Timing prefill, decode;
    Scores full[2], split[2], altered[2];
    auto future = x;
    for (int i = 496; i < T; ++i) future[i] ^= 255;
    for (int side : {0, 1}) {
        for (auto* buf : {full, split, altered}) buf[side].resize(T * V);
        readers[side].enabled = side;
        warm(readers[side], future, altered[side]);
    }

    // Exchange conditions across the two allocations. Prefills lead once per
    // side. Alternate eight-token decode blocks at identical cache lengths.
    for (int round : {0, 1}) {
        for (int k : {0, 1}) {
            auto& r = readers[k];
            const int side = k ^ round;
            r.enabled = side;
            r.reset();
            const auto start = Clock::now();
            r.prefill(x, T, full[side].data());
            prefill.seconds[side][round] = std::chrono::duration<double>(Clock::now()-start).count();
            reject(r, T);
            check(std::all_of(full[side].begin(), full[side].end(),
                              [](float v) { return std::isfinite(v); }), "nonfinite logits");
            exact(full[side], altered[side], 496);
            check(full[side] != altered[side], "ineffective future perturbation");
            r.reset();
            r.prefill(x, Split, split[side].data());
            reject(r, Split - 1);
            reject(r, Split + 1);
        }
        for (int i = Split; i < T; i += 8) {
            const int first = (i / 8) % 2;
            for (int k : {first, 1 - first}) {
                const int side = k ^ round;
                const auto start = Clock::now();
                for (int j = i; j < i + 8; ++j)
                    readers[k].step(x[j], j, split[side].data() + j * V);
                decode.seconds[side][round] += std::chrono::duration<double>(Clock::now()-start).count();
            }
        }
        for (int side : {0, 1}) exact(full[side], split[side]);
        check(!std::equal(full[0].begin() + Split * V, full[0].end(), full[1].begin() + Split * V),
              "inactive incremental fixture");
    }

    for (int side : {0, 1}) {
        std::ofstream output(side ? "b1.bin" : "b0.bin", std::ios::binary);
        output.write(reinterpret_cast<const char*>(full[side].data()), T * V * sizeof(float));
        output.close();
        check(output.good(), "logit export");
    }
    std::cout << std::setprecision(17) << R"({"backend":"scalar","bitplanes":24,"packed_sha256":")"
              << readers[0].net.packed_sha256()
              << R"(","exact_cache":true,"causal":true,"reset":true,"invalidation":true,)"
              << R"("max_error_L480":0,"prefill":)";
    prefill.report(T);
    std::cout << R"(,"decode":)";
    decode.report(T - Split);
    std::cout << "}\n";
}
