// Engine B. Build with the upstream scalar and AVX translation units separately.
#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <sys/resource.h>
#include <iostream>
#include <stdexcept>

using Engine = BinaryTransformerEngine;
using Clock = std::chrono::steady_clock;
constexpr int V = 256;
using Bytes = std::vector<uint8_t>;
using Scores = std::vector<float>;

float diff(const Scores& a, const Scores& b, int n) {
    float error = 0;
    for (int i = 0; i < n * V; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("NaN/Inf");
        error = std::max(error, std::abs(a[i] - b[i]));
    }
    return error;
}

void exact(const Scores& a, const Scores& b, int n) {
    if (diff(a, b, n) != 0 || std::memcmp(a.data(), b.data(), n*V*sizeof(float)))
        throw std::runtime_error("packed parity failure");
}

// Import exactly the trainer's cosine and sine bits. Reloading a table also
// invalidates the KV cache, whose keys carry the old phases.
Scores read_tables() {
    Scores data(2*512*32);
    std::ifstream f("rope.bin", std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(data.data()), data.size()*sizeof(float))
        || f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("bad rope.bin");
    for (float value : data)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite rotary table");
    return data;
}

void load(Engine& net, bool treatment) {
    EngineConfig cfg;
    cfg.backend = ExecBackend::Scalar;  // W2b gate backend, excludes known AVX packer issue
    net.load("packed.bin", "scales.json", "shared.bin", cfg);
    if (treatment) net.set_rotary(read_tables());
}

// No co-resident second model when charging per-engine memory.
void measure_memory(const Bytes& x, bool treatment) {
    Engine net;
    load(net, treatment);
    Scores out(64*V);
    net.forward_sequence(x.data(), 64, out.data());
    for (int i = 64; i < 256; ++i) net.forward_step(x[i], i, out.data());
    rusage stat{};
    if (getrusage(RUSAGE_SELF, &stat)) throw std::runtime_error("getrusage");
    std::ifstream status("/proc/self/status");
    std::string key;
    long swap = -1;
    while (status >> key) {
        if (key == "VmSwap:") {
            status >> swap;
            break;
        }
    }
    std::cout << R"({"peak_bytes":)" << stat.ru_maxrss*1024
              << R"(,"swap_bytes":)" << swap*1024 << "}\n";
}

int main(int argc, char** argv) {
    Engine nets[2];
    Bytes x(256);
    for (int i = 0; i < 256; ++i) x[i] = (37*i + 11) % 256;
    if (argc == 2) {
        measure_memory(x, std::stoi(argv[1]) == 1);
        return 0;
    }
    Scores off(64*V), ref(64*V), test(64*V);
    for (int i : {0, 1}) {
        load(nets[i], i);
        nets[i].forward_sequence(x.data(), 64, i ? ref.data() : off.data());
    }
    exact(ref, off, 1);
    if (diff(ref, off, 64) == 0) throw std::runtime_error("treatment inactive");
    auto& net = nets[1];
    const Scores tables[] = {nets[0].rotary_data(), net.rotary_data()};
    const auto bytes = tables[1].size() * sizeof(float);
    if (std::memcmp(tables[1].data(), read_tables().data(), bytes))
        throw std::runtime_error("rotary import mismatch");
    auto digest = sha256_bytes(reinterpret_cast<const uint8_t*>(tables[1].data()), bytes);
    auto future = x;
    for (int t = 32; t < 64; ++t) future[t] ^= 255;
    net.forward_sequence(future.data(), 64, test.data());
    exact(ref, test, 32);
    std::cout << std::setprecision(12) << R"({"backend":"scalar","rope_sha256":")"
              << digest << R"(","causal":true,"exact_cache":true,)";

    for (int n : {40, 1}) {
        net.forward_sequence(x.data() + 91, 64, test.data());  // stale unrelated prefix
        net.forward_sequence(x.data(), n, test.data());
        for (int t = n; t < 64; ++t)
            net.forward_step(x[t], t, test.data() + t*V);
        exact(ref, test, 64);
        std::cout << "\"max_error_L" << n << "\":" << diff(ref, test, 64) << ",";
    }
    net.reset_kv_cache();
    net.forward_step(x[0], 0, test.data());
    net.forward_step(x[1], 1, test.data()+V);
    exact(ref, test, 2);

    // Warm both, then balance block order at identical KV lengths.
    double times[2] = {};
    for (auto& engine : nets) {
        for (int j = 0; j < 16; ++j) engine.forward_step(x[j], j, test.data());
        engine.reset_kv_cache();
    }
    // Cross over the same two allocations. Each carries both conditions.
    for (int round : {0, 1}) {
        for (int k : {0, 1}) {
            nets[k].set_rotary(tables[k != round]);
            nets[k].forward_sequence(x.data(), 64, test.data());
            exact(k != round ? ref : off, test, 64);
            nets[k].reset_kv_cache();
        }
        for (int i = 0; i < 32; ++i) {
            for (int k : {i%2, 1-i%2}) {
                const auto before = Clock::now();
                for (int t = 8*i; t < 8*(i+1); ++t)
                    nets[k].forward_step(x[t], t, test.data());
                times[k != round] += std::chrono::duration<double>(Clock::now()-before).count();
            }
        }
    }
    std::cout << R"("runs":2,"tokens_per_run":256,"control_s":)" << times[0]
              << R"(,"treatment_s":)" << times[1]
              << R"(,"ratio":)" << times[1]/times[0] << "}\n";
}
