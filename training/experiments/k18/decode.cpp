// Engine B. Compile the upstream scalar and AVX translation units separately.
#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

using Engine = BinaryTransformerEngine;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
using Scores = std::vector<float>;
constexpr int T = 512, D = 768, V = 256;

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

Scores read_floats(const std::string& path, size_t count) {
    Scores data(count);
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(data.data()), count*sizeof(float))
        || f.peek() != std::char_traits<char>::eof()) throw std::runtime_error("bad file: " + path);
    for (float value : data)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite value: " + path);
    return data;
}

void load(Engine& net, int side) {
    EngineConfig cfg;
    cfg.backend = ExecBackend::Scalar;
    cfg.bitplanes = 24;
    const auto dir = std::to_string(side) + "/";
    net.load(dir + "packed.bin", dir + "scales.json", dir + "shared.bin", cfg);
    if (net.using_avx512()) throw std::runtime_error("wrong engine backend");
}

void readout(Engine& net, int side) {
    net.set_output(side ? read_floats("1/head.bin", V*D) : Scores{});
}

void measure_memory(const Bytes& x, int side) {
    Engine net;
    load(net, side);
    readout(net, side);
    Scores out(T*V);
    net.forward_sequence(x.data(), 40, out.data());
    for (int t = 40; t < T; ++t) net.forward_step(x[t], t, out.data()+t*V);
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
    Bytes x(T);
    for (int t = 0; t < T; ++t) x[t] = (37*t + 11) % 256;
    if (argc == 2) {
        measure_memory(x, std::stoi(argv[1]));
        return 0;
    }
    auto future = x;
    for (int t = T/2; t < T; ++t) future[t] ^= 255;

    Engine nets[2];
    Scores full[2] = {Scores(T*V), Scores(T*V)};
    Scores out[2] = {Scores(T*V), Scores(T*V)};
    float errors[2];
    const auto head = read_floats("1/head.bin", V*D);
    for (int side : {0, 1}) {
        auto& net = nets[side];
        auto& ref = full[side];
        auto& test = out[side];
        load(net, side);
        readout(net, side);
        net.forward_sequence(x.data(), T, ref.data());
        auto torch = read_floats(std::to_string(side) + "/logits.bin", T*V);
        errors[side] = diff(ref, torch, T);
        if (side) {
            // Apply the exported classifier independently to the last LayerNorm.
            const float* h = net.normalized();
            for (int t = 0; t < T; ++t) {
                for (int v = 0; v < V; ++v) {
                    double dot = 0;
                    for (int j = 0; j < D; ++j) dot += double(h[t*D+j]) * head[v*D+j];
                    test[t*V+v] = static_cast<float>(dot);
                }
            }
            exact(ref, test, T);
            net.set_output({});
            net.forward_step(x[0], 0, test.data());
            if (!diff(ref, test, 1)) throw std::runtime_error("inactive readout");
            readout(net, side);
        }
        net.forward_sequence(future.data(), T, test.data());
        exact(ref, test, T/2);
        if (!diff(ref, test, T)) throw std::runtime_error("suffix ignored");
        if (net.empty_cache()) throw std::runtime_error("no populated KV to reset");
        net.reset_kv_cache();
        if (!net.empty_cache()) throw std::runtime_error("stale KV after reset");
        net.forward_sequence(x.data(), 40, test.data());
        for (int t = 40; t < 64; ++t) net.forward_step(x[t], t, test.data() + t*V);
        exact(ref, test, 64);
    }

    // Exact full-vs-step parity on both warmed engines. Charge sidecar I/O,
    // validation and installation once per run, reversing order at every block.
    double seconds[2] = {};
    for (int r : {0, 1}) {
        for (int i = 0; i < T; i += 8) {
            int first = (i / 8 + r) % 2;
            for (int side : {first, 1-first}) {
                auto& net = nets[side];
                const auto start = Clock::now();
                if (i == 0) {
                    net.reset_kv_cache();
                    readout(net, side);
                }
                for (int t = i; t < i+8; ++t)
                    net.forward_step(x[t], t, out[side].data() + t*V);
                seconds[side] += std::chrono::duration<double>(Clock::now()-start).count();
            }
        }
        for (int side : {0, 1}) exact(full[side], out[side], T);
    }
    auto digest = sha256_bytes(reinterpret_cast<const uint8_t*>(head.data()), V*D*sizeof(float));
    std::cout << std::setprecision(17) << R"({"backend":"scalar","bitplanes":24,"sidecar_sha256":")"
              << digest << R"(","causal":true,"exact_cache":true,"runs":2,"tokens_per_run":512,)"
              << R"("max_error":[)" << errors[0] << "," << errors[1]
              << R"(],"seconds":[)" << seconds[0] << "," << seconds[1] << "]}\n";
}
