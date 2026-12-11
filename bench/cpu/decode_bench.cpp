// Built against each compared revision by race.py. Use its own engine header.
#include <engine.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int main(int argc, char** argv) try {
    if (argc != 7) throw std::runtime_error("expected export shared mode block steps packed_sha");
    const std::string root = std::string(argv[1]) + "/", mode = argv[3];
    const auto block = std::stoul(argv[4]), steps = std::stoul(argv[5]);
    constexpr std::size_t prompt = 384, ctx = 512, vocab = 256;
    if (steps == 0 || steps > ctx - prompt) throw std::runtime_error("bad decode length");
    std::vector<std::uint8_t> tokens(ctx);
    std::ifstream held(root + "p3b_eval_slice.bin", std::ios::binary);
    if (!held.seekg(block * ctx).read(reinterpret_cast<char*>(tokens.data()), prompt)) {
        throw std::runtime_error("missing prompt");
    }
    EngineConfig cfg;
    cfg.backend = ExecBackend::AVX512;
    BinaryTransformerEngine engine;
    engine.load(root + "p3b_packed_weights.bin", root + "p3b_scales.json", argv[2], cfg);
#ifdef EXPECT_SUBSET_SUM
    if (!engine.using_subset_sum()) throw std::runtime_error("subset-sum dispatch inactive");
#endif
    if (engine.packed_sha256() != argv[6]) throw std::runtime_error("wrong packed model");
    std::vector<float> scratch(ctx * vocab), trace((steps + 1) * vocab);
    std::vector<double> times(steps);

    // Warm both the sequence and single-token paths before resetting for the trial.
    engine.forward_sequence(tokens.data(), prompt, scratch.data());
    engine.forward_step(0, prompt, trace.data());
    engine.reset_kv_cache();
    const auto begin = Clock::now();
    engine.forward_sequence(tokens.data(), prompt, scratch.data());
    const double prefill = elapsed_ms(begin);
    std::copy_n(scratch.data() + (prompt - 1) * vocab, vocab, trace.data());
    for (std::size_t i = 0; i < steps; ++i) {
        const auto pos = prompt + i;
        const float* last = trace.data() + i * vocab;
        float* next = trace.data() + (i + 1) * vocab;
        tokens[pos] = std::max_element(last, last + vocab) - last;
        const auto start = Clock::now();
        if (mode == "uncached") {
            // Recompute from position zero, with no reads from the previous call.
            engine.forward_sequence(tokens.data(), pos + 1, scratch.data());
            std::copy_n(scratch.data() + pos * vocab, vocab, next);
        } else if (mode == "step") {
            engine.forward_step(tokens[pos], pos, next);
#ifndef LEGACY_STEP_ONLY
        } else if (mode == "prefix") {
            engine.decode_prefix(tokens.data(), pos + 1, next);
#endif
        } else {
            throw std::runtime_error("bad decode mode");
        }
        times[i] = elapsed_ms(start);
    }
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    const auto digest = sha256_bytes(reinterpret_cast<const std::uint8_t*>(trace.data()),
                                     trace.size() * sizeof(float));
    std::cout << std::setprecision(12) << "{\"block\":" << block
              << ",\"logits_sha256\":\"" << digest << "\",\"peak_rss_bytes\":"
              << usage.ru_maxrss * 1024L << ",\"prefill_ms\":" << prefill << ",\"decode_ms\":[";
    for (std::size_t i = 0; i < steps; ++i) std::cout << (i ? "," : "") << times[i];
    std::cout << "]}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
