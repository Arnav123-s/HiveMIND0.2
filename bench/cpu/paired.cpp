// Compile this driver separately against each revision's own engine and headers.
#include <engine.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include "native_platform.h"

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t ctx = 512, vocab = 256, prompt = 384, steps = 64, shard = 8;

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::uint64_t peak_rss_bytes() {
#ifdef _WIN32
    return working_set_bytes(true);
#else
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024ULL;
#endif
#endif
}

std::string digest(const std::vector<float>& logits) {
    return sha256_bytes(reinterpret_cast<const std::uint8_t*>(logits.data()),
                        logits.size() * sizeof(float));
}

void step(BinaryTransformerEngine& engine, const std::uint8_t* tokens, std::size_t pos,
          float* out) {
#ifdef BENCH_W4
    engine.decode_prefix(tokens, pos + 1, out);
#else
    engine.forward_step(tokens[pos], pos, out);
#endif
}

// Teacher forcing through the exact same cached call used for timing. Hash only
// rows with a next-byte target, in the order used by the saved P3b gate.
void score(BinaryTransformerEngine& engine, const std::uint8_t* tokens, std::size_t offset) {
    std::vector<float> logits(shard * (ctx - 1) * vocab);
    double nll = 0;
    for (std::size_t b = 0; b < shard; ++b, tokens += ctx) {
        engine.reset_kv_cache();
        for (std::size_t t = 0; t < ctx - 1; ++t) {
            float* row = logits.data() + (b * (ctx - 1) + t) * vocab;
            step(engine, tokens, t, row);
            const float maximum = *std::max_element(row, row + vocab);
            double sum = 0;
            for (std::size_t v = 0; v < vocab; ++v) sum += std::exp(double(row[v] - maximum));
            nll += double(maximum) + std::log(sum) - row[tokens[t + 1]];
        }
    }
    if (!std::isfinite(nll)) throw std::runtime_error("non-finite NLL");
    std::cout << "{\"offset\":" << offset << ",\"nll\":" << nll
              << ",\"logits_sha256\":\"" << digest(logits)
              << "\",\"peak_rss_bytes\":" << peak_rss_bytes() << "}\n";
}

void wait_for_turn() {
    std::cout.put('r').flush();
    if (std::cin.get() != 'g') throw std::runtime_error("missing permit");
}

void race(BinaryTransformerEngine& engine, std::uint8_t* tokens, std::size_t block) {
    std::vector<float> scratch(prompt * vocab), trace((steps + 1) * vocab);
    std::vector<double> ms(steps);
    engine.forward_sequence(tokens, prompt, scratch.data());
    step(engine, tokens, prompt, trace.data());
    engine.reset_kv_cache();
    wait_for_turn();
    const auto begin = Clock::now();
    engine.forward_sequence(tokens, prompt, scratch.data());
    const double prefill = elapsed_ms(begin);
    std::copy_n(scratch.data() + (prompt - 1) * vocab, vocab, trace.data());
    for (std::size_t i = 0; i < steps; ++i) {
        const auto pos = prompt + i;
        const float* last = trace.data() + i * vocab;
        tokens[pos] = std::max_element(last, last + vocab) - last;
        wait_for_turn();
        const auto start = Clock::now();
        step(engine, tokens, pos, trace.data() + (i + 1) * vocab);
        ms[i] = elapsed_ms(start);
    }
    // Let all three workers finish the last step before hashing and reporting.
    wait_for_turn();
    std::cout << "{\"block\":" << block << ",\"prefill_sha256\":\"" << digest(scratch)
              << "\",\"logits_sha256\":\"" << digest(trace)
              << "\",\"tokens_sha256\":\"" << sha256_bytes(tokens + prompt, steps)
              << "\",\"peak_rss_bytes\":" << peak_rss_bytes()
              << ",\"prefill_ms\":" << prefill << ",\"decode_ms\":[";
    for (std::size_t i = 0; i < steps; ++i) std::cout << (i ? "," : "") << ms[i];
    std::cout << "]}\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 6) throw std::runtime_error("expected export shared packed_sha mode block");
    const std::string root = std::string(argv[1]) + "/", mode = argv[4];
    const auto offset = std::stoul(argv[5]);
    if (mode != "score" && mode != "race") throw std::runtime_error("bad mode");
    std::vector<std::uint8_t> tokens((mode == "score" ? shard : 1) * ctx);
    std::ifstream held(root + "p3b_eval_slice.bin", std::ios::binary);
    if (!held.seekg(offset * ctx).read(reinterpret_cast<char*>(tokens.data()), tokens.size()))
        throw std::runtime_error("incomplete held-out blocks");
    EngineConfig cfg;
    cfg.backend = ExecBackend::AVX512;
    cfg.bitplanes = 16;
    cfg.num_threads = 1;
    BinaryTransformerEngine engine;
    engine.load(root + "p3b_packed_weights.bin", root + "p3b_scales.json", argv[2], cfg);
    if (engine.packed_sha256() != argv[3]) throw std::runtime_error("wrong packed model");
#ifdef BENCH_W16
    if (!engine.using_subset_sum()) throw std::runtime_error("subset-sum dispatch inactive");
#endif
    std::cout << std::setprecision(17);
    if (mode == "score") score(engine, tokens.data(), offset);
    else race(engine, tokens.data(), offset);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
