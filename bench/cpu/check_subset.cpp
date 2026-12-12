#include "engine.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

static void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

static void check_subset_sums() {
    if (!cpu_has_avx512_vpopcntdq()) {
        std::cout << "SKIP: AVX-512 subset sums unavailable\n";
        return;
    }
    constexpr std::size_t n = 2 * LUT_ROWS;
    std::mt19937 rng(72);
    for (std::size_t k : {768, 3072}) {
        std::vector<std::uint32_t> weights(n*k/32), tables(4*k), sums(n);
        std::vector<float> x(k);
        for (auto& word : weights) word = rng();
        for (std::size_t i = 0; i < weights.size(); i += LUT_ROWS) {
            weights[i] = 0;
            weights[i+1] = UINT32_MAX;
        }
        for (int p : {1, 16, 20}) {
            for (int pattern : {0, 1, 2}) {
                // Random inputs, zero range, then a near-maximal sum in the all-ones row.
                for (float& v : x) v = pattern ? 2.0f : float(rng() % 1001) / 123.0f - 4.0f;
                if (pattern == 2) x[0] = -2.0f;
                Words planes(((p + MR-1)/MR) * ((k + KB-1)/KB) * MR * 8);
                TokenQuantMeta ref;
                pack_activations_scalar(x.data(), 1, k, p, planes.data(), &ref, 1);
                std::vector<std::uint32_t> q(k);
                for (int b = 0; b < p; ++b) {
                    for (std::size_t j = 0; j < k; ++j) {
                        const auto word = ((b/MR * ((k+KB-1)/KB) + j/KB) * MR + b%MR) * 8 + j%KB/64;
                        q[j] |= ((planes[word] >> (j%64)) & 1u) << b;
                    }
                }
                const auto meta = subset_sum_avx512(x.data(), weights.data(), k, n, p,
                                                     tables.data(), sums.data(), 2);
                require(meta.xmin == ref.xmin && meta.delta == ref.delta && meta.s_tilde == ref.s_tilde,
                        "subset metadata mismatch");
                for (std::size_t r = 0; r < n; ++r) {
                    std::uint64_t expected = 0;
                    for (std::size_t j = 0; j < k; ++j) {
                        const auto word = (r/LUT_ROWS * (k/32) + j/32) * LUT_ROWS + r%LUT_ROWS;
                        if ((weights[word] >> (j%32)) & 1u) expected += q[j];
                    }
                    require(sums[r] == expected, "subset dot mismatch");
                }
            }
        }
    }
    std::cout << "PASS: exact subset sums vs scalar planes at K=768,3072\n";
}

static void check_engine(std::size_t dim) {
    EngineConfig cfg;
    cfg.num_threads = 1;
    cfg.dim = dim;
    cfg.heads = cfg.layers = 2;
    cfg.ctx = 49;  // Exercise both sides of the 8- and 32-position prefetch bounds.
    BinaryTransformerEngine engine, baseline;
    try {
        engine.load("packed.bin", "bad_shapes.json", "shared.bin", cfg);
        throw std::logic_error("accepted mismatched projection shapes");
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()).find("Wrong shape") != std::string::npos,
                "unexpected error loading malformed checkpoint");
    }
    engine.load("packed.bin", "scales.json", "shared.bin", cfg);
    cfg.subset_sum = false;
    baseline.load("packed.bin", "scales.json", "shared.bin", cfg);
    require(!baseline.using_subset_sum(), "subset opt-out ignored");

    std::vector<std::uint8_t> tokens(cfg.ctx);
    for (std::size_t t = 0; t < tokens.size(); ++t) tokens[t] = (t * 37 + 9) % cfg.vocab;
    std::vector<float> ref(cfg.ctx * cfg.vocab), actual(ref.size()), original(ref.size());
    // At dim 128 the widest projection (K=512) fits 23 planes but overflows at 24.
    for (int planes : {1, 23, 24, 16}) {
        tokens[0] ^= 0x55;
        engine.set_runtime(ExecBackend::Scalar, 1, planes);
        require(!engine.using_subset_sum(), "scalar backend selected subset sums");
        engine.forward_sequence(tokens.data(), cfg.ctx, ref.data());

        baseline.set_runtime(ExecBackend::Auto, 1, planes);
        baseline.reset_kv_cache();
        for (std::size_t t = 0; t < cfg.ctx; ++t) {
            baseline.forward_step(tokens[t], t, original.data() + t * cfg.vocab);
        }
        require(!std::memcmp(ref.data(), original.data(), ref.size() * sizeof(float)),
                "original step differs from scalar prefill");
        for (std::size_t prefix : {0, 11}) {
            engine.set_runtime(ExecBackend::Auto, prefix && engine.cpu().workers >= 2 ? 2 : 1, planes);
            const bool expected = cpu_has_avx512_vpopcntdq() && dim == 128 && planes <= 23;
            require(engine.using_subset_sum() == expected, "wrong dispatch or overflow fallback");
            engine.reset_kv_cache();
            std::fill(actual.begin(), actual.end(), 0.0f);
            if (prefix) engine.forward_sequence(tokens.data(), prefix, actual.data());
            for (std::size_t t = prefix; t < cfg.ctx; ++t) {
                engine.forward_step(tokens[t], t, actual.data() + t * cfg.vocab);
            }
            require(!std::memcmp(actual.data(), original.data(), actual.size() * sizeof(float)),
                    "cached logits differ from original step");
        }
    }
    engine.load("packed.bin", "scales.json", "shared.bin", cfg);
    require(!engine.using_subset_sum(), "reload retained subset tables");
    std::cout << "PASS: cached step, prefill continuation, dispatch, shape checks, reload at dim=" << dim << '\n';
}

int main(int argc, char** argv) {
    require(argc == 2, "expected model dimension from check_subset.py");
    const auto dim = std::stoul(argv[1]);
    if (dim == 128) check_subset_sums();
    check_engine(dim);
}
