#include "engine.h"
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

static void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

template<class F> static void must_reject(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid cache position");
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
            for (bool constant : {false, true}) {
                for (float& v : x) v = constant ? -2.0f : float(rng() % 1001) / 123.0f - 4.0f;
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

int main() {
    check_subset_sums();
    EngineConfig cfg;
    cfg.dim = 128;
    cfg.heads = cfg.layers = 2;
    cfg.ctx = 33;
    BinaryTransformerEngine engine;
    engine.load("packed.bin", "scales.json", "shared.bin", cfg);
    std::vector<std::uint8_t> tokens(cfg.ctx);
    for (std::size_t t = 0; t < tokens.size(); ++t) tokens[t] = (t * 37 + 9) % cfg.vocab;
    auto other = tokens;
    other[7] ^= 0x55;
    std::vector<float> ref(cfg.ctx * cfg.vocab), branch(ref.size()), row(cfg.vocab);
    auto check_row = [&](const std::vector<float>& expected, std::size_t len) {
        require(engine.cached_tokens() == len, "invalid cached length");
        require(!std::memcmp(row.data(), expected.data() + (len - 1) * cfg.vocab,
                             cfg.vocab * sizeof(float)), "logits differ from scalar prefill");
    };
    for (int planes : {1, 15, 16, 24}) {
        engine.set_runtime(ExecBackend::Scalar, 1, planes);
        engine.forward_sequence(tokens.data(), cfg.ctx, ref.data());
        engine.forward_sequence(other.data(), cfg.ctx, branch.data());
        for (auto backend : {ExecBackend::Scalar, ExecBackend::Auto}) {
            engine.set_runtime(backend, 2, planes);
            require(engine.using_subset_sum() == (engine.using_avx512() && planes < 24),
                    "wrong subset dispatch or overflow fallback");
            engine.reset_kv_cache();
            must_reject([&] { engine.forward_step(0, 1, row.data()); });
            must_reject([&] { engine.decode_prefix(tokens.data(), 0, row.data()); });
            must_reject([&] { engine.decode_prefix(tokens.data(), cfg.ctx + 1, row.data()); });
            for (auto len : {10, 11, 11, 4, 9, 33}) {
                engine.decode_prefix(tokens.data(), len, row.data());
                check_row(ref, len);
            }
            must_reject([&] { engine.forward_step(0, cfg.ctx, row.data()); });
            engine.decode_prefix(other.data(), 16, row.data());
            check_row(branch, 16);
            engine.forward_step(tokens[7], 7, row.data());
            check_row(ref, 8);
            engine.forward_sequence(other.data(), 3, branch.data());
            must_reject([&] { engine.forward_step(0, 4, row.data()); });
            engine.decode_prefix(other.data(), 20, row.data());
            check_row(branch, 20);
            engine.set_runtime(backend, 1, planes == 16 ? 24 : 16);
            require(engine.cached_tokens() == 0, "precision change retained stale KV");
            engine.set_runtime(backend, 1, planes);
            for (std::size_t t = 0; t < cfg.ctx; ++t) {
                engine.forward_step(tokens[t], t, row.data());
                check_row(ref, t + 1);
            }
            engine.reset_kv_cache();
            require(engine.cached_tokens() == 0, "reset retained stale KV");
            must_reject([&] { engine.forward_step(0, 1, row.data()); });
            engine.decode_prefix(tokens.data(), 1, row.data());
            check_row(ref, 1);
            std::string batched_sha, decode_sha;
            const auto batched = engine.evaluate_bpb(tokens.data(), 1, nullptr, &batched_sha);
            const auto decoded = engine.evaluate_bpb(tokens.data(), 1, nullptr, &decode_sha, true);
            const auto expected = sha256_bytes(reinterpret_cast<const std::uint8_t*>(ref.data()),
                                               (cfg.ctx - 1) * cfg.vocab * sizeof(float));
            require(batched == decoded && batched_sha == expected && decode_sha == expected,
                    "decode score or scored rows differ from prefill");
        }
    }
    engine.load("packed.bin", "scales.json", "shared.bin", cfg);
    require(engine.cached_tokens() == 0, "load retained stale KV");
    cfg.subset_sum = false;
    engine.load("packed.bin", "scales.json", "shared.bin", cfg);
    require(!engine.using_subset_sum(), "subset opt-out ignored");
    std::cout << "PASS: prefix reuse, branch, rewind, reset, reload, bounds and bit-exact decode\n";
}
