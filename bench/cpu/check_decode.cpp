#include "engine.h"
#include <cstring>
#include <iostream>
#include <stdexcept>

static void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

template<class F> static void must_reject(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid cache position");
}

int main() {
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
    std::cout << "PASS: prefix reuse, branch, rewind, reset, reload, bounds and bit-exact decode\n";
}
