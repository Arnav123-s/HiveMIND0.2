// Offline, single-sequence K20b verification executable. No Python or runtime hooks.
#include "engine.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

using Byte = std::uint8_t;
constexpr std::size_t D = 768, H = D / 2, V = 256, T = 512;

template<class Container>
void read_exact(std::ifstream& f, Container& data) {
    if (!f.read(reinterpret_cast<char*>(data.data()), sizeof(data[0]) * data.size()))
        throw std::runtime_error("missing or truncated probe input");
}

// The generated copy uses these two calls at the entrance to block 12.
static void inject(Byte token, std::size_t pos, float* hidden);
#include "engine_probe.inc"

class Probe {
    std::array<std::array<float, D>, V> table{};
    std::array<std::array<float, H>, T> queries{};
    std::array<Byte, T> tokens{};
    std::uint64_t next = 0;
public:
    void install(BinaryTransformerEngine& e) {
        // Extra live buffers, sidecar staging, two caller logit arrays, JSON output.
        e.budget_.reserve({sizeof(Probe) + 2 * 1024 * 1024});
        BinaryLinearLayer layer;
        std::array<Byte, D * D / 8> packed;
        std::ifstream file("head.bin", std::ios::binary);
        read_exact(file, packed);
        pack_weight_layer_from_p3_bytes(packed.data(), D, D, layer);
        layer.alpha.resize(D);
        layer.beta.resize(D);
        read_exact(file, layer.alpha);
        read_exact(file, layer.beta);
        if (file.peek() != EOF) throw std::runtime_error("trailing head bytes");

        // Same 16-plane packed projection as the 48 body matrices. Reuse native
        // scratch for normalized embeddings and projected (address, gate) pairs.
        LayerNormParams identity;
        identity.weight.assign(D, 1.f);
        identity.bias.assign(D, 0.f);
        float* z = e.ws_ln_.data();
        float* out = e.ws_proj_.data();
        e.layernorm_forward(identity, e.tok_weight_.data(), V, z);
        e.qlinear_forward(layer, z, V, out);
        for (std::size_t b = 0; b < V; ++b) {
            for (std::size_t j = 0; j < H; ++j) {
                const auto i = b * D + j;
                table[b][j] = out[i];
                table[b][j + H] = .5f * ((z[i] + z[i + H]) * std::tanh(out[i + H]));
            }
        }
        e.budget_.check();
    }

    void reset() { next = 0; }  // overwrite before read, including after shorter prefill

    void read(Byte token, std::size_t pos, float* hidden) {
        if (pos == 0) reset();
        if (pos >= T || pos != next) throw std::runtime_error("noncontiguous prefix");
        tokens[next++] = token;
        auto& q = queries[pos];
        double norm = 0;
        for (std::size_t j = 0; j < H; ++j) {
            const auto lag = j / (H / 4);
            q[j] = pos >= lag ? table[tokens[pos - lag]][j] : 0.f;
            norm += static_cast<double>(q[j]) * q[j];
        }
        const float denom = std::max(1.e-12f, static_cast<float>(std::sqrt(norm)));
        for (auto& x : q) x /= denom;

        std::array<float, T> scores{};  // slot 0 has zero key and value
        float hi = 0;
        for (std::size_t s = 1; s <= pos; ++s) {
            double dot = 0;
            for (std::size_t j = 0; j < H; ++j)
                dot += static_cast<double>(q[j]) * queries[s - 1][j];
            scores[s] = 18.f * static_cast<float>(dot);
            hi = std::max(hi, scores[s]);
        }
        double sum = 0;
        for (std::size_t s = 0; s <= pos; ++s) {
            scores[s] = std::exp(scores[s] - hi);
            sum += scores[s];
        }
        const float inv = static_cast<float>(1. / sum);
        std::array<float, H> readout{};
        for (std::size_t s = 1; s <= pos; ++s) {
            const float p = scores[s] * inv;
            for (std::size_t j = 0; j < H; ++j)
                readout[j] += p * table[tokens[s]][H + j];
        }
        for (std::size_t j = 0; j < D; ++j) hidden[j] += 3.f * readout[j % H];
    }
};

static Probe reader;
static void inject(Byte token, std::size_t pos, float* hidden) {
    reader.read(token, pos, hidden);
}

int main() {
    std::array<Byte, T + 1> bytes;
    std::ifstream input("row.bin", std::ios::binary);
    read_exact(input, bytes);
    if (input.peek() != EOF) throw std::runtime_error("invalid row");
    BinaryTransformerEngine e;
    EngineConfig cfg;
    cfg.num_threads = 1;
    cfg.backend = ExecBackend::Scalar;
    cfg.bitplanes = 16;
    cfg.ram_cap_bytes = 2'000'000'000;
    e.load("body.bin", "scales.json", "shared.bin", cfg);
    reader.install(e);
    if (e.using_avx512()) throw std::runtime_error("expected scalar");
    std::vector<float> full(T * V), split(T * V);
    std::array<Byte, 9> poison{255, 0, 1, 255, 200, 13, 1, 0, 0};
    e.forward_sequence(poison.data(), poison.size(), split.data());
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    e.forward_sequence(bytes.data(), T, full.data());
    auto mid = Clock::now();
    e.reset_kv_cache();
    reader.reset();
    // Mixed path, including the final position and every incremental offset.
    e.forward_step(bytes[0], 0, split.data());
    if (std::memcmp(full.data(), split.data(), V * sizeof(float)))
        throw std::runtime_error("position zero differs");
    e.forward_sequence(bytes.data(), 1, split.data());
    for (std::size_t i = 1; i < T; ++i)
        e.forward_step(bytes[i], i, split.data() + i * V);
    auto end = Clock::now();
    if (std::memcmp(full.data(), split.data(), full.size() * sizeof(float)))
        throw std::runtime_error("incremental logits differ");
    std::ofstream logits("native.bin", std::ios::binary);
    logits.write(reinterpret_cast<char*>(full.data()), full.size() * sizeof(float));
    logits.close();
    struct rusage usage{};
    if (!logits || getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("probe I/O");
    std::cout << "{\"peak_bytes\":" << usage.ru_maxrss * 1024ULL
              << ",\"reader_bytes\":" << sizeof(Probe)
              << ",\"prefill_seconds\":" << std::chrono::duration<double>(mid - start).count()
              << ",\"split_seconds\":" << std::chrono::duration<double>(end - mid).count()
              << ",\"bit_exact_rows\":" << T << "}\n";
}
