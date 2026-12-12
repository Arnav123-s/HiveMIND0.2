// Test-only instrumentation. This is never linked into the timed engine.
#include "engine.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <fstream>
#include <stdexcept>

namespace {
std::size_t checked = 0;

// Reconstruct unsigned activations from the original scalar bitplanes.
// Expand one weight row at a time, then take an independent int64 dot.
void oracle(const BinaryLinearLayer& layer, const Words& planes, std::size_t m,
            const std::uint32_t* actual, int threads) {
    const auto n = layer.out_features, k = layer.in_features, blocks = (k+KB-1)/KB;
    auto index = [blocks](std::size_t r, std::size_t j, std::size_t tile) {
        return ((r/tile*blocks + j/KB)*tile + r%tile)*8 + j%KB/64;
    };
    std::vector<std::uint32_t> values(m*k);
    for (std::size_t t = 0; t < m; ++t)
        for (std::size_t bit = 0; bit < 16; ++bit)
            for (std::size_t j = 0; j < k; ++j)
                values[t*k+j] |= ((planes[index(t*16+bit,j,MR)] >> (j%64)) & 1) << bit;

    std::size_t errors = 0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(+:errors)
    for (std::size_t r = 0; r < n; ++r) {
        std::int32_t weights[3072];
        for (std::size_t j = 0; j < k; ++j)
            weights[j] = (layer.packed_b[index(r,j,NR)] >> (j%64)) & 1;
        for (std::size_t t = 0; t < m; ++t) {
            std::int64_t dot = 0;
            #pragma omp simd reduction(+:dot)
            for (std::size_t j = 0; j < k; ++j)
                dot += std::int64_t(values[t*k+j]) * weights[j];
            errors += dot != actual[t*n+r];
        }
    }
    if (errors) throw std::runtime_error("int64 dot mismatch");
}
} // namespace

// Called before reconstruction. Compare every path to the same live chunk,
// including the original AVX2 fused XNOR and both bitplane implementations.
void check_prefill_chunk(const BinaryLinearLayer& layer, const float* x, std::size_t m,
                         const TokenQuantMeta* meta, const std::uint32_t* actual, int threads) {
    const auto n = layer.out_features, k = layer.in_features;
    if (k > 3072) throw std::runtime_error("expected P3b dimensions");
    Words planes(m*16*((k+KB-1)/KB)*8), a(m*k/4);
    std::vector<TokenQuantMeta> original(m);
    std::vector<std::uint32_t> dots(m*n), counts(m*n*16);
    pack_prefill16(x, m, k, a.data(), original.data(), threads);
    for (auto backend : {ExecBackend::Scalar, ExecBackend::AVX2, ExecBackend::AVX512}) {
        const auto impl = select_backend(backend);
        const std::string name = backend_name(backend);
        if (!impl.prefill16) throw std::runtime_error(name + " tiling unavailable");
        impl.prefill16(a.data(), layer.packed_b.data(), layer.row_popcnt.data(), dots.data(),
                       m, n, k, threads);
        if (!std::equal(dots.begin(), dots.end(), actual))
            throw std::runtime_error(name + " raw dot mismatch");
        impl.pack(x, m, k, 16, planes.data(), original.data(), threads);
        if (std::memcmp(meta, original.data(), m*sizeof(*meta)))
            throw std::runtime_error(name + " quantization mismatch");
        if (backend == ExecBackend::Scalar) oracle(layer, planes, m, actual, threads);
        if (impl.xnor16) {
            const auto weights = pack_xnor16_weights(layer.packed_b, n, k);
            impl.xnor16(planes.data(), weights.data(), layer.row_popcnt.data(),
                        dots.data(), m, n, k, threads);
        } else {
            impl.gemm(planes.data(), layer.packed_b.data(), counts.data(), m*16, n, k, threads);
            std::fill(dots.begin(), dots.end(), 0);
            for (std::size_t t = 0; t < m; ++t)
                for (int bit = 0; bit < 16; ++bit)
                    for (std::size_t r = 0; r < n; ++r)
                        dots[t*n+r] += counts[(t*16+bit)*n+r] << bit;
        }
        if (!std::equal(dots.begin(), dots.end(), actual))
            throw std::runtime_error(name + " c558b5c count mismatch");
    }
    checked += m*n;
}

// FP32 learning itself has no integer dot. Feed its real projection inputs
// to the checked integer kernels in isolation, without altering gradients.
struct PrefillReplay {
    static void run(BinaryTransformerEngine& engine, const char* path) {
        std::ifstream stream(path, std::ios::binary);
        std::vector<float> x(128*3072), y(128*3072);
        for (int window = 0; window < 8; ++window) {
            checked = 0;
            for (const auto& b : engine.blocks_) {
                for (const auto* layer : {&b.qkv, &b.proj, &b.fc1, &b.fc2}) {
                    const auto bytes = 128*layer->in_features*sizeof(float);
                    if (!stream.read(reinterpret_cast<char*>(x.data()), bytes))
                        throw std::runtime_error("missing training activation");
                    engine.qlinear_forward(*layer, x.data(), 128, y.data());
                }
            }
            if (checked != 128*12*9*768) throw std::runtime_error("missing training dots");
            std::cout << checked << std::endl;
        }
        if (stream.peek() != EOF) throw std::runtime_error("trailing activations");
    }
};

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) throw std::runtime_error("expected packed, scales, shared, threads");
    BinaryTransformerEngine engine;
    EngineConfig config;
    config.num_threads = std::stoi(argv[4]);
    if (config.num_threads <= 0) throw std::runtime_error("explicit thread count required");
    config.backend = ExecBackend::AVX512;
    engine.load(argv[1], argv[2], argv[3], config);
    if (argc == 6) {
        PrefillReplay::run(engine, argv[5]);
        return 0;
    }
    std::size_t m;
    while (std::cin >> m) {
        if (!m || m > config.ctx || std::cin.get() != '\n') throw std::runtime_error("bad length");
        std::vector<std::uint8_t> tokens(m);
        std::vector<float> logits(m*config.vocab);
        if (!std::cin.read(reinterpret_cast<char*>(tokens.data()), m))
            throw std::runtime_error("truncated prompt");
        checked = 0;
        engine.forward_sequence(tokens.data(), m, logits.data());
        if (checked != m*config.layers*9*config.dim) throw std::runtime_error("incomplete coverage");
        std::cout.write(reinterpret_cast<const char*>(logits.data()), logits.size()*sizeof(float));
        std::cout.flush();
    }
}
