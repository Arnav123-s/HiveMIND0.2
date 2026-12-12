#include "kernel.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

// Use the original 16 scalar bitplanes and the *unpacked* binary weights
// to check every dot before applying FP32 row scales or offsets.
static void check(std::size_t m, std::size_t n, std::size_t k,
                  const std::vector<KernelSet>& kernels, std::mt19937& rng) {
    const auto blocks = (k + KB - 1) / KB;
    const auto index = [blocks](std::size_t row, std::size_t col, std::size_t tile) {
        return ((row / tile * blocks + col / KB) * tile + row % tile) * 8 + col % KB / 64;
    };
    std::vector<std::uint8_t> weights(n * k);
    std::vector<std::uint32_t> popcnt(n);
    Words packed_b((n + NR - 1) / NR * blocks * NR * 8);
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t c = 0; c < k; ++c) {
            // Include all-one and all-zero rows alongside the random rows.
            const auto bit = j == 1 ? 1u : j == 2 ? 0u : rng() & 1u;
            weights[j * k + c] = bit;
            popcnt[j] += bit;
            packed_b[index(j, c, NR)] |= std::uint64_t(bit) << (c % 64);
        }
    }

    std::vector<float> x(m * k);
    for (auto& v : x) v = float(rng() % 10001) / 997.f - 5.f;
    if (m >= 4) {
        std::fill_n(x.data() + k, k, -2.f);  // zero range
        std::fill_n(x.data() + 2 * k, k, 1.f);
        x[2 * k] = -1.f;                     // (k - 1) * 65535 on row 1
        float* half = x.data() + 3 * k;
        half[0] = 0.f;
        half[1] = 65535.f;
        for (std::size_t c = 2; c < k; ++c) half[c] = float(rng() % 65535) + 0.5f;
    }
    Words planes(m * 16 * blocks * 8);
    std::vector<TokenQuantMeta> ref(m);
    pack_activations_scalar(x.data(), m, k, 16, planes.data(), ref.data(), 1);
    std::vector<std::int64_t> expected(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t c = 0; c < k; ++c) {
            std::int64_t q = 0;
            for (int b = 0; b < 16; ++b)
                q |= ((planes[index(i * 16 + b, c, MR)] >> (c % 64)) & 1u) << b;
            for (std::size_t j = 0; j < n; ++j)
                expected[i * n + j] += q * weights[j * k + c];
        }
    }

    const auto shape = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
    for (int threads : {1, 2}) {
        Words a(m * k / 4 + 1, UINT64_MAX);
        std::vector<TokenQuantMeta> meta(m);
        pack_prefill16(x.data(), m, k, a.data(), meta.data(), threads);
        if (a.back() != UINT64_MAX) throw std::runtime_error("packed A overrun " + shape);
        for (std::size_t i = 0; i < m; ++i) {
            if (meta[i].xmin != ref[i].xmin || meta[i].delta != ref[i].delta ||
                meta[i].s_tilde != ref[i].s_tilde)
                throw std::runtime_error("quantization metadata mismatch " + shape);
        }
        for (const auto& impl : kernels) {
            std::vector<std::uint32_t> out(m * n + 1, UINT32_MAX);
            impl.prefill16(a.data(), packed_b.data(), popcnt.data(), out.data(), m, n, k, threads);
            if (out.back() != UINT32_MAX) throw std::runtime_error("dot overrun " + shape);
            for (std::size_t d = 0; d < m * n; ++d) {
                if (out[d] != expected[d])
                    throw std::runtime_error(std::string(backend_name(impl.backend)) + " " + shape +
                        " dot " + std::to_string(d) + " got " + std::to_string(out[d]) +
                        " expected " + std::to_string(expected[d]));
            }
        }
    }
}

int main() {
    std::vector<KernelSet> kernels;
    for (auto backend : {ExecBackend::Scalar, ExecBackend::AVX2, ExecBackend::AVX512}) {
        if (!backend_available(backend)) continue;
#if defined(__x86_64__) || defined(__i386__)
        if (backend == ExecBackend::AVX512 && !__builtin_cpu_supports("avx512bw")) continue;
#endif
        const auto impl = select_backend(backend);
        if (!impl.prefill16 || impl.backend != backend)
            throw std::runtime_error(std::string("missing prefill kernel for ") + backend_name(backend));
        kernels.push_back(impl);
    }
    std::mt19937 rng(23);
    constexpr std::size_t widths[] = {64, 448, 512, 576, 768, 3072};
    for (std::size_t m = 1; m <= 32; ++m)
        check(m, m % 11 + 1, widths[m % 6], kernels, rng);
    check(32, 64, 768, kernels, rng);
    check(17, 35, 3072, kernels, rng);
    check(8, 7, 32768, kernels, rng);
    std::cout << "PASS: int64 prefill dots and metadata, 35 shapes, 1/2 threads";
    for (const auto& impl : kernels) std::cout << ' ' << backend_name(impl.backend);
    std::cout << '\n';
}
