#include "kernel.h"
#include "msvc_cpu.h"
#include <stdexcept>
#include <string>
#if (defined(__arm__) || defined(__aarch64__)) && defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif

// Keep detection and all callers at the compiler's baseline ISA. GCC and
// Clang's x86 probes include the OS support for saving vector state.
bool cpu_has_avx512_vpopcntdq() {
#if defined(HM_SCALAR_ONLY)
    return false;
#elif defined(_MSC_VER) && defined(_M_X64)
    return hm_msvc::avx512_available();
#elif defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vpopcntdq");
#else
    return false;
#endif
}

bool backend_available(ExecBackend backend) {
    switch (backend) {
    case ExecBackend::Auto:
    case ExecBackend::Scalar: return true;
    case ExecBackend::AVX512: return cpu_has_avx512_vpopcntdq();
#if defined(HM_SCALAR_ONLY)
    // Portable build omits all vector objects.
#elif defined(_MSC_VER) && defined(_M_X64)
    case ExecBackend::AVX2: return hm_msvc::avx2_available();
#elif defined(__x86_64__) || defined(__i386__)
    case ExecBackend::AVX2: return __builtin_cpu_supports("avx2");
#elif defined(__aarch64__) && defined(__linux__)
    case ExecBackend::NEON: return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#elif defined(__aarch64__)
    case ExecBackend::NEON: return true;  // Baseline on Apple Silicon
#elif defined(__arm__) && defined(__linux__)
    case ExecBackend::NEON: return (getauxval(AT_HWCAP) & HWCAP_NEON) != 0;
#elif defined(__ARM_NEON)
    case ExecBackend::NEON: return true;
#endif
    default: return false;
    }
}

const char* backend_name(ExecBackend backend) {
    switch (backend) {
    case ExecBackend::Auto: return "auto";
    case ExecBackend::AVX512: return "avx512_vpopcntdq";
    case ExecBackend::AVX2: return "avx2";
    case ExecBackend::NEON: return "neon";
    case ExecBackend::Scalar: return "scalar_fallback";
    }
    return "unknown";
}

KernelSet select_backend(ExecBackend backend) {
    if (backend == ExecBackend::Auto) {
        for (auto candidate : {ExecBackend::AVX512, ExecBackend::AVX2,
                               ExecBackend::NEON, ExecBackend::Scalar}) {
            if (backend_available(candidate)) return select_backend(candidate);
        }
    }
    if (!backend_available(backend))
        throw std::runtime_error(std::string("Requested CPU backend unavailable: ") + backend_name(backend));
    switch (backend) {
#if defined(HM_SCALAR_ONLY)
    // Portable build omits all vector objects.
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
    case ExecBackend::AVX512: return {backend, pack_activations_avx512, gemm_avx512};
    case ExecBackend::AVX2: return {backend, pack_activations_avx2, gemm_avx2, xnor16_avx2};
#elif defined(__aarch64__) || defined(__arm__)
    case ExecBackend::NEON: return {backend, pack_activations_scalar, gemm_neon};
#endif
    default: return {ExecBackend::Scalar, pack_activations_scalar, gemm_scalar};
    }
}

void gemm(const Words& a, const Words& b, std::uint32_t* c,
          std::size_t m, std::size_t n, std::size_t k) {
    static const auto kernels = select_backend(ExecBackend::Auto);
    kernels.gemm(a.data(), b.data(), c, m, n, k, 1);
}

std::vector<std::uint8_t> pack_xnor16_weights(const Words& b, std::size_t n, std::size_t k) {
    if (n % XNOR16_ROWS || k % 64 || k > XNOR16_MAX_K) return {};
    const auto blocks = (k + KB - 1) / KB;
    std::vector<std::uint8_t> packed(n * (k / 8));
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < k; col += 64) {
            const auto index = ((row / NR) * blocks + col / KB) * NR * 8 + (row % NR) * 8 + col % KB / 64;
            const auto word = b[index];
            const auto panel = (row / XNOR16_ROWS) * (k / 8) + col / 8;
            for (int byte = 0; byte < 8; ++byte)
                packed[(panel + byte) * XNOR16_ROWS + row % XNOR16_ROWS] = word >> (8 * byte);
        }
    }
    return packed;
}

#if defined(HM_SCALAR_ONLY) || (!defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64))
// Non-x86 builds omit the AVX-512 translation unit entirely.
TokenQuantMeta subset_sum_avx512(const float*, const std::uint32_t*, std::size_t,
                                 std::size_t, int, std::uint32_t*, std::uint32_t*, int) {
    throw std::logic_error("AVX-512 subset sums unavailable");
}
#endif
