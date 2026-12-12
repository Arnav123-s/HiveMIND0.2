#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

constexpr std::size_t MR = 4, NR = 5, KB = 512;
using Words = std::vector<std::uint64_t>;

struct TokenQuantMeta {
    float xmin;
    float delta;
    float s_tilde;
};

// Original PR #36 packing and single-thread auto-dispatched {0,1} binary GEMM entry points.
// A is M x K; B is stored transposed (N contiguous rows of K).
// Both contain only 0 or 1. Pack zero-padded tiles and K tails.
Words pack(const std::vector<std::uint8_t>& src, std::size_t rows,
           std::size_t k, std::size_t tile);
void gemm(const Words& a, const Words& b, std::uint32_t* c,
          std::size_t m, std::size_t n, std::size_t k);

// Runtime ISA check for AVX-512F + AVX-512 VPOPCNTDQ.
bool cpu_has_avx512_vpopcntdq();

// Multi-threaded AVX-512 VPOPCNTDQ {0,1} binary GEMM built on PR #36's tile4x5.
void gemm_avx512(const std::uint64_t* a, const std::uint64_t* b,
                 std::uint32_t* c, std::size_t m, std::size_t n,
                 std::size_t k, int num_threads);

// Portable 64-bit scalar fallback {0,1} binary GEMM (no AVX-512 / SIMD registers)
// reading the exact same packed MR=4, NR=5, KB=512 Words layout.
void gemm_scalar(const std::uint64_t* a, const std::uint64_t* b,
                 std::uint32_t* c, std::size_t m, std::size_t n,
                 std::size_t k, int num_threads);

// Quantize M x K FP32 activations into `bitplanes` (1..24) unsigned binary bit-planes
// packed directly into PR #36's MR=4, KB=512 layout of shape (M * bitplanes) x K.
void pack_activations_avx512(const float* x, std::size_t m, std::size_t k,
                             int bitplanes, std::uint64_t* packed_a,
                             TokenQuantMeta* meta, int num_threads);

void pack_activations_scalar(const float* x, std::size_t m, std::size_t k,
                             int bitplanes, std::uint64_t* packed_a,
                             TokenQuantMeta* meta, int num_threads);

void gemm_avx2(const std::uint64_t* a, const std::uint64_t* b,
               std::uint32_t* c, std::size_t m, std::size_t n,
               std::size_t k, int num_threads);
void gemm_neon(const std::uint64_t* a, const std::uint64_t* b,
               std::uint32_t* c, std::size_t m, std::size_t n,
               std::size_t k, int num_threads);
void pack_activations_avx2(const float* x, std::size_t m, std::size_t k,
                           int bitplanes, std::uint64_t* packed_a,
                           TokenQuantMeta* meta, int num_threads);

enum class ExecBackend { Auto = 0, Scalar = 1, AVX512 = 2, AVX2 = 3, NEON = 4 };

// Specialized weighted XNOR reduction for 16 planes. Packing returns an
// empty vector for unsupported shapes, which use the regular bit-plane GEMM.
// xnor16 requires n % 32 == 0, k % 64 == 0, 0 < k <= 4096, and writes
// m * n weighted uint32 dots, unlike GEMM's (m * 16) * n binary dots.
constexpr std::size_t XNOR16_ROWS = 32, XNOR16_MAX_K = 4096;
void xnor16_avx2(const std::uint64_t* a, const std::uint8_t* weights,
                 const std::uint32_t* row_popcnt, std::uint32_t* out,
                 std::size_t m, std::size_t n, std::size_t k, int threads);
std::vector<std::uint8_t> pack_xnor16_weights(const Words& b, std::size_t n, std::size_t k);

using Prefill16 = void(const std::uint64_t* a, const std::uint64_t* packed_b,
                       const std::uint32_t* row_popcnt, std::uint32_t* out,
                       std::size_t m, std::size_t n, std::size_t k, int threads);
Prefill16 prefill16_scalar, prefill16_avx2, prefill16_avx512;

struct KernelSet {
    ExecBackend backend;
    decltype(&pack_activations_scalar) pack;
    decltype(&gemm_scalar) gemm;
    decltype(&xnor16_avx2) xnor16 = nullptr;
    Prefill16* prefill16 = nullptr;
};

bool backend_available(ExecBackend backend);
const char* backend_name(ExecBackend backend);
// Resolve once at runtime. An unavailable explicit choice is an error.
KernelSet select_backend(ExecBackend backend);

// Decode weight layout [n / LUT_ROWS][k / 32][LUT_ROWS], low bit first.
// Requires n divisible by LUT_ROWS, k divisible by 64 and max_q*k <= UINT32_MAX.
constexpr std::size_t LUT_ROWS = 128;
TokenQuantMeta subset_sum_avx512(const float* x, const std::uint32_t* weights,
                                 std::size_t k, std::size_t n, int bitplanes,
                                 std::uint32_t* tables, std::uint32_t* sums, int threads);

// 16-plane prefill only. Four centered int16 activations per word, no
// padding. Read the existing NR x KB weights and emit a single raw dot per
// token/output. K is a positive multiple of 64, at most 32768.
void pack_prefill16(const float* x, std::size_t m, std::size_t k, std::uint64_t* a,
                    TokenQuantMeta* meta, int threads);
