#pragma once
#include <stddef.h>
#include <stdint.h>

// Native MSVC can emit explicit intrinsics in baseline translation units.
// Prevent cross-ISA inlining into callers, including scalar fallbacks.
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define HM_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#define HM_TARGET(features) __declspec(noinline)
#else
#define HM_TARGET(features) __attribute__((target(features)))
#endif
#else
#define HM_X86 0
#endif

// Internal kernels. The calling translation unit checks ISA availability.
int64_t hm_simd_xnor(const uint64_t* a, const uint64_t* b, size_t blocks);
#if defined(__arm__) || defined(__aarch64__)
void hm_neon_row(const uint8_t* bits, const float* a, const float* b, float* out, int k);
#endif
