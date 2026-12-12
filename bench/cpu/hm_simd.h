#pragma once
#include <stddef.h>
#include <stdint.h>

// Internal kernels. The calling translation unit checks ISA availability.
int64_t hm_simd_xnor(const uint64_t* a, const uint64_t* b, size_t blocks);
#if defined(__arm__) || defined(__aarch64__)
void hm_neon_row(const uint8_t* bits, const float* a, const float* b, float* out, int k);
#endif
