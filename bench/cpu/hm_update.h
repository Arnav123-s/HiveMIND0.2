#pragma once
#include "hm_api.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Update-only FP32 kernels. All buffers are contiguous, disjoint and CPU-owned.
// bits is one byte per bit. Materialize alpha * bits + beta or gradient * bits.
HM_API int hm_install_rows(const uint8_t* bits, const float* alpha, const float* beta,
                    float* out, int rows, int cols, int threads, int backend);
HM_API int hm_mask_gradient(const uint8_t* bits, const float* gradient, float* out,
                     int rows, int cols, int threads, int backend);

// S-W18. Advance a checked copy of the Torch CPU RNG state by count FP32 draws.
HM_API int hm_uniform_tile(uint8_t* state, int bytes, float* out, int count);

// AVX-512. In-place int8 evidence, tau=64, reset=32. Returns flips
// or a negative error. gamma includes leak compensation and eta the governor.
HM_API int hm_vote_rows(uint8_t* bits, int8_t* evidence, const float* vote,
                 const float* rms, const float* random, int n, int k,
                 int threads, float gamma, float eta, float scale);

// Eight frozen windows. Raw MSB-first checkpoint rows, positive FP32 alpha.
HM_API int hm_prefix_mm(const float* x, const uint8_t* raw, const float* alpha, const float* beta,
                 float* y, int n, int k, int threads);

// Fixed P3b shapes only. Input [m,k], weights [n/48,k,48], output [m,n].
// The caller checks the BLAS reduction order before opting in.
HM_API int hm_update_mm(const float* x, const float* w, float* y,
                 int m, int n, int k, int threads);
#ifdef __cplusplus
}
#endif
