#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Update-only FP32 kernels. All buffers are contiguous, disjoint and CPU-owned.
// bits is one byte per bit. Materialize alpha * bits + beta or gradient * bits.
int hm_install_rows(const uint8_t* bits, const float* alpha, const float* beta,
                    float* out, int rows, int cols, int threads, int backend);
int hm_mask_gradient(const uint8_t* bits, const float* gradient, float* out,
                     int rows, int cols, int threads, int backend);

// Fixed P3b shapes only. Input [m,k], weights [n/48,k,48], output [m,n].
// The caller checks the BLAS reduction order before opting in.
int hm_update_mm(const float* x, const float* w, float* y,
                     int m, int n, int k, int threads);
#ifdef __cplusplus
}
#endif
