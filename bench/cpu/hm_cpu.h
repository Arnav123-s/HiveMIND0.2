#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Packed B[n,k] has little-endian bit order within each byte, ceil(k/8)
// bytes per row. Ownership is copied; padding bits are ignored.
void* hm_create(const uint8_t* bits, size_t n, size_t k);
void hm_destroy(void* handle);
int hm_has_avx512(void);

// Contiguous x[m,k], y[m,n]; row-major float32, not aliased.
// backend=0 auto, 1 portable scalar, 2 AVX512F + VPOPCNTDQ required.
// threads >= 1. Returns 0, -1 invalid args, -2 unsupported backend,
// -3 nonfinite inputs, -4 allocation failure.
int hm_linear(void* handle, const float* x, float* y, size_t m,
              int threads, int backend);
// w1,w0 are contiguous n-element float32 arrays storing exactly the
// reference weights for a set and a clear bit. Affine combination in double.
int hm_linear_affine(void* handle, const float* x, float* y, size_t m,
                     int threads, int backend, const float* w1,
                     const float* w0);
#ifdef __cplusplus
}
#endif
