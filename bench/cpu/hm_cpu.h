#pragma once
#include "hm_api.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Packed B[n,k] has little-endian bit order within each byte, ceil(k/8)
// bytes per row. Ownership is copied; padding bits are ignored.
HM_API void* hm_create(const uint8_t* bits, size_t n, size_t k);
HM_API void hm_destroy(void* handle);
enum hm_backend {
    HM_AUTO = 0, HM_SCALAR = 1, HM_AVX512 = 2, HM_AVX2 = 3, HM_NEON = 4
};
// Concrete backend ID, -1 for an invalid ID or -2 for an unavailable ISA.
// HM_CPU_DISABLE=avx512,avx2,neon can only remove features. Auto prefers
// AVX512F + VPOPCNTDQ, then AVX2 or NEON, then portable scalar.
HM_API int hm_resolve_backend(int backend);
HM_API int hm_has_avx512(void);

// Contiguous x[m,k], y[m,n]; row-major float32, not aliased.
// backend is an hm_backend ID.
// threads >= 1. Returns 0, -1 invalid args, -2 unsupported backend,
// -3 nonfinite inputs, -4 allocation failure.
HM_API int hm_linear(void* handle, const float* x, float* y, size_t m,
              int threads, int backend);
// w1,w0 are contiguous n-element float32 arrays storing exactly the
// reference weights for a set and a clear bit. Affine combination in double.
HM_API int hm_linear_affine(void* handle, const float* x, float* y, size_t m,
                     int threads, int backend, const float* w1,
                     const float* w0);
#ifdef __cplusplus
}
#endif
