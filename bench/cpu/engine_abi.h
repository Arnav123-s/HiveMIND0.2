#pragma once
#include <stdint.h>

#if defined(_WIN32) && defined(HMB_BUILD)
#define HMB_API __declspec(dllexport)
#elif defined(_WIN32)
#define HMB_API __declspec(dllimport)
#else
#define HMB_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HmbHandle HmbHandle;
typedef struct {
    const uint8_t* packed;
    uint64_t packed_size;
    const char* scales;
    uint64_t scales_size;
    const char* shared;
    uint64_t shared_size;
} HmbSpans;

#define HMB_FIELDS uint32_t struct_size, version, prefill_threads, prefill_backend, \
                   decode_threads, decode_backend, training_threads, training_backend; \
                   uint64_t cap_bytes
typedef struct { HMB_FIELDS; } HmbRequest;
typedef struct { HMB_FIELDS; double tune_seconds; } HmbPlan;
#undef HMB_FIELDS

// Backend IDs: 0 auto, 1 scalar, 2 AVX-512, 3 AVX2, 4 NEON.
// Zero workers request automatic selection. Training remains unresolved
// until the owner attaches a trainer. Output is count x 256 contiguous FP32.
// Little endian. Borrow inputs for this call only. The owner authenticates
// the spans before opening. Errors are thread-local until the next call.
HMB_API const char* hmb_open_v1(HmbHandle**, const HmbSpans*, const HmbRequest*, HmbPlan*);
HMB_API const char* hmb_forward_v1(HmbHandle*, const uint8_t*, uint64_t, float*);
HMB_API void hmb_close_v1(HmbHandle*);
#ifdef __cplusplus
}
#endif
