#pragma once
#include <stdint.h>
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

// Little endian. Borrow inputs for this call only. The owner authenticates
// the spans before opening. Errors are thread-local until the next call.
const char* hmb_open_v1(HmbHandle**, const HmbSpans*, const HmbRequest*, HmbPlan*);
const char* hmb_forward_v1(HmbHandle*, const uint8_t*, uint64_t, float*);
void hmb_close_v1(HmbHandle*);
#ifdef __cplusplus
}
#endif
