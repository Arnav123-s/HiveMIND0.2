#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// A: M x (K/32), B: N x (K/32) (packed columns of logical B).
// M,N multiples of 128; K multiple of 128. C: M x N row-major.
// Configure once before launching, outside the timed region.
cudaError_t configure_bmma();
void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k);

// Packed C: M x (N/32), bit col%32 is (AND dot >= thresh).
void launch_bmma_packed(const uint32_t* a, const uint32_t* b, const int* rows,
                        const int* cols, uint32_t* c, int m, int n, int k, int thresh);

// Instrumented round-8 packed path; clocks contains two uint64 values per CTA.
void launch_bmma_clock_probe(const uint32_t* a, const uint32_t* b, const int* rows,
    const int* cols, uint32_t* c, int m, int n, int k, int thresh, unsigned long long* clocks);
