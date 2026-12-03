#include "bmma1bit.cuh"

namespace {
constexpr int Tile = 128;
constexpr int Stage = 4; // Four K=128 slices per shared-memory stage.

__device__ __forceinline__ void load4(const uint32_t* sm, int row, int slice,
                                     unsigned (&r)[4]) {
    // ldmatrix.x4 supplies four 8x8 matrices of 16-bit elements.
    // Each row is 128 bits; each lane receives one 32-bit word per matrix.
    const int lane = threadIdx.x & 31;
    const int rr = row + (lane >> 3) * 8 + (lane & 7);
    const unsigned addr = static_cast<unsigned>(
        __cvta_generic_to_shared(sm + rr * Stage * 4 + 4 * (slice ^ (rr & 3))));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma(unsigned a, unsigned b, int& x, int& y) {
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}

__global__ void gemm(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b,
                     const int* __restrict__ rows, const int* __restrict__ cols,
                     int* __restrict__ c, int n, int k) {
    __shared__ __align__(16) uint32_t sa[Tile * Stage * 4], sb[Tile * Stage * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int mr = blockIdx.y * Tile, nc = blockIdx.x * Tile;
    const int wr = (warp >> 2) * 64, wc = (warp & 3) * 32;
    int acc[8][4][2] = {};
    const int words = k / 32;
    for (int base = 0; base < words; base += Stage * 4) {
        // One aligned vector per row/slice, XOR-swizzled at 16-byte granularity.
        for (int i = tid; i < Tile * Stage; i += blockDim.x) {
            const int row = i / Stage, slice = i % Stage;
            const int off = base + 4 * slice;
            uint4 av = {}, bv = {};
            if (off < words) {
                av = *reinterpret_cast<const uint4*>(a + (mr + row) * words + off);
                bv = *reinterpret_cast<const uint4*>(b + (nc + row) * words + off);
            }
            const int dst = row * Stage + (slice ^ (row & 3));
            reinterpret_cast<uint4*>(sa)[dst] = av;
            reinterpret_cast<uint4*>(sb)[dst] = bv;
        }
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < Stage; ++s) {
            unsigned ar[8], br[4], lo[4], hi[4];
            load4(sa, wr, s, lo);
            load4(sa, wr + 32, s, hi);
            load4(sb, wc, s, br);
            #pragma unroll
            for (int i = 0; i < 4; ++i) { ar[i] = lo[i]; ar[i+4] = hi[i]; }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma(ar[i], br[j], acc[i][j][0], acc[i][j][1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = mr + wr + i * 8 + lane / 4;
        const int ra = rows[r];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = nc + wc + j * 8 + (lane % 4) * 2;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int numerator = ra + cols[col + e] - acc[i][j][e];
                // An impossible numerator becomes a visible correctness failure.
                c[static_cast<size_t>(r) * n + col + e] =
                    (numerator < 0 || (numerator & 1)) ? -1 : numerator / 2;
            }
        }
    }
}
} // namespace

void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k) {
    gemm<<<dim3(n / Tile, m / Tile), 256>>>(a, b, rows, cols, c, n, k);
}
