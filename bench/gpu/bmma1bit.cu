#include "bmma1bit.cuh"
#include <stdexcept>

namespace {
constexpr int Tile = 128;
constexpr int Stage = 4; // Four K=128 slices per shared-memory stage.
constexpr int WarpTile = 64;
constexpr int Threads = 128;

// Slice-major shared layout. For an eight-row ldmatrix transaction, the
// eight 16-byte vectors occupy distinct bank quartets. For the cooperative
// stores, each eight consecutive lanes covers two rows and four slices;
// XOR with 2*slice maps those eight vectors to distinct quartets too.
__host__ __device__ constexpr unsigned slot(unsigned row, unsigned slice) {
    return slice * Tile + (row ^ (2 * slice));
}

__device__ __forceinline__ void load4(const uint32_t* sm, unsigned row, unsigned slice,
                                     unsigned (&r)[4]) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned addr = static_cast<unsigned>(
        __cvta_generic_to_shared(sm + 4 * slot(row + lane, slice)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// Keep each two-register accumulator packed so zero initialization can use
// paired registers, rather than doubling the instruction footprint.
__device__ __forceinline__ void mma(unsigned a, unsigned b, unsigned long long& acc) {
    asm("{ .reg .b32 x, y; mov.b64 {x,y}, %0; "
        "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
        "{x,y}, {%1}, {%2}, {x,y}; mov.b64 %0, {x,y}; }"
        : "+l"(acc) : "r"(a), "r"(b));
}

__global__ __launch_bounds__(Threads, 2) void gemm(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b,
                     const int* __restrict__ rows, const int* __restrict__ cols,
                     int* __restrict__ c, int n, int k) {
    // Reuse the operand staging allocation for a compact, rolled epilogue.
    extern __shared__ __align__(16) uint32_t sm[];
    auto sa = reinterpret_cast<uint32_t (*)[Tile * Stage * 4]>(sm);
    auto sb = sa + 2;
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const unsigned mr = blockIdx.y * Tile, nc = blockIdx.x * Tile;
    const unsigned wr = (warp >> 1) * WarpTile, wc = (warp & 1) * WarpTile;
    unsigned long long acc[8][8] = {};
    const unsigned words = k / 32;
    // A dry first stage uses the same ingress path as later stages.
    // Each of four turns publishes one quarter of the next buffer.
    unsigned buffer = 1;
    #pragma unroll 1
    for (unsigned next = 0; next < words + Stage * 4; next += Stage * 4) {
        #pragma unroll 1
        for (unsigned s = 0; s < Stage; ++s) {
            // The alternate buffer is no longer live after the CTA barrier.
            if (next < words) {
                const unsigned row = (tid + s * Threads) / Stage;
                const unsigned slice = tid % Stage;
                const unsigned dst = slot(row, slice);
                uint4 av = {}, bv = {};
                if (next + 4 * slice < words) {
                    av = *reinterpret_cast<const uint4*>(a + (mr + row) * words + next + 4 * slice);
                    bv = *reinterpret_cast<const uint4*>(b + (nc + row) * words + next + 4 * slice);
                }
                reinterpret_cast<uint4*>(sa[buffer ^ 1])[dst] = av;
                reinterpret_cast<uint4*>(sb[buffer ^ 1])[dst] = bv;
            }
            if (next != 0) {
                unsigned ar[2][4], br[2][4];
                load4(sa[buffer], wr, s, ar[0]);
                load4(sa[buffer], wr + 32, s, ar[1]);
                load4(sb[buffer], wc, s, br[0]);
                load4(sb[buffer], wc + 32, s, br[1]);
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    #pragma unroll
                    for (unsigned j = 0; j < 8; ++j)
                        mma(ar[i/4][i%4], br[j/4][j%4], acc[i][j]);
                }
            }
        }
        if (next < words) {
            buffer ^= 1;
            __syncthreads();
        }
    }
    // All operand reads must finish before the shared storage is reused.
    __syncthreads();
    // Each 8x8 MMA tile occupies 64 contiguous words. Each lane stores
    // its two columns, then the CTA reads contiguous groups of four.
    // XOR the within-tile row by the tile column modulo four: the
    // epilogue reads eight adjacent vectors from distinct bank quartets.
    int* scratch = reinterpret_cast<int*>(sm);
    const unsigned tile0 = ((wr / 8) * (Tile / 8) + wc / 8) * 64;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned offset = tile0 + (i * (Tile / 8) + j) * 64 +
                ((lane * 2) ^ ((j & 3) * 8));
            *reinterpret_cast<unsigned long long*>(scratch + offset) = acc[i][j];
        }
    }
    __syncthreads();
    // Load aligned groups of four row counts and select the lane row;
    // four contiguous column counts accompany each vector output.
    // No row/column corrections occur inside the K loop.
    const unsigned col = (tid % 32) * 4;
    const int4 cb = *reinterpret_cast<const int4*>(cols + nc + col);
    #pragma unroll 1
    for (unsigned r = tid / 32; r < Tile; r += Threads / 32) {
        const int4 rv = *reinterpret_cast<const int4*>(rows + mr + (r & ~3u));
        const int ra = (tid & 64) ? ((tid & 32) ? rv.w : rv.z) : ((tid & 32) ? rv.y : rv.x);
        const unsigned offset = ((r / 8) * (Tile / 8) + col / 8) * 64 +
            (((r % 8) * 8 + col % 8) ^ (((col / 8) & 3) * 8));
        const int4 x = *reinterpret_cast<const int4*>(scratch + offset);
        *reinterpret_cast<int4*>(c + static_cast<size_t>(mr + r) * n + nc + col) =
            make_int4(static_cast<unsigned>(ra + cb.x - x.x) >> 1,
                      static_cast<unsigned>(ra + cb.y - x.y) >> 1,
                      static_cast<unsigned>(ra + cb.z - x.z) >> 1,
                      static_cast<unsigned>(ra + cb.w - x.w) >> 1);
    }
}
} // namespace

void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k) {
    constexpr int SharedBytes = Tile * Tile * sizeof(int);
    const cudaError_t status = cudaFuncSetAttribute(
        gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    gemm<<<dim3(n / Tile, m / Tile), Threads, SharedBytes>>>(a, b, rows, cols, c, n, k);
}
