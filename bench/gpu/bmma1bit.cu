#include "bmma1bit.cuh"

namespace {
constexpr int Tile = 128;
constexpr int Stage = 4; // Four K=128 slices per shared-memory stage.
constexpr int Threads = 512;

// Slice-major shared layout. For an eight-row ldmatrix transaction, the
// eight 16-byte vectors occupy distinct bank quartets. For the cooperative
// stores, each eight consecutive lanes covers two rows and four slices;
// XOR with 2*slice maps those eight vectors to distinct quartets too.
__host__ __device__ constexpr int slot(int row, int slice) {
    return slice * Tile + (row ^ (2 * slice));
}

__device__ __forceinline__ void load4(const uint32_t* sm, int row, int slice,
                                     unsigned (&r)[4]) {
    const int lane = threadIdx.x & 31;
    const unsigned addr = static_cast<unsigned>(
        __cvta_generic_to_shared(sm + 4 * slot(row + lane, slice)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma(unsigned a, unsigned b, int& x, int& y) {
    asm("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
        "{%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}

// Round 2 diagnosis (sm_75, CUDA 13.0.88 ptxas, no GPU profiling):
// Original 64x32 warp tile: 64 accumulators + 12 operand registers/lane;
// ptxas allocated 104 registers, zero spills. With 65536 registers and
// 32 warps/SM, two 256-thread CTAs fit (16 warps, 50% occupancy).
// New 32x32 tile: 32 accumulators + 8 operands; ptxas allocated 64 registers,
// zero spills. Two 512-thread CTAs fit with the 32 KiB double buffer
// (32 warps, 100% theoretical occupancy at the 64 KiB shared carveout).
// Per CTA / K=512 stage: 1024 BMMA warp instructions, 16 KiB global ingress,
// 16 KiB shared writes; ldmatrix logical reads increase 48 -> 64 KiB as
// warp tiles shrink, but old addresses had a two-way bank conflict (four
// bank quartets for eight rows). New layout uses all eight quartets.
// Per warp / K=128: 32 -> 16 independent BMMA instructions and 3 -> 2
// ldmatrix.x4 instructions. Double buffering cuts barriers from 16 to 8
// at K=4096, and schedules next-stage global loads ahead of current BMMA.
// Actual tensor issue utilization and stall reasons need GPU profiling.
// Counts are precomputed on the host; no in-kernel popcounts. Old epilogue
// performed sign/parity checks and signed division for each of 16384 outputs
// per CTA; exact recovery needs only addition, subtraction, and a shift.
// Paired int2 stores halve warp store instructions (512 -> 256 per CTA).
// The independent AND reference still checks every output.
// At 4096^3, dense C alone is 64 MiB: ~210 us at nominal 320 GB/s T4 DRAM
// bandwidth if written to DRAM, versus ~229 us total for the 300 T-bMAC/s
// gate. Output bandwidth is a major constraint, not a measured stall.
template<bool Fixed>
__global__ __launch_bounds__(Threads, 2) void gemm(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b,
                     const int* __restrict__ rows, const int* __restrict__ cols,
                     int* __restrict__ c, int n, int k) {
    __shared__ __align__(16) uint32_t sa[2][Tile * Stage * 4], sb[2][Tile * Stage * 4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int mr = blockIdx.y * Tile, nc = blockIdx.x * Tile;
    const int wr = (warp >> 2) * 32, wc = (warp & 3) * 32;
    int acc[4][4][2] = {};
    const int words = Fixed ? 128 : k / 32;
    const int row = tid / Stage, slice = tid % Stage;
    const int dst = slot(row, slice);
    const uint32_t* ap = a + (mr + row) * words;
    const uint32_t* bp = b + (nc + row) * words;
    uint4 av = {}, bv = {};
    if (4 * slice < words) {
        av = *reinterpret_cast<const uint4*>(ap + 4 * slice);
        bv = *reinterpret_cast<const uint4*>(bp + 4 * slice);
    }
    reinterpret_cast<uint4*>(sa[0])[dst] = av;
    reinterpret_cast<uint4*>(sb[0])[dst] = bv;
    __syncthreads();
    int buffer = 0;
    // Specialize the eight full stages to eliminate loop/address overhead
    // and expose independent future-stage loads to the instruction scheduler.
    #pragma unroll (Fixed ? 8 : 1)
    for (int base = 0; base < words; base += Stage * 4) {
        // Fetch the next stage while the current shared tile is still live.
        // Tail lanes contribute zero; alternating buffers need only one CTA
        // barrier between consecutive stages.
        const int next = base + Stage * 4;
        if constexpr (Fixed) {
            // All stages are full. Express next-buffer stores before using
            // the current stage. With full unrolling, the compiler can hoist
            // global loads across the independent tensor work.
            if (next < words) {
                ap += Stage * 4;
                bp += Stage * 4;
                reinterpret_cast<uint4*>(sa[buffer ^ 1])[dst] =
                    *reinterpret_cast<const uint4*>(ap + 4 * slice);
                reinterpret_cast<uint4*>(sb[buffer ^ 1])[dst] =
                    *reinterpret_cast<const uint4*>(bp + 4 * slice);
            }
        } else {
            av = {}; bv = {};
            if (next + 4 * slice < words) {
                av = *reinterpret_cast<const uint4*>(ap + next + 4 * slice);
                bv = *reinterpret_cast<const uint4*>(bp + next + 4 * slice);
            }
        }
        #pragma unroll
        for (int s = 0; s < Stage; ++s) {
            unsigned ar[4], br[4];
            load4(sa[buffer], wr, s, ar);
            load4(sb[buffer], wc, s, br);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma(ar[i], br[j], acc[i][j][0], acc[i][j][1]);
            }
        }
        if (next < words) {
            buffer ^= 1;
            if constexpr (!Fixed) {
                reinterpret_cast<uint4*>(sa[buffer])[dst] = av;
                reinterpret_cast<uint4*>(sb[buffer])[dst] = bv;
            }
            __syncthreads();
        }
    }
    const int r0 = mr + wr + lane / 4;
    const int c0 = nc + wc + (lane % 4) * 2;
    int2 cb[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        cb[j] = *reinterpret_cast<const int2*>(cols + c0 + j * 8);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + i * 8;
        const int ra = rows[r];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int x = ra + cb[j].x - acc[i][j][0];
            const int y = ra + cb[j].y - acc[i][j][1];
            // XOR identity guarantees x and y are nonnegative and even.
            *reinterpret_cast<int2*>(c + static_cast<size_t>(r) * n + c0 + j * 8) =
                make_int2(static_cast<unsigned>(x) >> 1, static_cast<unsigned>(y) >> 1);
        }
    }
}
} // namespace

void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k) {
    if (k == 4096)
        gemm<true><<<dim3(n / Tile, m / Tile), Threads>>>(a, b, rows, cols, c, n, k);
    else
        gemm<false><<<dim3(n / Tile, m / Tile), Threads>>>(a, b, rows, cols, c, n, k);
}
