#include "bmma1bit.cuh"

namespace {
constexpr int Tile = 128, Stage = 4, Threads = 128, GroupN = 8;
constexpr unsigned OperandBytes = Tile * Stage * 16;
constexpr unsigned BufferBytes = 2 * OperandBytes;

__device__ __forceinline__ uint4 fetch(const uint32_t* p, bool valid) {
    uint4 v;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %5, 0; "
                 "mov.u32 %0, 0; mov.u32 %1, 0; mov.u32 %2, 0; mov.u32 %3, 0; "
                 "@p ld.global.v4.u32 {%0,%1,%2,%3}, [%4]; }"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "r"(static_cast<unsigned>(valid)) : "memory");
    return v;
}
template<unsigned Offset>
__device__ __forceinline__ void publish(unsigned addr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0+%1], {%2,%3,%4,%5};"
                 :: "r"(addr), "n"(Offset), "r"(v.x), "r"(v.y),
                    "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void load4(unsigned addr, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma(unsigned a, unsigned b, int& x, int& y) {
    asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}
__device__ __forceinline__ void compute(unsigned ar, unsigned br, int (&acc)[8][8][2]) {
    unsigned a[8], b[8];
    load4(ar, a); load4(ar + 2048, a+4);
    load4(br, b); load4(br + 2048, b+4);
    #pragma unroll
    for (int i=0; i<8; ++i) {
        #pragma unroll
        for (int t=0; t<8; ++t) {
            const int j = (i & 1) ? 7-t : t;
            mma(a[i], b[j], acc[i][j][0], acc[i][j][1]);
        }
    }
}

template<bool Packed>
__global__ __launch_bounds__(128, 2) void gemm(const uint32_t* __restrict__ a,
                     const uint32_t* __restrict__ b, const int* __restrict__ rows,
                     const int* __restrict__ cols, void* __restrict__ output, int m, int n, int k, int thresh) {
    // Use relative offsets for XOR slice/buffer steps.
    // Shared offsets below are relative to this symbol, not absolute pointers.
    __shared__ __align__(16) unsigned char storage[2 * BufferBytes];
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(storage));
    const unsigned tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const unsigned mt=m/Tile, nt=n/Tile;
    const unsigned linear=blockIdx.x;
    const unsigned group=linear/(GroupN*mt), first=group*GroupN;
    const unsigned width=min(static_cast<unsigned>(GroupN), nt-first);
    const unsigned within=linear%(GroupN*mt);
    const unsigned mr=(within/width)*Tile, nc=(first+within%width)*Tile;
    const unsigned wr=(warp>>1)*64, wc=(warp&1)*64;
    const unsigned words=k/32, slice=tid&3, row=tid>>2;
    const unsigned dst=16*(row*Stage+(slice^((row>>1)&3)));
    const uint32_t* ap=a+static_cast<size_t>(mr+row)*words+4*slice;
    const uint32_t* bp=b+static_cast<size_t>(nc+row)*words+4*slice;
    const size_t stride=32ull*words;
    int acc[8][8][2]={};

    // Warmup: populate stage zero, including zero fill for a short K.
    {
        const bool valid=4*slice<words;
        publish<0>(sm+dst,fetch(ap,valid));
        publish<2048>(sm+dst,fetch(ap+stride,valid));
        publish<4096>(sm+dst,fetch(ap+2*stride,valid));
        publish<6144>(sm+dst,fetch(ap+3*stride,valid));
        publish<OperandBytes>(sm+dst,fetch(bp,valid));
        publish<OperandBytes+2048>(sm+dst,fetch(bp+stride,valid));
        publish<OperandBytes+4096>(sm+dst,fetch(bp+2*stride,valid));
        publish<OperandBytes+6144>(sm+dst,fetch(bp+3*stride,valid));
    }
    if constexpr (!Packed) __syncthreads();
    unsigned buffer=0;
    #pragma unroll 1
    for (unsigned base=0; base<words; base+=16) {
        const unsigned next=base+16;
        const bool valid=next+4*slice<words;
        // All eight aligned ingress vectors are issued before tensor work.
        const uint4 a0=fetch(ap+next,valid), b0=fetch(bp+next,valid);
        const uint4 a1=fetch(ap+next+stride,valid), b1=fetch(bp+next+stride,valid);
        const uint4 a2=fetch(ap+next+2*stride,valid), b2=fetch(bp+next+2*stride,valid);
        const uint4 a3=fetch(ap+next+3*stride,valid), b3=fetch(bp+next+3*stride,valid);
        if constexpr (Packed) {
            // Prefetch before waiting for the previous stage to become visible.
            // The barrier also protects reuse of the alternate buffer.
            const unsigned dest=sm+(buffer^BufferBytes)+dst;
            __syncthreads();
            if (next<words) {
                publish<0>(dest,a0); publish<OperandBytes>(dest,b0);
                publish<2048>(dest,a1); publish<OperandBytes+2048>(dest,b1);
                publish<4096>(dest,a2); publish<OperandBytes+4096>(dest,b2);
                publish<6144>(dest,a3); publish<OperandBytes+6144>(dest,b3);
            }
        }
        // Row-major 16-byte chunks: chunk c maps to c XOR ((row>>1)&3).
        // Warp row bases are multiples of 64; the swizzle depends only on lane.
        const unsigned chunk=16*((lane>>1)&3);
        unsigned ar=buffer+64*(wr+lane)+chunk, br=buffer+OperandBytes+64*(wc+lane)+chunk;
        compute(sm+ar,sm+br,acc);
        ar^=0x10; br^=0x10;
        compute(sm+ar,sm+br,acc);
        ar^=0x30; br^=0x30;
        compute(sm+ar,sm+br,acc);
        ar^=0x10; br^=0x10;
        unsigned fa[8], fb[8];
        load4(sm+ar, fa); load4(sm+ar+2048, fa+4);
        load4(sm+br, fb); load4(sm+br+2048, fb+4);
        #pragma unroll
        for (int i=0; i<4; ++i) {
            #pragma unroll
            for (int t=0; t<8; ++t) {
                const int j=(i&1)?7-t:t;
                mma(fa[i],fb[j],acc[i][j][0],acc[i][j][1]);
            }
        }
        const unsigned dest=sm+(buffer^BufferBytes)+dst;
        if (!Packed && next<words) {
            publish<0>(dest,a0); publish<OperandBytes>(dest,b0);
            publish<2048>(dest,a1); publish<OperandBytes+2048>(dest,b1);
            publish<4096>(dest,a2); publish<OperandBytes+4096>(dest,b2);
            publish<6144>(dest,a3); publish<OperandBytes+6144>(dest,b3);
        }
        #pragma unroll
        for (int i=4; i<8; ++i) {
            #pragma unroll
            for (int t=0; t<8; ++t) {
                const int j=(i&1)?7-t:t;
                mma(fa[i],fb[j],acc[i][j][0],acc[i][j][1]);
            }
        }
        buffer^=BufferBytes;
        if (!Packed && next<words) __syncthreads();
    }
    const unsigned r0=mr+wr+lane/4, c0=nc+wc+2*(lane&3);
    int2 cb[8];
    #pragma unroll
    for (int j=0;j<8;++j)
        cb[j]=*reinterpret_cast<const int2*>(cols+c0+8*j);
    if constexpr (Packed) {
        // The final K iteration has no barrier. All warps must finish
        // reading operands before reusing the first 2 KiB of storage.
        __syncthreads();
        auto* packed = reinterpret_cast<uint32_t*>(storage);
        const unsigned q=lane&3;
        #pragma unroll
        for (int i=0;i<8;++i) {
            const int ra=rows[r0+8*i];
            uint32_t bits[2]={};
            #pragma unroll
            for (int j=0;j<8;++j) {
                const int x=(ra+cb[j].x-acc[i][j][0])>>1;
                const int y=(ra+cb[j].y-acc[i][j][1])>>1;
                const unsigned pair=unsigned(x>=thresh)|(unsigned(y>=thresh)<<1);
                bits[j/4] |= pair << (8*(j%4)+2*q);
            }
            // Each quad owns one row of a 64-column warp tile.
            // Two butterfly rounds combine four disjoint bit fields.
            #pragma unroll
            for (int h=0;h<2;++h) {
                bits[h] |= __shfl_xor_sync(0xffffffffu,bits[h],1);
                bits[h] |= __shfl_xor_sync(0xffffffffu,bits[h],2);
            }
            if (q==0) {
                const unsigned slot=4*(wr+lane/4+8*i)+wc/32;
                packed[slot]=bits[0];
                packed[slot+1]=bits[1];
            }
        }
        __syncthreads();
        // One thread per output row, four contiguous words per thread.
        const uint4 v=reinterpret_cast<const uint4*>(packed)[tid];
        auto* out=static_cast<uint32_t*>(output)+static_cast<size_t>(mr+tid)*(n/32)+nc/32;
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(out), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    } else {
        #pragma unroll
        for (int i=0;i<8;++i) {
            const int ra=rows[r0+8*i];
            #pragma unroll
            for (int j=0;j<8;++j) {
                const unsigned x=static_cast<unsigned>(ra+cb[j].x-acc[i][j][0])>>1;
                const unsigned y=static_cast<unsigned>(ra+cb[j].y-acc[i][j][1])>>1;
                int* out=static_cast<int*>(output)+static_cast<size_t>(r0+8*i)*n+c0+8*j;
                asm volatile("st.global.cs.v2.s32 [%0], {%1,%2};"
                             :: "l"(out), "r"(x), "r"(y) : "memory");
            }
        }
    }
}
} // namespace

cudaError_t configure_bmma() {
    cudaError_t status = cudaFuncSetAttribute(gemm<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (status != cudaSuccess) return status;
    return cudaFuncSetAttribute(gemm<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
}

void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k) {
    gemm<false><<<(m/Tile)*(n/Tile), Threads>>>(a,b,rows,cols,c,m,n,k,0);
}

void launch_bmma_packed(const uint32_t* a, const uint32_t* b, const int* rows,
                        const int* cols, uint32_t* c, int m, int n, int k, int thresh) {
    gemm<true><<<(m/Tile)*(n/Tile), Threads>>>(a,b,rows,cols,c,m,n,k,thresh);
}
