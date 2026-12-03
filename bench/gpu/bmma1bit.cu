#include "bmma1bit.cuh"

namespace {
constexpr int Tile = 128, Stage = 4, Threads = 128, GroupM = 8;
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
    load4(ar, a); load4(ar + 512, a+4);
    load4(br, b); load4(br + 512, b+4);
    #pragma unroll
    for (int i=0; i<8; ++i) {
        #pragma unroll
        for (int t=0; t<8; ++t) {
            const int j = (i & 1) ? 7-t : t;
            mma(a[i], b[j], acc[i][j][0], acc[i][j][1]);
        }
    }
}

__global__ __launch_bounds__(Threads) void gemm(const uint32_t* __restrict__ a,
                     const uint32_t* __restrict__ b, const int* __restrict__ rows,
                     const int* __restrict__ cols, int* __restrict__ c, int m, int n, int k) {
    // Use relative offsets for XOR slice/buffer steps.
    // Shared offsets below are relative to this symbol, not absolute pointers.
    __shared__ __align__(16) unsigned char storage[2 * BufferBytes];
    const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(storage));
    const unsigned tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    const unsigned mt=m/Tile, nt=n/Tile;
    const unsigned linear=blockIdx.x;
    const unsigned group=linear/(GroupM*nt), first=group*GroupM;
    const unsigned height=min(static_cast<unsigned>(GroupM), mt-first);
    const unsigned within=linear%(GroupM*nt);
    const unsigned mr=(first+within%height)*Tile, nc=(within/height)*Tile;
    const unsigned wr=(warp>>1)*64, wc=(warp&1)*64;
    const unsigned words=k/32, slice=tid&3, row=tid>>2;
    const unsigned dst=16*(slice*Tile+(row^(2*slice)));
    const uint32_t* ap=a+static_cast<size_t>(mr+row)*words+4*slice;
    const uint32_t* bp=b+static_cast<size_t>(nc+row)*words+4*slice;
    const size_t stride=32ull*words;
    int acc[8][8][2]={};

    // Warmup: populate stage zero, including zero fill for a short K.
    {
        const bool valid=4*slice<words;
        publish<0>(sm+dst,fetch(ap,valid));
        publish<512>(sm+dst,fetch(ap+stride,valid));
        publish<1024>(sm+dst,fetch(ap+2*stride,valid));
        publish<1536>(sm+dst,fetch(ap+3*stride,valid));
        publish<OperandBytes>(sm+dst,fetch(bp,valid));
        publish<OperandBytes+512>(sm+dst,fetch(bp+stride,valid));
        publish<OperandBytes+1024>(sm+dst,fetch(bp+2*stride,valid));
        publish<OperandBytes+1536>(sm+dst,fetch(bp+3*stride,valid));
    }
    __syncthreads();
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
        // Slice-major layout: each slice advances by 2048 bytes and
        // XORs row bits 1:2. Relative byte steps are 0x820, 0x1860, 0x820.
        unsigned ar=buffer+16*(wr+lane), br=buffer+OperandBytes+16*(wc+lane);
        compute(sm+ar,sm+br,acc);
        ar^=0x820; br^=0x820;
        compute(sm+ar,sm+br,acc);
        ar^=0x1860; br^=0x1860;
        compute(sm+ar,sm+br,acc);
        ar^=0x820; br^=0x820;
        unsigned fa[8], fb[8];
        load4(sm+ar, fa); load4(sm+ar+512, fa+4);
        load4(sm+br, fb); load4(sm+br+512, fb+4);
        #pragma unroll
        for (int i=0; i<4; ++i) {
            #pragma unroll
            for (int t=0; t<8; ++t) {
                const int j=(i&1)?7-t:t;
                mma(fa[i],fb[j],acc[i][j][0],acc[i][j][1]);
            }
        }
        const unsigned dest=sm+(buffer^BufferBytes)+dst;
        if (next<words) {
            publish<0>(dest,a0); publish<OperandBytes>(dest,b0);
            publish<512>(dest,a1); publish<OperandBytes+512>(dest,b1);
            publish<1024>(dest,a2); publish<OperandBytes+1024>(dest,b2);
            publish<1536>(dest,a3); publish<OperandBytes+1536>(dest,b3);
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
        if (next<words) __syncthreads();
    }
    const unsigned r0=mr+wr+lane/4, c0=nc+wc+2*(lane&3);
    int2 cb[8];
    #pragma unroll
    for (int j=0;j<8;++j)
        cb[j]=*reinterpret_cast<const int2*>(cols+c0+8*j);
    #pragma unroll
    for (int i=0;i<8;++i) {
        const int ra=rows[r0+8*i];
        #pragma unroll
        for (int j=0;j<8;++j) {
            const unsigned x=static_cast<unsigned>(ra+cb[j].x-acc[i][j][0])>>1;
            const unsigned y=static_cast<unsigned>(ra+cb[j].y-acc[i][j][1])>>1;
            int* out=c+static_cast<size_t>(r0+8*i)*n+c0+8*j;
            asm volatile("st.global.v2.u32 [%0], {%1,%2};"
                         :: "l"(out), "r"(x), "r"(y) : "memory");
        }
    }
}
} // namespace

void launch_bmma(const uint32_t* a, const uint32_t* b, const int* rows,
                 const int* cols, int* c, int m, int n, int k) {
    gemm<<<(m/Tile)*(n/Tile), Threads>>>(a,b,rows,cols,c,m,n,k);
}
