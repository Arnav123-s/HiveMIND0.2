// Exact measurement-only accelerator for the round-11 frozen allocator.
// No floating point, model changes, beam or pruning. GMP integers implement
// the same recurrence and shortest contained dyadic cell as round10/11_codec.
#include <gmpxx.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct Interval {
    mpz_class low{0}, span{1}, den{1};
    void reset() { low=0; span=1; den=1; }
    void append(unsigned bit, unsigned zero, unsigned one) {
        const unsigned total=zero+one;
        mpz_mul_ui(low.get_mpz_t(), low.get_mpz_t(), total);
        if(bit) mpz_addmul_ui(low.get_mpz_t(), span.get_mpz_t(), zero);
        mpz_mul_ui(span.get_mpz_t(), span.get_mpz_t(), bit ? one : zero);
        mpz_mul_ui(den.get_mpz_t(), den.get_mpz_t(), total);
    }
};

std::string shortest(const Interval &iv) {
    mpz_class tmp=iv.den-1, high=iv.low+iv.span, scaled_low, scaled_high, k, end;
    // mpz_sizeinbase(0,2)==1, whereas Python 0.bit_length()==0.
    long bits_den=tmp==0 ? 0 : mpz_sizeinbase(tmp.get_mpz_t(),2);
    long bits_span=mpz_sizeinbase(iv.span.get_mpz_t(),2);
    unsigned width=std::max(0L,bits_den-bits_span);
    mpz_mul_2exp(scaled_low.get_mpz_t(),iv.low.get_mpz_t(),width);
    mpz_mul_2exp(scaled_high.get_mpz_t(),high.get_mpz_t(),width);
    for(;;++width) {
        mpz_cdiv_q(k.get_mpz_t(),scaled_low.get_mpz_t(),iv.den.get_mpz_t());
        end=(k+1)*iv.den;
        if(end<=scaled_high){
            if(!width) return "";
            auto raw=k.get_str(2);
            return std::string(width-raw.size(),'0')+raw;
        }
        mpz_mul_2exp(scaled_low.get_mpz_t(),scaled_low.get_mpz_t(),1);
        mpz_mul_2exp(scaled_high.get_mpz_t(),scaled_high.get_mpz_t(),1);
    }
}

void compose(const Interval &boundary,const Interval &interior,Interval &out) {
    out.low=boundary.low*interior.den+boundary.span*interior.low;
    out.span=boundary.span*interior.span;
    out.den=boundary.den*interior.den;
}
void choose(std::string &best, std::string candidate) {
    if(candidate.size()<best.size() || (candidate.size()==best.size() && candidate<best))
        best.swap(candidate);
}
}

extern "C" {
int price_history_rows(const unsigned short *histories, int nhistory, int columns,
                       const unsigned char *symbols, int nsymbols,
                       const unsigned char *boundary, int nboundary,
                       const char *chain_low, const char *chain_high, const char *chain_den,
                       int persistent, char *output, int stride) {
    Interval interior, chain, joint, bw;
    if(chain.low.set_str(chain_low,10)!=0 || chain.span.set_str(chain_high,10)!=0 ||
       chain.den.set_str(chain_den,10)!=0) return 1;
    chain.span-=chain.low;
    bool nonzero=false;
    std::string literal;
    for(int i=0;i<nboundary;++i){ nonzero|=boundary[i]!=0; literal+=char('0'+boundary[i]); }
    const std::string raw_prefix=std::string("0000111")+(nonzero ? "10"+literal : "0");
    std::array<unsigned,48> weights{};
    for(int h=0;h<nhistory;++h){
        for(int w=0;w<48;++w) weights[w]=histories[h*columns+w];
        interior.reset();
        for(int i=0;i<nsymbols;++i){
            unsigned pos=symbols[i]; // packed 2*context + bit
            unsigned pair=pos&~1U;
            interior.append(pos&1U,weights[pair],weights[pair+1]);
            weights[pos]+=2;
        }
        auto best=raw_prefix+shortest(interior);
        compose(chain,interior,joint);
        choose(best,"000011111"+shortest(joint));
        if(persistent && nonzero) {
            bw.reset();
            bw.append(boundary[0],1,1);
            unsigned bweights[2]={histories[h*columns+48],histories[h*columns+49]};
            for(int i=1;i<nboundary;++i) {
                unsigned b=boundary[i];
                bw.append(b,bweights[0],bweights[1]); bweights[b]+=2;
            }
            compose(bw,interior,joint);
            choose(best,"011000000"+shortest(joint));
        }
        char *dest=output+h*stride;
        // Matches original frame-range filtering exactly.
        if(best.size()>=3 && best.size()<=258 && best.size()<(unsigned)stride) {
            std::memcpy(dest,best.data(),best.size()); dest[best.size()]='\0';
        } else dest[0]='\0';
    }
    return 0;
}
}

// Unchanged DP, supporting the exact synthetic S1 alphabet parity/jagged.
// All codes are the same fixed-width menu indices as Python, up to 128 bits.
namespace {
using Code=unsigned __int128;
constexpr int INF=1000000000;
struct Cell { Code code; int cost; };
void update(Cell &dst,int cost,Code code) {
    if(cost<dst.cost || (cost==dst.cost && code<dst.code)) dst={code,cost};
}
}

extern "C" int fixed_dp(int nslots, int width, int max_loss,
                        const int *opts_offset, const int *opts,
                        const int *count_offset,const int *count_bits,const int *row_lengths,
                        int *result_cost,uint64_t *result_low,uint64_t *result_high){
    if(nslots*width>128 || max_loss<0) return 1;
    const int n=max_loss+1;
    std::vector<Cell> stat(n,Cell{0,INF}), dp(n,Cell{0,INF});
    stat[0]=dp[0]={0,0};
    int histories=1;
    for(int slot=0;slot<nslots;++slot) {
        const unsigned shift=width*(nslots-1-slot);
        const int first=opts_offset[slot], last=opts_offset[slot+1];
        if(count_offset[slot]<0){
            std::vector<Cell> nxt(n,Cell{0,INF});
            for(int loss=0;loss<n;++loss){
                if(stat[loss].cost==INF) continue;
                for(int p=first;p<last;++p){
                    const int *opt=opts+3*p; int target=loss+opt[0];
                    if(target>=n) continue;
                    update(nxt[target],stat[loss].cost+opt[1], stat[loss].code|(Code(opt[2])<<shift));
                }
            }
            stat.swap(nxt);
            continue;
        }
        std::vector<Cell> nxt(2*histories*n,Cell{0,INF});
        const Code count_code=Code(row_lengths[slot])<<shift;
        for(int h=0;h<histories;++h){
            const int count_price=count_bits[count_offset[slot]+h];
            for(int loss=0;loss<n;++loss) {
                const Cell &prior=dp[h*n+loss];
                if(prior.cost==INF) continue;
                for(int p=first;p<last;++p) {
                    const int *opt=opts+3*p; int target=loss+opt[0];
                    if(target>=n) continue;
                    update(nxt[h*n+target],prior.cost+opt[1],prior.code|(Code(opt[2])<<shift));
                }
                if(count_price>=0) nxt[(h+histories)*n+loss]={prior.code|count_code,prior.cost+count_price};
            }
        }
        histories*=2; dp.swap(nxt);
    }
    std::vector<Cell> jagged(n,Cell{0,INF}), result(n,Cell{0,INF});
    for(int h=0;h<histories;++h)
        for(int loss=0;loss<n;++loss)
            if(dp[h*n+loss].cost!=INF) update(jagged[loss],dp[h*n+loss].cost,dp[h*n+loss].code);
    for(int a=0;a<n;++a)
        if(stat[a].cost!=INF)
            for(int b=0;a+b<n;++b)
                if(jagged[b].cost!=INF) update(result[a+b],stat[a].cost+jagged[b].cost,stat[a].code|jagged[b].code);
    for(int i=0;i<n;++i){
        result_cost[i]=result[i].cost==INF ? -1 : result[i].cost;
        result_low[i]=uint64_t(result[i].code); result_high[i]=uint64_t(result[i].code>>64);
    }
    return 0;
}

// CPython fast-call shim for the unchanged round-9 hybrid price. It leaves
// the bounded deterministic search entirely in Python and speeds only its
// innermost exact integer cardinality/Rice cost calculation.
#include <Python.h>
namespace {
std::array<int,257> entropy256;
std::array<int,226> entropy225;
int entropy(int n,int k) {
    mpz_class v;
    mpz_bin_uiui(v.get_mpz_t(),n,k);
    v-=1;
    return v==0 ? 0 : mpz_sizeinbase(v.get_mpz_t(),2);
}
int length(unsigned v) { return v ? 32-__builtin_clz(v) : 0; }
PyObject *hybrid_fast(PyObject *, PyObject *const *args, Py_ssize_t nargs) {
    if(nargs!=4) { PyErr_SetString(PyExc_TypeError,"expected b,d,count,size"); return nullptr; }
    if(PyLong_AsLong(args[3])!=16) {
        PyErr_SetString(PyExc_ValueError,"native hybrid price supports only side 16"); return nullptr;
    }
    const long flips=PyLong_AsLong(args[2]);
    if(flips<0 || flips>256) {
        PyErr_SetString(PyExc_ValueError,"invalid flip count"); return nullptr;
    }
    const int truth=PyObject_IsTrue(args[0]);
    if(truth<0) return nullptr;
    uint64_t limbs[4]={};
#if PY_VERSION_HEX >= 0x030D0000
    if(_PyLong_AsByteArray(reinterpret_cast<PyLongObject*>(args[1]),reinterpret_cast<unsigned char*>(limbs),sizeof(limbs),1,0,1)<0)
#else
    if(_PyLong_AsByteArray(reinterpret_cast<PyLongObject*>(args[1]),reinterpret_cast<unsigned char*>(limbs),sizeof(limbs),1,0)<0)
#endif
        return nullptr;
    int out=2+2*length(flips+1)-1+entropy256[flips];
    int n=0,end=0;
    if(!PyErr_Occurred()) {
        for(int i=0;i<4;++i) {
            n+=__builtin_popcountll(limbs[i]);
            if(limbs[i]) end=64*i+64-__builtin_clzll(limbs[i]);
        }
    } else return nullptr;
    if(!n) return PyLong_FromLong(out+33);
    if(n>225 || end>225) {
        PyErr_SetString(PyExc_ValueError,"defect mask outside side-16 lattice"); return nullptr;
    }
    const int e=8+entropy225[n];
    int lb=INT32_MAX;
    for(int k=0;k<8;++k) lb=std::min(lb,k*n+std::max(n,(end+(1<<k)-1)>>k));
    int position;
    if(e<=3+lb) position=e+1;
    else {
        int best=end;
        int sums[8]={}; int last=-1;
        for(int i=0;i<4;++i) {
            auto w=limbs[i];
            while(w){
                int p=i*64+__builtin_ctzll(w); w&=w-1;
                int gap=p-last-1; last=p;
                for(int k=1;k<8;++k) sums[k]+=gap>>k;
            }
        }
        for(int k=1;k<8;++k){
            int fixed=n*(k+1);
            if(fixed>=best) break;
            best=std::min(best,fixed+sums[k]);
        }
        position=1+std::min(e,3+best);
    }
    return PyLong_FromLong(out+3+31*truth+position);
}
PyMethodDef methods[]={
    {"hybrid_bits",reinterpret_cast<PyCFunction>(hybrid_fast),METH_FASTCALL,nullptr},
    {nullptr,nullptr,0,nullptr},
};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_r11native",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__r11native(){
    for(int i=0;i<=256;++i) entropy256[i]=entropy(256,i);
    for(int i=0;i<=225;++i) entropy225[i]=entropy(225,i);
    return PyModule_Create(&module);
}
