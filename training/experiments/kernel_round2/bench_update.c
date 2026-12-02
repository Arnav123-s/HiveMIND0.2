static int round2_main(void) __attribute__((unused));
#define main round2_main
#include "bench.c"
#undef main
#include "update.c"

// Independent expected results at inclusive thresholds, saturating ends,
// wrong-direction evidence, and stochastic rounding boundaries.
static void edges(void) {
    int8_t e[16]={63,64,-63,-64,127,-127,127,-127,63,-63,0,0,0,0,0,0};
    int8_t want[16]={63,32,-63,-32,127,-127,32,-32,32,-32,1,0,-1,0,127,-127};
    float gt[16]={0,0,0,0,3,-3,3,-3,.5f,-.5f,.5f,.5f,-.5f,-.5f,300,-300};
    float un[16]={0,0,0,0,0,0,0,0,0,.75f,0,.5f,.5f,0,0,0};
    uint64_t word=(1u<<2)|(1u<<3)|(1u<<4)|(1u<<7)|(1u<<9)|(1u<<14);
    uint64_t expected=word^((1u<<1)|(1u<<3)|(1u<<6)|(1u<<7)|(1u<<8)|(1u<<9));
    Update p={1,1,64};
    // Scalar calculation is checked against literal expected state, not itself.
    uint64_t scalar=word;
    int8_t ref[16];memcpy(ref,e,sizeof e);
    for(int j=0;j<16;j++){
        int v=updated_counter(ref[j],gt[j],un[j],p);
        uint64_t bit=UINT64_C(1)<<j;
        if(!(scalar&bit)&&v>=p.tau){scalar^=bit;v=32;}
        else if((scalar&bit)&&v<=-p.tau){scalar^=bit;v=-32;}
        ref[j]=v;
    }
    if(scalar!=expected||memcmp(ref,want,sizeof ref)){fprintf(stderr,"edge reference mismatch\n");exit(2);}
#if X86
    if(bw()){
        // The SIMD apply stage is normally called from both benchmark paths.
        // Test loaded vote lanes via a full packed row.
        float votes[4*128]={0},uniform[4*128]={0};
        int8_t counters[4*128]={0};
        uint64_t packed[8]={word};
        memcpy(votes,gt,sizeof gt);memcpy(uniform,un,sizeof un);memcpy(counters,e,sizeof e);
        materialized_simd(votes,uniform,counters,packed,4,128,p);
        if(packed[0]!=expected||memcmp(counters,want,sizeof e)){fprintf(stderr,"edge SIMD mismatch\n");exit(2);}
    }
#endif
    puts("# exact,explicit_threshold_saturation_rounding_edges=16");
}
static void run_shape(int m,int n,int k) {
    size_t nk=(size_t)n*k,mk=(size_t)m*k,mn=(size_t)m*n,mp=(m+3)/4*4;
    int8_t *x=alloc(mk),*dy=alloc(mn),*scaled=alloc(mn),*panel=alloc(mp*k);
    uint8_t *u=alloc(mp*n),*b=alloc(nk),*bt=alloc(nk);
    int8_t *initial=alloc(nk),*er=alloc(nk),*ef=alloc(nk);
    uint64_t *bits=alloc(nk/8),*pr=alloc(nk/8),*pf=alloc(nk/8),*pt=alloc(nk/8);
    int32_t *c=alloc(k*4),*g=alloc(nk*4),*scratch=alloc(4*k*4),*f=alloc(mn*4),*d=alloc(mk*4),*dc=alloc(m*4);
    int *a=alloc(n*sizeof(int)),*beta=alloc(n*sizeof(int));
    float *fp=alloc(nk*4),*gt=alloc(nk*4),*uniform=alloc(nk*4);
    Stats *sr=alloc(n*sizeof(Stats)),*sf=alloc(n*sizeof(Stats));
    double *ar=alloc(n*sizeof(double)),*af=alloc(n*sizeof(double));
    Update p={.gamma=.95f,.eta=12,.tau=64};
    double prev[REPS],next[REPS],step0[REPS],step1[REPS],packtime[REPS];
    for(int trial=0;trial<REPS+2;trial++){
        p.eta=trial==0?12:trial==1?1.5f:trial==2?36:trial==3?0:12;
        p.tau=trial==3?1:trial==4?127:64;
        for(size_t z=0;z<mk;z++)x[z]=trial==3?0:(int)(rnd()%256)-128;
        for(size_t z=0;z<mn;z++)dy[z]=(int)(rnd()%128)-64;
        for(int i=0;i<n;i++){
            a[i]=1+rnd()%2;beta[i]=-(int)(rnd()%2);
            for(int j=0;j<k;j++){
                size_t z=(size_t)i*k+j;
                b[z]=rnd()%2;bt[(size_t)j*n+i]=b[z];
                initial[z]=(int)(rnd()%255)-127;
                uniform[z]=(rnd()>>8)*0x1p-24f;
            }
        }
        pack(b,bits,n,k);pack(bt,pt,k,n);
        // Warmup and correctness cases use varied parameters; timed cases use fixed default.
        memcpy(pr,bits,nk/8);memcpy(pf,bits,nk/8);memcpy(er,initial,nk);memcpy(ef,initial,nk);
        wg_pack(x,dy,panel,u,c,m,n,k);
        wg_tuned(panel,u,c,g,m,n,k);
        consume(g,b,a,fp,sr,ar,gt,n,k);
        update_reference(gt,uniform,er,pr,n,k,p);
        fused_update(panel,u,c,a,uniform,ef,pf,sf,af,scratch,m,n,k,p);
        if(memcmp(pr,pf,nk/8)||memcmp(er,ef,nk)||memcmp(sr,sf,n*sizeof(Stats))||memcmp(ar,af,n*sizeof(double))){
            fprintf(stderr,"mismatch M=%d N=%d trial=%d\n",m,n,trial);exit(2);
        }
        memcpy(pr,bits,nk/8);memcpy(er,initial,nk);
        update_separate(gt,uniform,er,pr,n,k,p);
        if(memcmp(pr,pf,nk/8)||memcmp(er,ef,nk)){fprintf(stderr,"separate SIMD mismatch\n");exit(2);}
        size_t flips=0;
        for(size_t z=0;z<nk/8/sizeof(uint64_t);z++)flips+=__builtin_popcountll(bits[z]^pf[z]);
        printf("# exact,M=%d,N=%d,K=%d,trial=%d,eta=%g,tau=%d,weights=%zu,counters=%zu,flips=%zu\n",m,n,k,trial,p.eta,p.tau,nk,nk,flips);
        if(trial==0||trial==3)continue;
        int sample=trial<3?trial-1:trial-2;
        // Restore identical start state, then time complete layer math and inclusive update.
        p=(Update){.95f,12,64};
        for(int order=0;order<2;order++){
            int fused=(trial+order)%2;
            int8_t *e=fused?ef:er;uint64_t *q=fused?pf:pr;
            memcpy(e,initial,nk);memcpy(q,bits,nk/8);
            double start=now();
            binary_vnni(x,q,f,m,n,k);row_correction(x,f,a,beta,m,n,k,1);
            dgrad_binary(dy,pt,a,beta,scaled,dc,d,m,n,k,1);
            double us=now();
            wg_pack(x,dy,panel,u,c,m,n,k);
            double pk=now()-us;
            if(fused)fused_update(panel,u,c,a,uniform,e,q,sf,af,scratch,m,n,k,p);
            else {wg_tuned(panel,u,c,g,m,n,k);consume(g,b,a,fp,sr,ar,gt,n,k);update_separate(gt,uniform,e,q,n,k,p);}
            double end=now();
            if(fused){next[sample]=end-us;step1[sample]=end-start;packtime[sample]=pk;}
            else {prev[sample]=end-us;step0[sample]=end-start;}
        }
        if(memcmp(pr,pf,nk/8)||memcmp(er,ef,nk)){fprintf(stderr,"timed mismatch\n");exit(2);}
    }
    double old=report("update_materialized",m,n,k,prev,0);
    double new=report("update_fused",m,n,k,next,old);
    double t0=report("step_materialized",m,n,k,step0,0);
    double t1=report("step_fused",m,n,k,step1,t0);
    report("pack_within_update",m,n,k,packtime,0);
    printf("# verdict,M=%d,N=%d,K=%d,update_speedup=%.6f,old_share=%.6f,new_share=%.6f,step_speedup=%.6f\n",m,n,k,old/new,old/t0,new/t1,t0/t1);
    free(x);free(dy);free(scaled);free(panel);free(u);free(b);free(bt);free(initial);free(er);free(ef);free(bits);free(pr);free(pf);free(pt);free(c);free(g);free(scratch);free(f);free(d);free(dc);free(a);free(beta);free(fp);free(gt);free(uniform);free(sr);free(sf);free(ar);free(af);
}
int main(void){
    printf("# avx512bw=%d vnni=%d repeats=%d seed=%u\n",!!bw(),!!vnni(),REPS,state);
    puts("M,N,K,kernel,rep1_s,rep2_s,rep3_s,rep4_s,rep5_s,median_s,GOPS,ratio");
    edges();
    for(int n=768;n<=3072;n*=4)for(int m=1;m<=4096;m=(m==1?512:m*8))run_shape(m,n,768);
    return 0;
}
