#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <inttypes.h>
#include "kernels.c"

enum { REPS=5 };
static uint32_t state=123456789;
static uint32_t rnd(void){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
static void *alloc(size_t n){void*p=malloc(n);if(!p){perror("malloc");exit(1);}return p;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static double report(const char*name,int m,int n,int k,double *t,double base){
    printf("%d,%d,%d,%s",m,n,k,name);
    for(int r=0;r<REPS;r++)printf(",%.9f",t[r]);
    qsort(t,REPS,sizeof(*t),cmp);
    double med=t[REPS/2];
    printf(",%.9f,%.6f,%.6f\n",med,2.0*m*n*k/med/1e9,base?base/med:1.0);
    fflush(stdout);return med;
}
#define BENCH(VAR,NAME,BASE,CODE) do { CODE; double times[REPS]; \
    for(int rep=0;rep<REPS;rep++){double start=now();CODE;times[rep]=now()-start;} \
    VAR=report(NAME,m,n,k,times,BASE); } while(0)

static void row_correction(const int8_t*x,int32_t*y,const int*a,const int*b,int m,int n,int k,int packed){
    for(int i=0;i<m;i++){
        int s=0;for(int j=0;j<k;j++)s+=x[(size_t)i*k+j];
        for(int j=0;j<n;j++) {
            size_t off=(size_t)i*n+j;
            y[off]=packed?a[j]*y[off]+b[j]*s:y[off]-s;
        }
    }
}
static void dgrad_binary(const int8_t*dy,const uint64_t*p,const int*a,const int*b,
                         int8_t*scaled,int32_t*cor,int32_t*out,int m,int n,int k,int use_vnni){
    for(int i=0;i<m;i++){
        int s=0;for(int j=0;j<n;j++){int v=dy[(size_t)i*n+j];scaled[(size_t)i*n+j]=a[j]*v;s+=b[j]*v;}
        cor[i]=s;
    }
    if(use_vnni)binary_vnni(scaled,p,out,m,k,n);else binary(scaled,p,out,m,k,n);
    for(int i=0;i<m;i++)for(int j=0;j<k;j++)out[(size_t)i*k+j]+=cor[i];
}
static void dgrad_dense(const int8_t*dy,const uint8_t*w,int32_t*out,int m,int n,int k){
    dense(dy,w,out,m,k,n);
    for(int i=0;i<m;i++){
        int s=0;for(int j=0;j<n;j++)s+=dy[(size_t)i*n+j];
        for(int j=0;j<k;j++)out[(size_t)i*k+j]-=s;
    }
}
static void check(const char*name,const int32_t*y,const int32_t*ref,size_t count,int m,int n,int k){
    int64_t mx=0;for(size_t i=0;i<count;i++){int64_t e=llabs((int64_t)y[i]-ref[i]);if(e>mx)mx=e;}
    printf("# correctness,%d,%d,%d,%s,max_abs_error=%" PRId64 "\n",m,n,k,name,mx);
    if(mx)exit(2);
}
static void proxy_pack(const int8_t*x,const int8_t*dy,uint8_t*xt,int8_t*dt,int32_t*pc,int m,int n,int k){
    int mp=(m+3)/4*4;
    for(int j=0;j<k;j++)for(int t=0;t<mp;t++)xt[(size_t)j*mp+t]=t<m?(uint8_t)(x[(size_t)t*k+j]+128):128;
    for(int i=0;i<n;i++){
        pc[i]=0;for(int t=0;t<mp;t++){int v=t<m?dy[(size_t)t*n+i]:0;dt[(size_t)i*mp+t]=v;pc[i]+=128*v;}
    }
}
static void proxy(const int8_t*dt,const uint8_t*xt,const int32_t*c,int32_t*g,int m,int n,int k){
    dense(dt,xt,g,n,k,(m+3)/4*4);
    for(int i=0;i<n;i++)for(int j=0;j<k;j++)g[(size_t)i*k+j]-=c[i];
}
static void consume(const int32_t*g,const uint8_t*b,const int*a,float*fp,Stats*s,double*ag,float*gt,int n,int k){
    for(int i=0;i<n;i++)for(int j=0;j<k;j++)fp[(size_t)i*k+j]=(float)g[(size_t)i*k+j];
    for(int i=0;i<n;i++){
        s[i]=(Stats){0}; // exact sums for this integer proxy; FP32 gradient materialized.
        for(int j=0;j<k;j++){int64_t v=(int64_t)fp[(size_t)i*k+j];s[i].beta+=v;s[i].dot+=v*b[(size_t)i*k+j];s[i].sq+=v*v;}
        ag[i]=(double)s[i].dot*a[i];double rms=sqrt((double)s[i].sq/k);
        for(int j=0;j<k;j++)gt[(size_t)i*k+j]=vote(fp[(size_t)i*k+j],rms);
    }
}
static void shape(int m,int n,int k){
    size_t nk=(size_t)n*k,mk=(size_t)m*k,mn=(size_t)m*n;
    uint8_t *b=alloc(nk),*bt=alloc(nk),*w=alloc(nk),*wt=alloc(nk);
    int8_t *x=alloc(mk),*dy=alloc(mn),*scaled=alloc(mn);
    int *a=alloc(n*sizeof(int)),*beta=alloc(n*sizeof(int));
    int32_t *cor=alloc(m*sizeof(int32_t)),*f=alloc(mn*4),*d=alloc(mk*4),*ref=alloc((mn>mk?mn:mk)*4);
    uint64_t *p=alloc(nk/8),*pt=alloc(nk/8);
    for(int i=0;i<n;i++){a[i]=1+rnd()%2;beta[i]=-(int)(rnd()%2);}
    for(size_t i=0;i<mk;i++)x[i]=(int)(rnd()%256)-128;
    for(size_t i=0;i<mn;i++)dy[i]=(int)(rnd()%128)-64; // alpha*dy fits INT8
    for(int i=0;i<n;i++)for(int j=0;j<k;j++){
        size_t z=(size_t)i*k+j,t=(size_t)j*n+i;
        b[z]=rnd()%2;bt[t]=b[z];w[z]=a[i]*b[z]+beta[i]+1;wt[t]=w[z];
    }
    pack(b,p,n,k);pack(bt,pt,k,n);
    double base,unused;
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        int64_t z=0;for(int q=0;q<k;q++)z+=(int64_t)x[(size_t)i*k+q]*(a[j]*b[(size_t)j*k+q]+beta[j]);
        ref[(size_t)i*n+j]=(int32_t)z;
    }
    BENCH(base,"forward_int8",0,{dense(x,w,f,m,n,k);row_correction(x,f,a,beta,m,n,k,0);});
    check("forward_int8",f,ref,mn,m,n,k);
    BENCH(unused,"forward_binary",base,{binary(x,p,f,m,n,k);row_correction(x,f,a,beta,m,n,k,1);});
    check("forward_binary",f,ref,mn,m,n,k);
    BENCH(unused,"forward_binary_vnni",base,{binary_vnni(x,p,f,m,n,k);row_correction(x,f,a,beta,m,n,k,1);});
    check("forward_binary_vnni",f,ref,mn,m,n,k);
    for(int i=0;i<m;i++)for(int j=0;j<k;j++){
        int64_t z=0;for(int q=0;q<n;q++)z+=(int64_t)dy[(size_t)i*n+q]*(a[q]*bt[(size_t)j*n+q]+beta[q]);
        ref[(size_t)i*k+j]=(int32_t)z;
    }
    BENCH(base,"dgrad_int8",0,{dgrad_dense(dy,wt,d,m,n,k);});
    check("dgrad_int8",d,ref,mk,m,n,k);
    BENCH(unused,"dgrad_binary",base,{dgrad_binary(dy,pt,a,beta,scaled,cor,d,m,n,k,0);});
    check("dgrad_binary",d,ref,mk,m,n,k);
    BENCH(unused,"dgrad_binary_vnni",base,{dgrad_binary(dy,pt,a,beta,scaled,cor,d,m,n,k,1);});
    check("dgrad_binary_vnni",d,ref,mk,m,n,k);
    free(ref);free(f);free(d);free(cor);free(scaled);free(pt);free(p);free(wt);free(w);free(bt);free(beta);

    int mp=(m+3)/4*4;
    int8_t *panel=alloc((size_t)mp*k),*dt=alloc((size_t)mp*n);
    uint8_t *xt=alloc((size_t)mp*k);
    uint8_t *u=alloc((size_t)mp*n);
    int32_t *c=alloc(k*4),*g=alloc(nk*4),*pc=alloc(n*4),*gr=alloc(nk*4),*scratch=alloc(4*k*4);
    float *fp=alloc(nk*4),*gt=alloc(nk*4),*gtref=alloc(nk*4);
    Stats *s=alloc(n*sizeof(Stats)),*sr=alloc(n*sizeof(Stats));
    double *ag=alloc(n*sizeof(double)),*ar=alloc(n*sizeof(double));
    // Time activation repacking explicitly (not included in prepacked GEMM ratios).
    double ptimes[REPS],ttimes[REPS];
    proxy_pack(x,dy,xt,dt,pc,m,n,k);wg_pack(x,dy,panel,u,c,m,n,k);
    for(int rep=0;rep<REPS;rep++){
        double start=now();proxy_pack(x,dy,xt,dt,pc,m,n,k);ptimes[rep]=now()-start;
        start=now();wg_pack(x,dy,panel,u,c,m,n,k);ttimes[rep]=now()-start;
    }
    printf("# pack,%d,%d,%d,proxy_s",m,n,k);
    for(int rep=0;rep<REPS;rep++)printf(",%.9f",ptimes[rep]);
    printf(",tuned_s");
    for(int rep=0;rep<REPS;rep++)printf(",%.9f",ttimes[rep]);
    qsort(ptimes,REPS,sizeof(double),cmp);qsort(ttimes,REPS,sizeof(double),cmp);
    printf(",proxy_median_s=%.9f,tuned_median_s=%.9f\n",ptimes[REPS/2],ttimes[REPS/2]);
    // Independent signed transposes for the scalar int64 reference.
    int8_t *rx=alloc(mk),*ry=alloc(mn);
    for(int t=0;t<m;t++){
        for(int j=0;j<k;j++)rx[(size_t)j*m+t]=x[(size_t)t*k+j];
        for(int i=0;i<n;i++)ry[(size_t)i*m+t]=dy[(size_t)t*n+i];
    }
    for(int i=0;i<n;i++)for(int j=0;j<k;j++){
        int64_t z=0;for(int t=0;t<m;t++)z+=(int64_t)ry[(size_t)i*m+t]*rx[(size_t)j*m+t];
        gr[(size_t)i*k+j]=(int32_t)z;
    }
    free(rx);free(ry);
    BENCH(base,"wgrad_proxy",0,{proxy(dt,xt,pc,g,m,n,k);});
    check("wgrad_proxy",g,gr,nk,m,n,k);
    BENCH(unused,"wgrad_tuned",base,{wg_tuned(panel,u,c,g,m,n,k);});
    check("wgrad_tuned",g,gr,nk,m,n,k);
    double full,proxyfull;
    BENCH(proxyfull,"wgrad_proxy_consumer",base,{proxy(dt,xt,pc,g,m,n,k);consume(g,b,a,fp,s,ag,gt,n,k);});
    BENCH(full,"wgrad_tuned_consumer",base,{wg_tuned(panel,u,c,g,m,n,k);consume(g,b,a,fp,s,ag,gt,n,k);});
    consume(gr,b,a,fp,sr,ar,gtref,n,k);
    for(int i=0;i<n;i++)if(s[i].beta!=sr[i].beta||s[i].dot!=sr[i].dot||s[i].sq!=sr[i].sq||ag[i]!=ar[i])exit(2);
    for(size_t i=0;i<nk;i++)if(gt[i]!=gtref[i])exit(2);
    BENCH(unused,"wgrad_fused",base,{wg_fused(panel,u,c,b,a,s,ag,gt,scratch,m,n,k);});
    double mx=0;int changed=0;
    for(int i=0;i<n;i++){
        if(s[i].beta!=sr[i].beta||s[i].dot!=sr[i].dot||s[i].sq!=sr[i].sq||ag[i]!=ar[i]){fprintf(stderr,"row stats mismatch\n");exit(2);}
    }
    for(size_t i=0;i<nk;i++){double e=fabs(gt[i]-gtref[i]);if(e>mx)mx=e;if(gt[i]!=gtref[i])changed++;}
    printf("# fused,%d,%d,%d,stats_exact=1,vote_max_abs_error=%.9g,vote_changed=%d,vs_tuned_consumer=%.6f,vs_proxy_consumer=%.6f,fp32_traffic_avoided_bytes=%zu,scratch_bytes=%d\n",m,n,k,mx,changed,full/unused,proxyfull/unused,12*nk,4*k*4);
    if(mx)exit(2);
    free(ar);free(ag);free(sr);free(s);free(gtref);free(gt);free(fp);free(scratch);free(gr);free(pc);free(g);free(c);free(u);free(xt);free(dt);free(panel);free(a);free(b);free(x);free(dy);
}
int main(void){
    printf("# avx512bw=%d vnni=%d repeats=%d seed=%u\n",!!bw(),!!vnni(),REPS,state);
    puts("M,N,K,kernel,rep1_s,rep2_s,rep3_s,rep4_s,rep5_s,median_s,GOPS,ratio_vs_proxy");
    for(int n=768;n<=3072;n*=4)for(int m=1;m<=4096;m=(m==1?512:m*8))shape(m,n,768);
    return 0;
}
