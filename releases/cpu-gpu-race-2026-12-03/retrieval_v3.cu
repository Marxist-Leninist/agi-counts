#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#define ck(x) do{cudaError_t e=(x); if(e!=cudaSuccess) return (int)e;}while(0)
struct State { unsigned char *p; int *hist,*found,*out,*pinned; int capacity,n; cudaStream_t s; };
__global__ void append_k(unsigned char*p,int n,unsigned char b) {p[n]=b;}
__global__ void hits(const unsigned char*p,int n,int*hist,int*found) {
 int j=blockIdx.x*blockDim.x+threadIdx.x; if(j>=n-9)return;
 const unsigned char *q=p+n-9;
 if(p[j]!=q[0] || p[j+8]!=q[8])return;
 #pragma unroll
 for(int k=1;k<8;k++)if(p[j+k]!=q[k])return;
 int l=9;
 while(l<32 && j>=l-8 && p[j-(l-8)]==p[n-l-1])++l;
 atomicAdd(hist+l*256+p[j+9],1);
 atomicMax(found,l);
}
__global__ void finish(const int*hist,const int*found,int*out) {
 int b=threadIdx.x;int l=*found;out[b]=l?hist[l*256+b]:0;if(b==0)out[256]=l;
}
extern "C" int init(State**out,int cap) {
 State *h=(State*)calloc(1,sizeof(State));if(!h)return -1;h->capacity=cap;
 ck(cudaStreamCreateWithFlags(&h->s,cudaStreamNonBlocking));ck(cudaMalloc(&h->p,cap));ck(cudaMalloc(&h->hist,33*256*sizeof(int)));ck(cudaMalloc(&h->found,sizeof(int)));ck(cudaMalloc(&h->out,257*sizeof(int)));ck(cudaMallocHost(&h->pinned,257*sizeof(int)));*out=h;return 0;
}
extern "C" int prefix(State*h,const void*p,int n) {
 if(n<0||n>h->capacity)return -1;h->n=n;
 if(n)ck(cudaMemcpyAsync(h->p,p,n,cudaMemcpyHostToDevice,h->s));ck(cudaStreamSynchronize(h->s));return 0;
}
extern "C" int append(State*h,int b) {
 if(h->n>=h->capacity||b<0||b>=256)return -1;
 append_k<<<1,1,0,h->s>>>(h->p,h->n++,(unsigned char)b);ck(cudaPeekAtLastError());return 0;
}
extern "C" int query(State*h,int*out) {
 if(h->n<10){for(int i=0;i<257;i++)out[i]=0;return 0;}
 ck(cudaMemsetAsync(h->hist,0,33*256*sizeof(int),h->s)); ck(cudaMemsetAsync(h->found,0,4,h->s));
 int p=h->n-9; hits<<<(p+255)/256,256,0,h->s>>>(h->p,h->n,h->hist,h->found);ck(cudaPeekAtLastError());
 finish<<<1,256,0,h->s>>>(h->hist,h->found,h->out);ck(cudaPeekAtLastError());
 ck(cudaMemcpyAsync(out,h->out,257*sizeof(int),cudaMemcpyDeviceToHost,h->s)); ck(cudaStreamSynchronize(h->s));return 0;
}
extern "C" int destroy(State*h) {
 ck(cudaStreamSynchronize(h->s)); ck(cudaFree(h->p)); ck(cudaFree(h->hist));ck(cudaFree(h->found));ck(cudaFree(h->out));ck(cudaFreeHost(h->pinned));ck(cudaStreamDestroy(h->s));free(h);return 0;
}

extern "C" int query_sparse(State*h,int*bytes,int*counts,int*meta) {
 ck((cudaError_t)query(h,h->pinned));
 int k=0;
 if(h->pinned[256])for(int i=0;i<256;++i)if(h->pinned[i]){bytes[k]=i;counts[k++]=h->pinned[i];}
 meta[0]=h->pinned[256];meta[1]=k;return 0;
}
