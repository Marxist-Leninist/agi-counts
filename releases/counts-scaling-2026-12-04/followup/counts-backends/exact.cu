
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#define HD __host__ __device__
#else
#define HD
#endif
using U=uint32_t; using Q=uint64_t;
static constexpr int K=8, V=201000, L=18, MASK=(1<<L)-1, NOUT=32;
static constexpr Q HM=(Q(1)<<(64-L))-1;
using CLK=std::chrono::steady_clock;
static auto now(){return CLK::now();}
static double us(CLK::time_point a){return std::chrono::duration<double,std::micro>(now()-a).count();}
struct Row{Q key;U pos,votes;};
struct Pair{Q key;U pos;};
struct Result{U tok,order,votes;};
static_assert(sizeof(Row)==16 && sizeof(Result)==12);
struct State{const U* train;const Row* rows[K];U n[K];U unigram,uvotes;};
HD static inline Q hash(const U* p,int k){
 Q x=0x9e3779b97f4a7c15ULL;
 for(int j=0;j<k;++j){x=(x^Q(p[j]+1))*0xbf58476d1ce4e5b9ULL; x^=x>>29;}
 return (x^(x>>43))&HM;
}
HD static inline bool same(const U* a,const U* b,int k){for(int j=0;j<k;++j)if(a[j]!=b[j])return false;return true;}
HD static inline Result lookup(const State& s,const U* x){
 for(int k=K;k>0;--k){
  const U* z=x+K-k; Q h=hash(z,k);
  U lo=0,hi=s.n[k-1]; const Row* t=s.rows[k-1];
  while(lo<hi){U m=lo+(hi-lo)/2;if((t[m].key>>L)<h)lo=m+1;else hi=m;}
  if(lo<s.n[k-1]&&(t[lo].key>>L)==h&&same(z,s.train+t[lo].pos-k,k))
   return {U(t[lo].key&MASK),U(k),t[lo].votes};
 } return {s.unigram,0,s.uvotes};
}
HD static inline void decode(const State& s,const U* q,Result* out,int steps){
 U x[K];for(int j=0;j<K;++j)x[j]=q[j];
 for(int i=0;i<steps;++i){
  auto r=lookup(s,x);out[i]=r;
  for(int j=1;j<K;++j)x[j-1]=x[j];x[K-1]=r.tok;
 }
}
static std::vector<U> read(const std::string& p){
 std::ifstream f(p,std::ios::binary|std::ios::ate);
 if(!f||f.tellg()<36||f.tellg()%4)throw std::runtime_error("invalid input");
 std::vector<U> x(size_t(f.tellg())/4);f.seekg(0);f.read((char*)x.data(),x.size()*4);
 if(!f)throw std::runtime_error("read failed");
 for(auto y:x)if(y>=V)throw std::runtime_error("bad token");
 return x;
}
struct CPU{
 State s{};std::array<std::vector<Row>,K> tables;
 explicit CPU(const std::vector<U>& t){
  s.train=t.data();std::vector<U> v(V);
  for(auto t0:t)++v[t0];
  s.unigram=std::max_element(v.begin(),v.end())-v.begin();s.uvotes=v[s.unigram];
  for(int k=1;k<=K;++k){
   std::vector<Pair> p(t.size()-k);
   for(U i=k;i<t.size();++i)p[i-k]={(hash(t.data()+i-k,k)<<L)|t[i],i};
   std::sort(p.begin(),p.end(),[](auto a,auto b){return a.key!=b.key?a.key<b.key:a.pos<b.pos;});
   auto& dest=tables[k-1];dest.reserve(p.size());
   for(U a=0;a<p.size();){
    const Q h=p[a].key>>L;Q best=p[a].key;U b=a,bestN=0;
    while(b<p.size()&&(p[b].key>>L)==h){
     U j=b;while(j<p.size()&&p[j].key==p[b].key){
       if(!same(t.data()+p[a].pos-k,t.data()+p[j].pos-k,k))throw std::runtime_error("hash collision");
       ++j;
     }
     if(j-b>bestN){bestN=j-b;best=p[b].key;}
     b=j;
    }
    dest.push_back({best,p[a].pos,bestN});a=b;
   }
   s.rows[k-1]=dest.data();s.n[k-1]=dest.size();
  }
 }
};
static Q digest(const Result* p,size_t n){
 Q h=14695981039346656037ULL;for(size_t j=0;j<n;++j)
   for(U x:{p[j].tok,p[j].order,p[j].votes})h=(h^x)*1099511628211ULL;
 return h;
}
static double quant(std::vector<double> v,double p){std::sort(v.begin(),v.end());return v[size_t(p*(v.size()-1))];}
#ifdef __CUDACC__
static void chk(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> static T* alloc(size_t n){T* a=nullptr;chk(cudaMalloc((void**)&a,n*sizeof(T)));return a;}
template<class T> static void H2D(T* d,const T* h,size_t n){chk(cudaMemcpy(d,h,n*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> static void D2H(T* h,const T* d,size_t n){chk(cudaMemcpy(h,d,n*sizeof(T),cudaMemcpyDeviceToHost));}
__global__ void histogram(const U* t,U n,U* h){U i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)atomicAdd(h+t[i],1);}
__global__ void unigram(const U* h,Row* o){
 if(threadIdx.x||blockIdx.x)return;
 U m=0,b=0;for(U i=0;i<V;++i)if(h[i]>b){b=h[i];m=i;} *o={Q(m),0,b};
}
__global__ void makekeys(const U* t,U n,int k,Q* keys,U* pos){
 U j=blockIdx.x*blockDim.x+threadIdx.x; if(j>=n)return; pos[j]=j+k;
 keys[j]=(hash(t+j,k)<<L)|t[j+k];
}
__global__ void heads(const Q* keys,U n,U* flag){
 U j=blockIdx.x*blockDim.x+threadIdx.x;if(j<n)flag[j]=(j==0||(keys[j]>>L)!=(keys[j-1]>>L));
}
__global__ void winners(const U* train,const Q* keys,const U* pos,U n,int k,const U* off,Row* rows,U* fail){
 U i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n||(i&&((keys[i]>>L)==(keys[i-1]>>L))))return;
 U u=i,best=0;Q key=keys[i],h=key>>L;
 while(u<n&&(keys[u]>>L)==h){
  U j=u;
  while(j<n&&keys[j]==keys[u]){
   if(!same(train+pos[i]-k,train+pos[j]-k,k))atomicExch(fail,1);
   ++j;
  }
  if(j-u>best){best=j-u;key=keys[u];}
  u=j;
 }
 rows[off[i]]={key,pos[i],best};
}
__global__ void run(State s,const U* q,Result* out,int batch,int steps){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<batch)decode(s,q+i*K,out+i*steps,steps);
}
struct GPU{
 State s{};U* train{};std::array<Row*,K> table{};double raw_upload_ms{};
 ~GPU(){for(auto x:table)if(x)cudaFree(x);if(train)cudaFree(train);}
 size_t bytes()const{size_t n=0;for(int k=0;k<K;++k)n+=s.n[k]*sizeof(Row);return n;}
 void upload(const std::vector<U>& t,const CPU* c){
  s=c->s;train=alloc<U>(t.size());H2D(train,t.data(),t.size());s.train=train;
  for(int k=0;k<K;++k){table[k]=alloc<Row>(s.n[k]);H2D(table[k],c->tables[k].data(),s.n[k]);s.rows[k]=table[k];}
 }
 void build(const std::vector<U>& t){
  auto tr=now();train=alloc<U>(t.size());H2D(train,t.data(),t.size());s.train=train;
  chk(cudaDeviceSynchronize());raw_upload_ms=us(tr)/1e3;U n=t.size(),*bins=alloc<U>(V);Row* one=alloc<Row>(1);
  chk(cudaMemset(bins,0,V*sizeof(U)));histogram<<<(n+255)/256,256>>>(train,n,bins);unigram<<<1,1>>>(bins,one);
  Row top{};D2H(&top,one,1);s.unigram=top.key;s.uvotes=top.votes;
  chk(cudaFree(one));chk(cudaFree(bins));
  Q* key=alloc<Q>(n);U* pos=alloc<U>(n);U* off=alloc<U>(n);U* flag=alloc<U>(n);U* fail=alloc<U>(1);
  chk(cudaMemset(fail,0,sizeof(U)));
  for(int k=1;k<=K;++k){
   U m=n-k;makekeys<<<(m+255)/256,256>>>(train,m,k,key,pos);
   thrust::stable_sort_by_key(thrust::device,key,key+m,pos);
   heads<<<(m+255)/256,256>>>(key,m,flag);
   thrust::exclusive_scan(thrust::device,flag,flag+m,off);
   U num[2];D2H(num,off+m-1,1);D2H(num+1,flag+m-1,1);
   s.n[k-1]=num[0]+num[1];table[k-1]=alloc<Row>(s.n[k-1]);s.rows[k-1]=table[k-1];
   winners<<<(m+255)/256,256>>>(train,key,pos,m,k,off,table[k-1],fail);
  }
  U status;D2H(&status,fail,1);if(status)throw std::runtime_error("gpu hash collision");
  for(void* x:{(void*)key,(void*)pos,(void*)off,(void*)flag,(void*)fail})chk(cudaFree(x));
 }
 size_t table_parity(const CPU& cpu)const{
  if(s.unigram!=cpu.s.unigram||s.uvotes!=cpu.s.uvotes)throw std::runtime_error("unigram mismatch");
  size_t checked=0;
  for(int k=0;k<K;++k){
   const auto& ref=cpu.tables[k];if(ref.size()!=s.n[k])throw std::runtime_error("size mismatch");
   std::vector<Row> test(ref.size());D2H(test.data(),table[k],ref.size());
   for(size_t i=0;i<ref.size();++i)if(ref[i].key!=test[i].key||ref[i].votes!=test[i].votes||ref[i].pos!=test[i].pos)throw std::runtime_error("row mismatch");
   checked+=ref.size();
  }return checked;
 }
};
#endif
static void CPUtiming(const State& s,const std::vector<U>& queries,int n,int steps){
 std::vector<Result> out(n*steps);
 std::vector<double> v;
 constexpr int reps=100;
 Q fold=0;
 for(int i=0;i<reps+5;++i){
  const int off=(i*17)%(4096-n);
  auto t=now();for(int j=0;j<n;++j)decode(s,queries.data()+(off+j)*K,out.data()+j*steps,steps);
  double actual=us(t);if(i>=5)v.push_back(actual);fold^=digest(out.data(),out.size());
 }
 std::cout<<"BENCH cpu "<<n<<" "<<steps<<" median_us "<<quant(v,.5)<<" p95_us "<<quant(v,.95)<<" fold "<<fold<<std::endl;
}
#ifdef __CUDACC__
static void GPUtiming(const std::string& name,const State& s,const State& ref,const std::vector<U>& queries,int n,int steps){
 auto* q=alloc<U>(queries.size());H2D(q,queries.data(),queries.size());
 Result* out=alloc<Result>(n*steps);
 U* send=alloc<U>(n*K);
 Result* actual;U* pin;
 chk(cudaMallocHost(&actual,n*steps*sizeof(Result)));
 chk(cudaMallocHost(&pin,n*K*sizeof(U)));
 std::vector<Result> want(n*steps);
 cudaEvent_t a,b;chk(cudaEventCreate(&a));chk(cudaEventCreate(&b));float x=0;
 std::vector<double> ev,client;
 Q fold=0;
 const int reps=100;
 for(int i=0;i<reps+5;++i){
  const int off=(i*17)%(4096-n);
  chk(cudaEventRecord(a));run<<<(n+63)/64,64>>>(s,q+off*K,out,n,steps);chk(cudaEventRecord(b));chk(cudaEventSynchronize(b));chk(cudaEventElapsedTime(&x,a,b));
  if(i>=5)ev.push_back(x*1000);
  for(int j=0;j<n*K;++j)pin[j]=queries[off*K+j];
  auto t=now();
  chk(cudaMemcpyAsync(send,pin,n*K*sizeof(U),cudaMemcpyHostToDevice));
  run<<<(n+63)/64,64>>>(s,send,out,n,steps);
  chk(cudaMemcpyAsync(actual,out,n*steps*sizeof(Result),cudaMemcpyDeviceToHost));chk(cudaDeviceSynchronize());
  double actual_wall=us(t);if(i>=5)client.push_back(actual_wall);
  for(int j=0;j<n;++j)decode(ref,queries.data()+(off+j)*K,want.data()+j*steps,steps);
  for(size_t j=0;j<want.size();++j)if(want[j].tok!=actual[j].tok||want[j].order!=actual[j].order||want[j].votes!=actual[j].votes)throw std::runtime_error("prediction mismatch");
  fold^=digest(actual,want.size());
 }
 std::cout<<"BENCH "<<name<<" "<<n<<" "<<steps<<" kernel_median_us "<<quant(ev,.5)<<" kernel_p95_us "<<quant(ev,.95)<<" client_median_us "<<quant(client,.5)<<" client_p95_us "<<quant(client,.95)<<" fold "<<fold<<std::endl;
 chk(cudaFreeHost(actual));chk(cudaFreeHost(pin));chk(cudaFree(q));chk(cudaFree(out));chk(cudaFree(send));chk(cudaEventDestroy(a));chk(cudaEventDestroy(b));
}
#endif
int main(int argc,char**argv){
 if(argc<3)throw std::runtime_error("need train and entire token files");
 auto train=read(argv[1]),held=read(argv[2]);std::vector<U> q; q.reserve(4096*K);
 for(int i=0;i<4096;++i){U j=(i&1?held.size()-32768:0)+(i*7)%32750;for(int k=0;k<K;++k)q.push_back(held[j+k]);}
 auto t=now();CPU cpu(train);const double cpub=us(t)/1e3;
 size_t entries=0;for(auto z:cpu.s.n)entries+=z;
 unsigned good=0;for(int block=0;block<2;++block){size_t start=block?held.size()-32768:0;for(size_t j=start+K;j<start+32768;++j)good+=lookup(cpu.s,held.data()+j-K).tok==held[j];}
 std::cout<<"BUILD CPU tokens "<<train.size()<<" ms "<<cpub<<" entries "<<entries<<" logical_observations "<<(8*train.size()-36)<<" heldout_correct "<<good<<" / 65520"<<std::endl;
 for(int s:{1,32})for(int n:{1,32,256,1024})CPUtiming(cpu.s,q,n,s);
#ifdef __CUDACC__
 t=now();chk(cudaFree(nullptr));double init=us(t)/1e3;
 cudaDeviceProp device;chk(cudaGetDeviceProperties(&device,0));std::cout<<"CUDA_DEVICE "<<device.name<<" init_ms "<<init<<std::endl;
 {
  GPU g;t=now();g.build(train);chk(cudaDeviceSynchronize());double b=us(t)/1e3;
  std::cout<<"BUILD GPU raw_upload_plus_index_ms "<<b<<" raw_upload_ms "<<g.raw_upload_ms<<" device_build_ms "<<(b-g.raw_upload_ms)<<" bytes "<<g.bytes()<<" parity_rows "<<g.table_parity(cpu)<<std::endl;
  for(int s:{1,32})for(int n:{1,32,256,1024})GPUtiming("gpu",g.s,cpu.s,q,n,s);
 }
 {
  GPU g;t=now();g.upload(train,&cpu);chk(cudaDeviceSynchronize());double b=us(t)/1e3;
  std::cout<<"BUILD hybrid cpu_index_plus_upload_ms "<<cpub+b<<" table_and_train_upload_ms "<<b<<" bytes "<<g.bytes()<<" parity_rows "<<g.table_parity(cpu)<<std::endl;
  for(int s:{1,32})for(int n:{1,32,256,1024})GPUtiming("hybrid",g.s,cpu.s,q,n,s);
 }
#endif
}

