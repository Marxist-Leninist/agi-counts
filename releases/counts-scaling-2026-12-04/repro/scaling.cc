
#include <bits/stdc++.h>
#include <sys/resource.h>
using namespace std; using U=uint32_t; using LL=uint64_t; using T=chrono::steady_clock;
constexpr int V=201000,L=8,K=3,B=8;
struct Split {U left,right;};
struct Range {U st,en;};
struct Outcome {float p;U guess;};
struct Budget {U p,cut,remaining; LL verified=0; array<U,L> histogram{};};
vector<U> a,x,s; vector<uint8_t> lcp;
array<U,K> ns;
array<array<Budget,B>,K> budgets;
array<vector<U>,K> uni, counts, freq;
array<U,K> most{};
vector<U> queries;
array<array<vector<Outcome>,B>,K> outcomes;
vector<U> docSizes; array<U,K> sizes{};
LL mixer(LL x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double elapsed(T::time_point t){return chrono::duration<double>(T::now()-t).count();}
U key(U i,int d){return i>=U(d)?x[i-d]+1:0;}
void radix(){
 s.resize(x.size()); iota(s.begin(),s.end(),0); vector<U> tmp(s.size()),n(V+2); 
 for(int d: {0,8,7,6,5,4,3,2,1}){
  fill(n.begin(),n.end(),0); for(U i=0;i<s.size();i++) ++n[key(i,d)];
  U sum=0;for(auto &u:n){U k=u;u=sum;sum+=k;}
  for(U i:s) tmp[n[key(i,d)]++]=i; s.swap(tmp);
  cerr<<"radix "<<d<<"\n";
 }
 lcp.resize(s.size());
 for(U j=1;j<s.size();j++){U i=s[j],p=s[j-1];int k=0;while(k<L&&key(i,k+1)==key(p,k+1))++k;lcp[j]=k;}
}
int cmp(U i,U j,int k){for(int d=1;d<=k;d++){U u=key(i,d),v=a[j-d]+1;if(u!=v)return u<v?-1:1;}return 0;}
double pun(U v,int d){return (uni[d][v]+0.1)/(ns[d]+0.1*V);}
void pass(bool fit){
 vector<U> touched; touched.reserve(V);
 vector<pair<U,U>> qgroups;
 for(int k=1;k<=L;k++){
  auto t=T::now();
  qgroups.clear();
  if(!fit){
   for(U j=0;j<queries.size();j++){
    U q=queries[j],lo=0,hi=s.size();while(lo<hi){U m=(lo+hi)/2;if(cmp(s[m],q,k)<0)lo=m+1;else hi=m;}
    if(lo<s.size()&&cmp(s[lo],q,k)==0)qgroups.emplace_back(lo,j);
   }sort(qgroups.begin(),qgroups.end());
  }
  size_t qg=0;
  for(U lo=0,hi=0;lo<s.size();lo=hi){
   hi=lo+1;while(hi<s.size()&&lcp[hi]>=k)++hi;
   if(s[lo]<(U)k){ // incomplete context (left sentinels) cannot match a complete context
    continue;
   }
   touched.clear();
   // target IDs are not globally sorted within prefix groups, because longer contexts are secondary.
   for(U p=lo;p<hi;p++){
    U i=s[p],v=x[i]; if(!counts[2][v])touched.push_back(v);
    counts[2][v]++; if(i<ns[1]){counts[1][v]++;if(i<ns[0])counts[0][v]++;}
   }
   if(fit){
    for(U v:touched) for(int d=0;d<K;d++)if(U c=counts[d][v]){if(c>=freq[d].size())freq[d].resize(c+1);freq[d][c]++;}
   }else{
    bool q=qg<qgroups.size()&&qgroups[qg].first==lo;
    if(q)sort(touched.begin(),touched.end());
    array<array<U,B>,K> sums{},tops{},peaks{};
    static vector<array<array<U,B>,K>> hit(V);
    size_t end=qg;
    while(end<qgroups.size()&&qgroups[end].first==lo)end++;
    if(q)for(U v:touched)hit[v]={};
    for(U v:touched){
     for(int d=0;d<K;d++)if(U c=counts[d][v]){
      for(int b=1;b<B;b++){
       auto &f=budgets[d][b];
       if(!f.p || c<f.cut || (c==f.cut&&f.remaining==0))continue;
       if(c==f.cut)--f.remaining;
       f.histogram[k-1]++;
       if(q){
        sums[d][b]+=c;
        if(c>peaks[d][b]){peaks[d][b]=c;tops[d][b]=v;}
        hit[v][d][b]=c;
       }
      }
     }
    }
    if(q){
     for(;qg<end;qg++)for(int d=0;d<K;d++)for(int b=1;b<B;b++)if(sums[d][b]){
      const U qi=qgroups[qg].second;
      outcomes[d][b][qi]={float(double((counts[d][a[queries[qi]]] ? hit[a[queries[qi]]][d][b] : 0))/sums[d][b]), tops[d][b]};
     }
    }
   }
   for(U v:touched)counts[0][v]=counts[1][v]=counts[2][v]=0;
  }
  if(qg!=qgroups.size())throw runtime_error("query merge incomplete");
  cerr<<(fit?"hist ":"eval ")<<k<<" "<<elapsed(t)<<"\n";
 }
}
int main(int argc,char**argv){
 const auto start=T::now();
 string file=argc>1?argv[1]:"ids.bin";
 ifstream in(file,ios::binary|ios::ate);size_t bytes=in.tellg();if(!in||bytes%4||bytes<10000||bytes>240e6)throw runtime_error("bad input");
 a.resize(bytes/4);in.seekg(0);in.read((char*)a.data(),bytes);if(!in||*max_element(a.begin(),a.end())>=V)throw runtime_error("bad ids");
 U N=a.size(), H= N>1000000?32768:N/12,mid=N/2-H/2; 
 vector<Range> docs; U st=0,all=0;
 for(U i=0;i+2<N;i++)if(a[i]==2969&&a[i+1]==238&&a[i+2]==252){
    U en=i+3;++all;
    if(st>=H&&en<=N-H&&(en<=mid||st>=mid+H))docs.push_back({st,en});
    st=en;i+=2;
 }
 if(docs.size()<10 || (N==49087320&&all!=284259))throw runtime_error("document count mismatch: "+to_string(all)+" / "+to_string(st));
 // Whole-document fixed order. Uniformly shuffle over all sources; prefixes use the exact same sequence.
 sort(docs.begin(),docs.end(),[](Range p,Range q){return mixer(p.st+611)<mixer(q.st+611);});
 array<U,K> cut{N>40000000?8000000:N/6,N>40000000?20000000:2*N/5,UINT_MAX};
 x.reserve(N);for(auto r:docs){x.insert(x.end(),a.begin()+r.st,a.begin()+r.en);docSizes.push_back(x.size());}
 for(int d=0;d<K;d++){
   auto j=upper_bound(docSizes.begin(),docSizes.end(),cut[d]);--j;ns[d]=*j;sizes[d]=j-docSizes.begin()+1;
   counts[d].resize(V);uni[d].resize(V);freq[d].reserve(2000000);freq[d].resize(1);
   for(U i=0;i<ns[d];i++)uni[d][x[i]]++;
   most[d]=max_element(uni[d].begin(),uni[d].end())-uni[d].begin();
 }
 U devN=min(4096u,H-L);
 for(U j=0;j<devN;j++)queries.push_back(mid+L+(2*j+1)*LL(H-L)/(2*devN));
 for(U j=L;j<H;j++)queries.push_back(j);
 for(U j=N-H+L;j<N;j++)queries.push_back(j);
 for(int d=0;d<K;d++)for(int b=0;b<B;b++){
   outcomes[d][b].resize(queries.size());for(U j=0;j<queries.size();j++)outcomes[d][b][j]={float(pun(a[queries[j]],d)),most[d]};
 }
 cerr<<"token splits "<<ns[0]<<" "<<ns[1]<<" "<<ns[2]<<"; docs "<<all<<"; queries "<<queries.size()<<"\n";
 auto ti=T::now();radix();
 if(ns[2]!=x.size())throw runtime_error("full prefix");
 double radixSec=elapsed(ti); ti=T::now();pass(true);
 for(int d=0;d<K;d++){
  U total=accumulate(freq[d].begin(),freq[d].end(),0ULL), D=ns[d];
  array<U,B> ps={0,D/8,D/4,D/2,D,D+D/2,2*D,total};
  for(int b=0;b<B;b++){
   U target=min(ps[b],total),v=0;
   budgets[d][b].p=target;
   if(!target)continue;
   for(U f=freq[d].size()-1;f>0;f--)if(v+freq[d][f]>=target){budgets[d][b].cut=f;budgets[d][b].remaining=target-v;break;}else v+=freq[d][f];
   if(!budgets[d][b].cut)throw runtime_error("threshold missing");
  }
 }
 double histSec=elapsed(ti);ti=T::now();pass(false);
 double evalSec=elapsed(ti);
 array<double,10> ws={.01,.025,.05,.10,.20,.35,.50,.65,.80,.95};
 cout<<"D,documents,P,ratio,cut,bytes,dev_weight,dev_bits,head_bits,tail_bits,test_bits,fixed01_test_bits,head_top1,tail_top1,test_top1,shared_sort_s,shared_hist_s,shared_score_s,dev_n,test_n\n";
 cout<<setprecision(10);
 ofstream blocks(argc>2?argv[2]:"blocks.local.csv");blocks<<setprecision(12)<<"D,P,ratio,fold,block,n,loss_sum,top_count\n";
 for(int d=0;d<K;d++)for(int b=0;b<B;b++){
  auto &r=budgets[d][b];LL nEdges=accumulate(r.histogram.begin(),r.histogram.end(),0LL);
  if(nEdges!=r.p||r.remaining)throw runtime_error("incorrect P");
  LL sizeBytes=8*count_if(uni[d].begin(),uni[d].end(),[](U c){return c>0;});for(int k=0;k<L;k++)sizeBytes+=LL(r.histogram[k])*(k+3)*4;
  auto loss=[&](U j,double w){U v=a[queries[j]];return -log2((1-w)*outcomes[d][b][j].p+w*pun(v,d));};
  double best=1e100,wBest=0;
  for(double w:ws){double sum=0;for(U j=0;j<devN;j++)sum+=loss(j,w);if(sum<best){best=sum;wBest=w;}}
  double head=0,tail=0,raw=0;U h=0,t=0,m=H-L;
  for(U j=0;j<m;j++){U i=j+devN,k=i+m;head+=loss(i,wBest);tail+=loss(k,wBest);raw+=loss(i,.01)+loss(k,.01);h+=outcomes[d][b][i].guess==a[queries[i]];t+=outcomes[d][b][k].guess==a[queries[k]];}
  for(int f=0;f<2;f++)for(U at=0,bl=0;at<m;at+=512,bl++){
    const U end=min(at+512,m);double sum=0;U hit=0;
    for(U j=at;j<end;j++){const U i=devN+f*m+j;sum+=loss(i,wBest);hit+=outcomes[d][b][i].guess==a[queries[i]];}
    blocks<<ns[d]<<','<<r.p<<','<<double(r.p)/ns[d]<<','<<f<<','<<bl<<','<<end-at<<','<<sum<<','<<hit<<'\n';
  }
  cout<<ns[d]<<','<<sizes[d]<<','<<r.p<<','<<double(r.p)/ns[d]<<','<<r.cut<<','<<sizeBytes<<','<<wBest<<','<<best/devN<<','<<head/m<<','<<tail/m<<','<<(head+tail)/(2*m)<<','<<raw/(2*m)<<','<<double(h)/m<<','<<double(t)/m<<','<<double(h+t)/(2*m)<<','<<radixSec<<','<<histSec<<','<<evalSec<<','<<devN<<','<<2*m<<'\n';
 }
 cerr<<"wall seconds "<<elapsed(start)<<"\n";
}

