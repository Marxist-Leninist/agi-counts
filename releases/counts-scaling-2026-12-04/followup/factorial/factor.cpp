#include <bits/stdc++.h>
using namespace std;
using VI=vector<int>; using LL=long long;
const LL BASE=1000000;
struct E{ float p=0,c=0; };
struct Cand{VI t;float score;};
struct H{float sc;VI t;};
struct PairHash{size_t operator()(const VI& a)const{size_t h=0;for(int x:a)h=h*1000003+(x+1);return h;}};
VI vec(istream& x){int k; x>>k;VI v(k);for(int& n:v)x>>n;return v;}
void put(ostream& o,const VI& x){o<<x.size();for(int k:x)o<<' '<<k;o<<'\n';}
vector<pair<VI,VI>> A;
vector<unordered_map<int,E>> alignp;
unordered_map<VI,unordered_map<VI,int,PairHash>,PairHash> ct;
unordered_map<VI,vector<Cand>,PairHash> pm[2];
int phrases, learned;
vector<int> uni,prev_n;
unordered_map<LL,int> bg;
vector<int> spanl,spanr;
vector<float> pri;
int m,n,S,T,N;
float alln=0;
void position(int m,int n){
 spanl.resize(n);spanr.resize(n);pri.resize(m*n);
 for(int j=0;j<n;j++){
  float q=(j+.5f)/n;
  spanl[j]=max(0,int((q-.36f)*m));spanr[j]=min(m,int((q+.36f)*m)+1);
  for(int i=spanl[j];i<spanr[j];i++)pri[j*m+i]=expf(-5*abs(q-(i+.5f)/m));
 }
}
inline float fluency(int prior,int next){
 int b=0;auto f=bg.find((LL)prior*BASE+next);if(f!=bg.end())b=f->second;
 float q=(uni[next]+.15f)/(alln+.15f*T);
 return log((b+10*q)/(prev_n[prior]+10));
}
vector<VI> decode(const VI& s){
 vector<vector<H>> av(3);
 float rw[3]={.6f,1.15f,1.7f};
 int len=s.size();
 for(int cfg=2;cfg<3;cfg++){
  vector<vector<H>> Q(len+1);Q[0].push_back({0,{}});
  for(int i=0;i<len;i++){
   auto& hh=Q[i]; if(hh.empty())continue;
   if(hh.size()>6){nth_element(hh.begin(),hh.begin()+6,hh.end(),[](auto& x,auto& y){return x.sc>y.sc;});hh.resize(6);}
   bool any=false;
   for(int k=1;k<=3&&i+k<=len;k++){
    if(s[i]==0)break;
    VI ss(s.begin()+i,s.begin()+i+k);
    if(k>1&&!phrases)break;
    auto cc=pm[phrases].find(ss);if(cc==pm[phrases].end())continue;
    any=true;
    for(const auto& t:cc->second)for(const auto& h:hh){
      H q=h;int last=q.t.empty()?0:max(0,q.t.back());float lp=0;
      for(int u:t.t){lp+=fluency(last,u);last=u;q.t.push_back(u);}
      q.sc+=t.score+.14f*lp+rw[cfg]*t.t.size()-.35f;
      Q[i+k].push_back(move(q));
    }
   }
   if(!any)for(const auto& h:hh){H q=h;q.t.push_back(-i-1);q.sc-=1.4f;Q[i+1].push_back(move(q));}
  }
  auto& h=Q[len];if(h.empty())av[cfg].push_back({0,{}});else av[cfg].push_back(*max_element(h.begin(),h.end(),[](auto& x,auto& y){return x.sc<y.sc;}));
 }
 return {av[2][0].t};
}
int main(int argc,char** argv){
 if(argc!=2)return 2;learned=stoi(argv[1]);
 auto tm=chrono::steady_clock::now();
 ifstream f("lex-train.dat");f>>N>>S>>T;A.reserve(N);alignp.resize(S);uni.resize(T);prev_n.resize(T);
 for(int z=0;z<N;z++){
  VI s=vec(f),t=vec(f);
  if(s.empty()||t.empty())continue;
  int pr=0;for(int w:t){uni[w]++;alln++;bg[(LL)pr*BASE+w]++;prev_n[pr]++;pr=w;}
  int m=s.size(),n=t.size();position(m,n);
  for(int j=0;j<n;j++)if(t[j]){
   if(learned){for(int i=spanl[j];i<spanr[j];i++)if(s[i])alignp[s[i]][t[j]].p+=pri[j*m+i];}
   else {int best=-1;float v=0;for(int i=spanl[j];i<spanr[j];i++)if(s[i]&&pri[j*m+i]>v){v=pri[j*m+i];best=i;}if(best>=0)alignp[s[best]][t[j]].p+=1.;}
  }
  A.emplace_back(move(s),move(t));
 }
 for(auto& e:alignp){float tot=0;for(auto& kv:e)tot+=kv.second.p;for(auto& kv:e)kv.second.p/=tot;}
 cerr<<"aligned cooccurrence init "<<A.size()<<"\n";
 for(int step=0;step<3&&learned;step++){
  for(auto& [s,t]:A){
   int m=s.size(),n=t.size();position(m,n);
   for(int j=0;j<n;j++)if(t[j]){
    E* edges[64]={};float weight[64]={},sum=0;
    for(int i=spanl[j];i<spanr[j];i++)if(s[i]){
     E& e=alignp[s[i]].at(t[j]); edges[i]=&e; weight[i]=e.p*pri[j*m+i];sum+=weight[i];
    }
    if(sum>0)for(int i=spanl[j];i<spanr[j];i++)if(edges[i])edges[i]->c+=weight[i]/sum;
   }
  }
  for(auto& e:alignp){float tot=0;for(auto& kv:e)tot+=kv.second.c+.0002f;for(auto& kv:e){kv.second.p=(kv.second.c+.0002f)/tot;kv.second.c=0;}}
  cerr<<"EM iteration "<<step+1<<" complete\n";
 }
 for(auto&[s,t]:A){
  int m=s.size(),n=t.size();position(m,n);VI align(n,-1),lo(m,n),hi(m,-1);
  for(int j=0;j<n;j++)if(t[j]){
   float top=0;int best=-1;
   for(int i=spanl[j];i<spanr[j];i++)if(s[i]){float v=(learned?alignp[s[i]].at(t[j]).p:1.f)*pri[j*m+i];if(v>top){top=v;best=i;}}
   if(best>=0){align[j]=best;lo[best]=min(lo[best],j);hi[best]=max(hi[best],j);}
  }
  for(int i=0;i<m;i++){
   int a=n,b=-1;
   for(int k=0;k<3&&i+k<m;k++){
    int ii=i+k;if(!s[ii])break;
    a=min(a,lo[ii]);b=max(b,hi[ii]);
    if(a>b||b-a>=5)continue;
    bool ok=true;for(int j=a;j<=b;j++)if(!t[j]|| (align[j]>=0&&(align[j]<i||align[j]>ii)))ok=false;
    if(ok)ct[VI(s.begin()+i,s.begin()+ii+1)][VI(t.begin()+a,t.begin()+b+1)]++;
   }
  }
 }
 cerr<<"phrase types "<<ct.size()<<"\n";
 for(auto& [s,z]:ct) for(int q=0;q<=1;q++){
  if(!q&&s.size()!=1)continue;
  int tot=0;vector<pair<int,VI>> v;
  for(auto& [t,c]:z)if(q||t.size()==1){tot+=c;v.push_back({c,t});}
  size_t k=v.size();
  if(v.size()>5){nth_element(v.begin(),v.begin()+5,v.end(),greater<>());v.resize(5);}
  sort(v.begin(),v.end(),greater<>());
  for(auto& [c,t]:v)pm[q][s].push_back({t,log((c+.2f)/(tot+.2f*k))});
 }
 ct.clear();
 for(int i=1;i<S;i++){
  VI k={i};vector<pair<float,int>> top;
  for(auto& [w,e]:alignp[i])if(w)top.push_back({e.p,w});
  if(top.size()>4){nth_element(top.begin(),top.begin()+4,top.end(),greater<>());top.resize(4);}
  sort(top.begin(),top.end(),greater<>());
  for(auto [p,t]:top)for(int q=0;q<=1;q++)pm[q][k].push_back({{t},log(max(p,1e-10f))-.7f});
 }
 alignp.clear();
 cerr<<"FIT alignment="<<learned<<" dicts "<<pm[0].size()<<" "<<pm[1].size()<<" seconds "<<chrono::duration<double>(chrono::steady_clock::now()-tm).count()<<"\n";
 for(phrases=0;phrases<=1;phrases++){
  auto d=chrono::steady_clock::now();
  ifstream g("lex-test.dat");ofstream o("factor-"+to_string(learned)+to_string(phrases)+".dat.tmp");int K;g>>K;
  for(int i=0;i<K;i++){auto sc=decode(vec(g));put(o,sc[0]);}
  o.close();
  string p="factor-"+to_string(learned)+to_string(phrases)+".dat";
  rename((p+".tmp").c_str(),p.c_str());
  cerr<<"DECODE "<<learned<<phrases<<" "<<K<<" seconds "<<chrono::duration<double>(chrono::steady_clock::now()-d).count()<<"\n";
 }
}
