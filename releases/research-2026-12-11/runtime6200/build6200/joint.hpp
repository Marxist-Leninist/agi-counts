#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>
using U=uint32_t;
using Z=uint64_t;
constexpr U WINDOW=4096,BLOCK=512,STRIPES=9,SLOTS=2048,VERSION=1;
constexpr std::array<U,4> LO={9,513,2049,3801},HI={512,2048,3800,4096};
inline void guard(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
inline Z mix(Z x){x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
inline Z update_hash(Z f,const void* p,size_t n){
 auto s=static_cast<const unsigned char*>(p);for(size_t i=0;i<n;i++)f=(f^s[i])*1099511628211ULL;return f;
}
inline Z read_le(const unsigned char* p,unsigned int n){
 Z x=0;for(unsigned int i=0;i<n;i++)x|=Z(p[i])<<(8*i);return x;
}
struct Cell{Z key=0,c=0;U token=0;U reserved=0;};
struct ShortRow{Z key=0;std::array<Cell,4> a{};};
struct Hit{Z pos=0;U tok=0,distance=0;};
struct Slot{Z generation=0,key=0,pos=0;U tok=0;};
struct Stripe{
 Z doc=0,blk=0,generation=0;
 std::array<Slot,SLOTS> t{};
 Slot* find(Z key,bool insert){
  if(!generation)return nullptr;
  U index=mix(key)&(SLOTS-1);
  Slot* oldest=nullptr;
  for(U j=0;j<12;j++){
   Slot* s=&t[(index+j)&(SLOTS-1)];
   if(s->generation!=generation)return insert?s:nullptr;
   if(s->key==key)return s;
   if(!oldest||s->pos<oldest->pos)oldest=s;
  }
  return insert?oldest:nullptr;
 }
};
struct Prediction{
 double p0=0,p=0;
 std::array<Hit,4> h{};
 std::array<double,4> w{};
 double z=1.,num=0.;
};
struct Metrics{
 Z tokens=0,docs=0,short_updates=0,no_key_tokens=0,assimilated=0,history_evictions=0;
 std::array<Z,4> exposed{},matched{},correct{},updates{};
 std::array<double,4> l1_delta{};
 double local_bits=0,joint_bits=0;
};
static_assert(sizeof(Metrics)==224);
struct Model{
 U vocab=0,log_rows=0;Z total=0;
 std::vector<Z> uni;
 std::vector<ShortRow> short_rows;
 std::array<double,4> theta{};
 Metrics m{};
 std::array<Stripe,STRIPES> stripe{};
 std::array<U,8> last{};
 U have=0;Z doc=0,pos=0,serial=0;
 explicit Model(U v,U logs):vocab(v),log_rows(logs),uni(v),short_rows(Z(1)<<logs) {theta.fill(std::log(.04));}
 void reset(){guard(doc<std::numeric_limits<Z>::max(),"too many documents");doc++;pos=0;have=0;}
 Z cue()const{return (Z(last[(pos-2)&7])<<32)|last[(pos-1)&7];}
 Z shortkey(U n)const{
  Z k=0xc47dc9de7a22db5eULL+n;
  for(U i=0;i<n;i++)k=(k^last[(pos-1-i)&7])*1099511628211ULL;
  return mix(k)|1;
 }
 double local(U x)const{
  double q=(uni[x]+.1)/(double(total)+.1*vocab);
  if(!have)return q;
  for(U n:std::array<U,2>{1,8}){
   if(have<n)break;
   Z key=shortkey(n);auto&r=short_rows[key&(short_rows.size()-1)];
   if(r.key!=key)continue;
   Z seen=0,c=0;
   for(auto&a:r.a){seen+=a.c;if(a.token==x)c+=a.c;}
   if(seen)q=(c+16*q)/(seen+16);
  }
  return q;
 }
 void short_learn(U x){
  for(U n:std::array<U,2>{1,8}){
   if(have<n)break;
   Z key=shortkey(n);auto&r=short_rows[key&(short_rows.size()-1)];
   if(r.key!=key){r=ShortRow{};r.key=key;}
   auto candidate=&r.a[0];
   for(auto&a:r.a){
    if(a.c&&a.token==x){candidate=&a;break;}
    if(a.c<candidate->c)candidate=&a;
   }
   if(!candidate->c||candidate->token!=x){candidate->token=x;candidate->c=0;}
   candidate->c++;m.short_updates++;
  }
  uni[x]++;total++;
 }
 Prediction predict(U target){
  Prediction r;r.p0=local(target);r.num=r.p0;
  if(have>=2){
   Z key=cue(), b=pos/BLOCK, first=(pos>WINDOW?pos-WINDOW:0)/BLOCK;
   for(Z scan=b;;scan--){
    Stripe&s=stripe[scan%STRIPES];
    if(s.doc==doc&&s.blk==scan){
     auto p=s.find(key,false);
     if(p&&p->pos<pos){
      Z gap=pos-p->pos;
      if(gap>=LO[0]&&gap<=WINDOW){
       unsigned k=gap<=HI[0]?0:gap<=HI[1]?1:gap<=HI[2]?2:3;
       if(!r.h[k].distance){
        r.h[k]={p->pos,p->tok,U(gap)};r.w[k]=std::exp(theta[k]);
        r.z+=r.w[k];if(p->tok==target)r.num+=r.w[k];
       }
      }
     }
    }
    if(scan==first)break;
   }
  }
  r.p=r.num/r.z;return r;
 }
 void assimilate(U target,bool learning){
  if(have>=2){
   Z key=cue(),b=pos/BLOCK;Stripe&s=stripe[b%STRIPES];
   if(s.doc!=doc||s.blk!=b){s.generation=++serial;s.doc=doc;s.blk=b;}
   Slot*p=s.find(key,true);
   if(learning&&p->generation==s.generation&&p->key!=key)m.history_evictions++;
   *p={s.generation,key,pos,target};
  }
  last[pos&7]=target;have=std::min(have+1,8U);pos++;
 }
 Prediction train(U target){
  auto r=predict(target);
  m.tokens++;if(have<2)m.no_key_tokens++;
  m.local_bits-=std::log2(r.p0);m.joint_bits-=std::log2(r.p);
  bool active=false;
  for(U i=0;i<4;i++){
   if(pos>=LO[i])m.exposed[i]++;
   if(!r.h[i].distance)continue;
   active=true;m.matched[i]++;
   bool y=r.h[i].tok==target;if(y)m.correct[i]++;
   // Gradient of log P(actual) with respect to theta_i = log w_i.
   double grad=r.w[i]*((y?1./r.num:0.)-1./r.z);
   double rate=.08/std::sqrt(1.+m.updates[i]/16384.);
   theta[i]=std::clamp(theta[i]+rate*grad,-16.,4.);
   m.l1_delta[i]+=std::abs(rate*grad);m.updates[i]++;
  }
  if(active)m.assimilated++;
  // Commit answer only after prediction and update; neither store sees it early.
  short_learn(target);assimilate(target,true);return r;
 }
};
