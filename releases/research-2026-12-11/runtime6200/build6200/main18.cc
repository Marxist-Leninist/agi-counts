#include "joint.hpp"
#include <sys/stat.h>
#include <sstream>
namespace fs=std::filesystem;
constexpr Z FNV_BASE=14695981039346656037ULL;
constexpr U PROGRESS_DEFAULT=1000000;
struct Header{char magic[8];U version,window,vocab,logs;Z total,docs,slots,checksum;};
static_assert(sizeof(Header)==56);
static_assert(sizeof(ShortRow)==104);
struct ReadStream{
 std::ifstream input;unsigned int width;std::array<unsigned char,1<<18> b{};size_t a=0,n=0; std::array<unsigned char,9> pack{}; unsigned slot=4;
 ReadStream(const std::string& path,unsigned int width):input(path,std::ios::binary),width(width){guard(bool(input),"input open");guard(width==4||width==8||width==18,"input width");}
 bool get(Z& x){
   if(width==18){
    if(slot==4){input.read(reinterpret_cast<char*>(pack.data()),9);auto got=input.gcount();
      if(!got){guard(input.eof()&&!input.bad(),"packed eof");return false;}guard(got==9,"truncated packed18");slot=0;}
    unsigned bits=slot++*18,p=bits/8,shift=bits&7;
    x=((Z(pack[p])|(Z(pack[p+1])<<8)|(Z(pack[p+2])<<16))>>shift)&262143U;return true;
   }
  if(a==n){input.read(reinterpret_cast<char*>(b.data()),b.size());n=input.gcount();a=0;if(!n){guard(input.eof()&&!input.bad(),"input read");return false;}guard(n%width==0,"truncated record");}
  x=read_le(b.data()+a,width);a+=width;return true;
 }
};
void syncfile(const std::string& p){
 int f=open(p.c_str(),O_RDONLY);guard(f>=0,"open for fsync");int rc=fsync(f);close(f);guard(!rc,"fsync");
}
void safe_rename(const std::string&a,const std::string&b){
 guard(!fs::exists(b),"refuse overwrite");fs::rename(a,b);
 auto pr=fs::path(b).parent_path();guard(!pr.empty()||fs::is_directory("."),"bad parent");
 syncfile(pr.empty()?".":pr.string());
}
void secure_text(const std::string& p,const std::string& s,bool own_replace){
 auto tmp=p+".pending."+std::to_string(getpid());
 std::ofstream o(tmp,std::ios::trunc);o<<s;o.flush();guard(bool(o),"text write");o.close();
 if(own_replace)fs::rename(tmp,p);
 else safe_rename(tmp,p);
}
void add_blob(std::ostream&o,Z& h,const void* v,size_t n){
 o.write(static_cast<const char*>(v),n);guard(bool(o),"checkpoint write");h=update_hash(h,v,n);
}
void get_blob(std::istream&i,Z& h,void* v,size_t n){
 i.read(static_cast<char*>(v),n);guard(bool(i),"checkpoint read");h=update_hash(h,v,n);
}
Z export_ckpt(const std::string& path,const Model& m){
 std::string p=path+".pending."+std::to_string(getpid());
 Header h{};std::memcpy(h.magic,"CNTJ4K01",8);
 h.version=VERSION;h.window=WINDOW;h.vocab=m.vocab;h.logs=m.log_rows;h.total=m.total;h.docs=m.m.docs;h.slots=m.short_rows.size();
 auto hash=FNV_BASE;
 std::ofstream f(p,std::ios::binary|std::ios::trunc);guard(bool(f),"checkpoint open");
 f.write(reinterpret_cast<const char*>(&h),sizeof h);
 add_blob(f,hash,m.theta.data(),sizeof m.theta);add_blob(f,hash,&m.m,sizeof m.m);
 add_blob(f,hash,m.uni.data(),sizeof(Z)*m.uni.size());
 add_blob(f,hash,m.short_rows.data(),sizeof(ShortRow)*m.short_rows.size());
 h.checksum=hash;f.seekp(0);f.write(reinterpret_cast<const char*>(&h),sizeof h);
 f.flush();guard(bool(f),"checkpoint header write");f.close();syncfile(p);
 safe_rename(p,path);return hash;
}
std::unique_ptr<Model> import_ckpt(const std::string& path){
 std::ifstream f(path,std::ios::binary);
 Header h{};f.read(reinterpret_cast<char*>(&h),sizeof h);
 guard(bool(f)&&!std::memcmp(h.magic,"CNTJ4K01",8)&&h.version==VERSION&&h.window==WINDOW&&h.vocab>0&&h.vocab<=1000000&&h.logs>=8&&h.logs<=22&&h.slots==(Z(1)<<h.logs)&&h.docs>0&&h.total>=h.docs,"bad checkpoint header");
 Z want=sizeof(h)+32+sizeof(Metrics)+h.vocab*sizeof(Z)+h.slots*sizeof(ShortRow);
 guard(fs::file_size(path)==want,"wrong checkpoint bytes");
 auto m=std::make_unique<Model>(h.vocab,h.logs);Z sum=FNV_BASE;
 get_blob(f,sum,m->theta.data(),sizeof m->theta);get_blob(f,sum,&m->m,sizeof(Metrics));
 get_blob(f,sum,m->uni.data(),sizeof(Z)*m->uni.size());
 get_blob(f,sum,m->short_rows.data(),sizeof(ShortRow)*m->short_rows.size());
 guard(sum==h.checksum,"checkpoint checksum");
 Z total=0;for(Z c:m->uni){guard(c<=h.total-total,"bad unigram total");total+=c;}
 m->total=total;
 guard(total==h.total&&m->m.tokens==total&&m->m.docs==h.docs&&m->m.no_key_tokens>=h.docs,"bad persisted totals");
 for(size_t b=0;b<4;b++)guard(std::isfinite(m->theta[b])&&m->theta[b]>=-16.&&m->theta[b]<=4.&&m->m.exposed[b]<=total&&m->m.correct[b]<=m->m.matched[b]&&m->m.matched[b]==m->m.updates[b]&&m->m.matched[b]<=m->m.exposed[b],"bad learning fields");
 return m;
}
std::string receipt(const Model&m,Z want,const char* phase){
 std::ostringstream s;s<<std::setprecision(17);
 s<<"{\"state\":\""<<phase<<"\",\"schema\":\"CNTJ4K01\",\"context\":4096,\"tokens\":"<<m.m.tokens<<",\"target_tokens\":"<<want<<",\"documents_complete\":"<<m.m.docs
  <<",\"position1_local_training\":"<<(m.m.tokens?"true":"false")<<",\"local_short_updates\":"<<m.m.short_updates
  <<",\"no_key_first_tokens\":"<<m.m.no_key_tokens<<",\"positions_with_active_long\":"<<m.m.assimilated<<",\"history_index_evictions\":"<<m.m.history_evictions
  <<",\"train_local_bits\":"<<m.m.local_bits<<",\"train_joint_bits\":"<<m.m.joint_bits
  <<",\"bounded_surrogate_slots\":"<<m.short_rows.size()<<",\"bands\":[";
 for(U i=0;i<4;i++){
  if(i)s<<',';
  s<<"{\"min_distance\":"<<LO[i]<<",\"max_distance\":"<<HI[i]<<",\"exposed\":"<<m.m.exposed[i]<<",\"matched\":"<<m.m.matched[i]
   <<",\"correct\":"<<m.m.correct[i]<<",\"supervised_updates\":"<<m.m.updates[i]<<",\"sum_abs_raw_steps\":"<<m.m.l1_delta[i]
   <<",\"initial_log_weight\":"<<std::log(.04)<<",\"log_weight\":"<<m.theta[i]<<",\"weight\":"<<std::exp(m.theta[i])<<"}";
 }
 s<<"]}\n";return s.str();
}
void append_probe(std::ostream& out,const Prediction&r,Z global,Z pos,U x){
 out<<std::setprecision(17)<<"{\"token_index\":"<<global<<",\"document_tokens\":"<<pos<<",\"target\":"<<x
    <<",\"p_local\":"<<r.p0<<",\"p_joint\":"<<r.p<<",\"matches\":[";
 bool comma=false;for(U i=0;i<4;i++)if(r.h[i].distance){
  if(comma)out<<',';
  comma=true;
  out<<"{\"band\":"<<i<<",\"token\":"<<r.h[i].tok<<",\"distance\":"<<r.h[i].distance<<",\"weight\":"<<r.w[i]<<"}";
 }
 out<<"]}\n";
}
void span(Model&m,const std::string&t,const std::string&b,const std::string&ck,bool offsets,bool probing,bool features,Z max_expected,U step){
 Z file_bytes=fs::file_size(t);guard(file_bytes%9==0&&file_bytes,"empty/truncated packed18 tokens");
 Z N=file_bytes/9*4;guard(!max_expected||N==max_expected,"unexpected token count");
 if(features)guard(N<=1048576,"features is bounded to 1,048,576 tokens");
 ReadStream tokens(t,18),bounds(b,offsets?8:4);
 Z token=0, end=0, start=0;
 if(offsets)guard(bounds.get(end)&&end==0,"offsets must start at zero");
 const auto prog=ck+".progress.json";
 if(!probing)secure_text(prog,receipt(m,N,"fitting"),true);
 while(bounds.get(end)){
  Z len=0;
  if(offsets){guard(end>start&&end<=N,"bad document offset");len=end-start;}
  else {len=end;guard(len&&len<=N-start,"bad document length");}
  m.reset();
  Prediction last{};U x=0;
  for(Z i=0;i<len;i++){
   guard(tokens.get(token)&&token<m.vocab,"token outside vocabulary/input ends early");
   x=U(token);
   if(probing){
    if(features)append_probe(std::cout,m.predict(x),start+i,i+1,x);
    else if(i+1==len)last=m.predict(x);
    m.assimilate(x,false);
   }else{
    last=m.train(x);
    if(m.m.tokens==1||m.m.tokens==N||m.m.tokens%step==0)
     secure_text(prog,receipt(m,N,"fitting"),true);
   }
  }
  start+=len;
  if(probing){if(!features)append_probe(std::cout,last,start-1,len,x);}
  else m.m.docs++;
 }
 guard(start==N&&!tokens.get(token),"document boundaries must cover exact token file");
 if(!probing)guard(m.m.tokens==N&&m.total==N,"internal count disagreement");
}
int main(int argc,char**argv){
 try{
  umask(0077);
  const U endian=1;guard(*reinterpret_cast<const unsigned char*>(&endian)==1,"little-endian required");
  if(argc==3&&std::string(argv[1])=="--verify"){
   auto m=import_ckpt(argv[2]);std::cout<<receipt(*m,m->total,"verified");return 0;
  }
  bool features=argc>1&&std::string(argv[1])=="--features";
  bool probing=features||(argc>1&&std::string(argv[1])=="--probe");
  guard(argc>=(probing?5:4),"usage: train TOKENS DOC_LENGTHS CHECKPOINT [--offsets --vocab N --rows-log2 N --tokens N --progress-step N] | --verify CHECKPOINT | --probe CHECKPOINT TOKENS DOC_LENGTHS [--offsets]");
  std::string t=argv[probing?3:1], b=argv[probing?4:2], c=argv[probing?2:3];
  bool offsets=false;U v=201000,logs=18,step=PROGRESS_DEFAULT;Z expect=0;
  for(int i=probing?5:4;i<argc;i++){
   std::string arg=argv[i];
   if(arg=="--offsets"){offsets=true;continue;}
   guard(!probing&&i+1<argc,"bad flag");
   std::string raw=argv[++i];size_t consumed=0;Z x=std::stoull(raw,&consumed);
   guard(consumed==raw.size()&&!raw.empty()&&raw[0]!='-'&&x,"bad numeric flag");
   if(arg=="--tokens")expect=x;
   else if(arg=="--vocab"){guard(x<=1000000,"bad vocab");v=U(x);}
   else if(arg=="--rows-log2"){guard(x>=8&&x<=22,"bad rows log2");logs=U(x);}
   else if(arg=="--progress-step"){guard(x<=UINT32_MAX,"bad progress interval");step=U(x);}
   else guard(false,"unknown option");
  }
  if(probing){
   auto m=import_ckpt(c);span(*m,t,b,c,offsets,true,features,0,step);return 0;
  }
  guard(!fs::exists(c)&&!fs::exists(c+".receipt.json"),"existing checkpoint/receipt");
  auto m=std::make_unique<Model>(v,logs);
  span(*m,t,b,c,offsets,false,false,expect,step);
  export_ckpt(c,*m);
  auto verified=import_ckpt(c);guard(verified->m.tokens==m->m.tokens&&verified->theta==m->theta,"reopen disagreement");
  auto result=receipt(*verified,verified->total,"verified");
  secure_text(c+".receipt.json",result,false);secure_text(c+".progress.json",result,true);
  std::cout<<result;return 0;
 }catch(const std::exception& e){std::cerr<<"error: "<<e.what()<<"\n";return 2;}
}
