#define main counts_training_main
#include "../build6200/main18.cc"
#undef main
int main(int argc,char** argv){
 try{
  guard(argc==2,"expected checkpoint");
  auto m=import_ckpt(argv[1]);
  guard(m->total==6200000000ULL&&m->vocab==201000,"expected production checkpoint");
  std::string line;
  while(std::getline(std::cin,line)){
   std::istringstream in(line);char op=0;in>>op;
   if(op=='R'){m->reset();std::cout<<"ready"<<std::endl;continue;}
   if(op=='A'||op=='N'){
    U x=0;size_t n=0;
    while(in>>x){guard(x<m->vocab&&++n<=4096,"invalid assimilation");m->assimilate(x,false);}
    guard(in.eof(),"invalid id");
    if(op=='A'){std::cout<<"ready"<<std::endl;continue;}
   }else guard(op=='P',"bad command");
   const auto y=m->predict(0);
   std::cout<<std::setprecision(17);
   for(size_t i=0;i<4;i++)if(y.h[i].distance)std::cout<<y.h[i].tok<<" "<<y.w[i]<<" "<<y.h[i].distance<<" ";
   std::cout<<std::endl;
  }
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
