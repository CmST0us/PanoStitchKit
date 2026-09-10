#include "panostitchkit/edge_compensation.hpp"
#include "fixtures/high_precision_area_fixture.hpp"
#include "fixtures/high_precision_compensation_golden.hpp"
#include <mach-o/dyld.h>
#include <iostream>
#include <stdexcept>
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void noPrivate(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","ml_fis","libdInfer","DualStitcher","libMNN","openmcv2"})require(p.find(name)==std::string::npos,"Private runtime loaded");}}
int main()try{
 noPrivate();std::size_t index=0;
 for(unsigned w:{3840,6000,7680}){
  panostitchkit::DjiAiCompensationAnalyzer analyzer;auto status=analyzer.initialize(w,w/10,0);require(bool(status),"Initialization failed");
  for(unsigned frame=0;frame<2;++frame){auto a=hp_area_fixture::input(w,w/10,true,frame),b=hp_area_fixture::input(w,w/10,true,frame+1);auto beforeA=a.bytes,beforeB=b.bytes;
   auto result=analyzer.processForRender(a.view(),b.view(),false);if(!result)throw std::runtime_error(result.status().message);
   const auto& c=result.value().cylinder_cpst;require(c.valid&&c.edge_ext_alpha_h==0,"Unexpected exported edge compensation");
   require(c.ext_alpha_h==int(w==3840?200:w==6000?312:400),"Native cap extent mismatch");
   const std::vector<float>* values[]={&c.y00,&c.cr00,&c.cb00,&c.y01,&c.cr01,&c.cb01,&c.alpha00,&c.alpha01,&c.mean_gray00,&c.mean_gray01};
   for(auto valuesPtr:values){std::uint64_t hash=14695981039346656037ULL;auto bytes=reinterpret_cast<const unsigned char*>(valuesPtr->data());for(std::size_t i=0;i<valuesPtr->size()*4;++i)hash=(hash^bytes[i])*1099511628211ULL;require(hash==hp_compensation_fixture::hashes[index++],"Original full helper CPST mismatch");}
   require(a.bytes==beforeA&&b.bytes==beforeB,"Analyzer modified full-size Warp images");require(analyzer.frameCount()==frame+1,"History not advanced");noPrivate();
  }
 }
 require(index==sizeof(hp_compensation_fixture::hashes)/sizeof(std::uint64_t),"Golden coverage incomplete");
 std::cout<<"Full native helper CPST goldens reproduced without private runtime\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
