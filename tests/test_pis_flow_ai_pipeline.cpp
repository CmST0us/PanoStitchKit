#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "fixtures/dynamic_seam_fixture.hpp"
#include "fixtures/dynamic_seam_1211_golden.hpp"
#include "fixtures/pis_flow_ai_temporal_fixture.hpp"
#include "fixtures/ai_pipeline_golden.hpp"
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <mach-o/dyld.h>
#include <string>
namespace {
void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}
template<class T>std::uint64_t hash(const std::vector<T>& v){std::uint64_t h=1469598103934665603ULL;auto*p=reinterpret_cast<const unsigned char*>(v.data());for(std::size_t i=0;i<v.size()*sizeof(T);++i)h=(h^p[i])*1099511628211ULL;return h;}
}
int main()try{
 using namespace panostitchkit;
 DjiAiFlowPostprocessor processor;
 DjiAiPreparedImages images;
 DjiPisFlowAiModelOutput model;
 std::vector<std::uint8_t> masks[2];for(auto&mask:masks)mask.resize(480*48);
 FlowField*fields[]={&model.first_to_second,&model.second_to_first};
 for(auto*field:fields){field->width=480;field->height=48;field->row_stride=960;field->values.resize(480*48*2);}
 DjiAiFlowFrame saved;
 for(unsigned run=0;run<4;++run){
  const unsigned fixture=run==0?0:1,index=run==0?0:run==2?2:1;
  if(run==1||run==3)processor.reset();
  dynamic_seam_fixture::fillFixture(&fields[0]->values,&fields[1]->values,&masks[0],&masks[1],480,48,fixture);
  for(unsigned eye=0;eye<2;++eye){
   images.motion[eye]=ai_temporal_fixture::image(480,48,eye,run==2?2:1,PixelFormat::rgba8);
   images.seam[eye]=images.motion[eye];
   for(unsigned y=0;y<48;++y)for(unsigned x=0;x<480;++x)images.seam[eye].pixels[y*images.seam[eye].row_stride+x*4+3]=masks[eye][y*480+x];
  }
  auto result=processor.process(images,model,1920,192);require(result.ok(),"Postprocessing failed");
  require(hash(result.value().seam.seam_y)==dynamic_seam_fixture::hashes[index][0]&&hash(result.value().seam.cost)==dynamic_seam_fixture::hashes[index][1],"Integrated seam differs from native golden");
  require(result.value().flow.width==480&&result.value().flow.height==48&&result.value().render_seam.size()==1920,"Output geometry mismatch");
  for(float v:result.value().flow.values)require(std::isfinite(v),"Nonfinite final flow");
  if(run==0)for(float v:result.value().flow.values)require(v==0,"Zero flow changed");
  if(run==1)saved=result.value();
  if(run==3)require(result.value().flow.values==saved.flow.values&&result.value().render_seam==saved.render_seam,"Reset did not reproduce first frame");
 }
 const auto count=processor.frameCount();
 require(!processor.process(images,model,0,192)&&processor.frameCount()==count,"Invalid request advanced history");
 processor.reset();
 for(unsigned eye=0;eye<2;++eye)images.motion[eye]=ai_temporal_fixture::image(601,60,eye,1,PixelFormat::rgba8);
 auto resized=processor.process(images,model,7680,768);require(resized.ok()&&resized.value().flow.width==601&&resized.value().flow.height==60,"Resized flow route failed");
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt){
  const auto w=ai_pipeline_fixture::widths[shape],h=ai_pipeline_fixture::heights[shape];
  const auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  DjiAiFlowPostprocessor clip;
  for(unsigned frame=0;frame<4;++frame){
   DjiAiPreparedImages prepared;
   for(unsigned eye=0;eye<2;++eye){prepared.motion[eye]=ai_temporal_fixture::image(w,h,eye,frame,pf);prepared.seam[eye]=ai_temporal_fixture::image(480,48,eye,frame,pf);}
   DjiPisFlowAiModelOutput input{ai_temporal_fixture::bidirectional(480,48,frame,0),ai_temporal_fixture::bidirectional(480,48,frame,1)};
   auto result=clip.process(prepared,input,7680,768);require(result.ok(),"Golden pipeline failed");
   require(ai_temporal_fixture::hash(result.value().flow.values)==ai_pipeline_fixture::hashes[shape][fmt][frame],"Native combined final flow changed");
   require(clip.frameCount()==frame+1,"Unexpected frame count");
  }
 }
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
 std::cout<<"AI postprocessor: 24 native combined flow goldens, native seam goldens, reset, validation, resize route, no private runtime passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
