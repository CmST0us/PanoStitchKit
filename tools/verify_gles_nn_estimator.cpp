#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "../tests/pis_flow_ai_pack_fixture.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 const bool sequence=argc==3 && std::string(argv[2])=="--sequence";
 if(argc!=2 && !sequence)throw std::runtime_error("Pass encrypted model directory [--sequence]");
 auto require=[](bool value,const char* message){if(!value)throw std::runtime_error(message);};
 DjiAiFlowEstimator cpu,gpu;
 auto status=cpu.initialize(argv[1],DjiCoreMlComputeUnits::all,480,48,960,96);if(!status)throw std::runtime_error(status.message);
 status=gpu.initialize(argv[1],DjiCoreMlComputeUnits::cpu_only,480,48,960,96,DjiAiInferenceBackend::opengl_es);
 require(!status && status.code==ErrorCode::unsupported && !gpu.ready(),"Wrong compute policy accepted");
 status=gpu.initialize(argv[1],DjiCoreMlComputeUnits::all,480,48,960,96,static_cast<DjiAiInferenceBackend>(99));
 require(!status && status.code==ErrorCode::invalid_argument && !gpu.ready(),"Invalid backend accepted");
 status=gpu.initialize(argv[1],DjiCoreMlComputeUnits::all,480,48,960,96,DjiAiInferenceBackend::opengl_es);if(!status)throw std::runtime_error(status.message);
 auto a=ai_pack_fixture::input(0,PixelFormat::bgra8),b=ai_pack_fixture::input(1,PixelFormat::bgra8);
 DjiAiFlowFrame saved;
 auto equal=[&](const DjiAiFlowFrame& x,const DjiAiFlowFrame& y){
  auto bits=[](const std::vector<float>& a,const std::vector<float>& b){return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*4)==0;};
  if(x.flow.values.size()==y.flow.values.size())for(std::size_t i=0;i<x.flow.values.size();++i){
   std::uint32_t a,b;std::memcpy(&a,&x.flow.values[i],4);std::memcpy(&b,&y.flow.values[i],4);
   if(a!=b){std::cerr<<"flow_index="<<i<<" expected_bits="<<a<<" actual_bits="<<b<<std::endl;break;}
  }
  require(x.flow.width==y.flow.width && x.flow.height==y.flow.height && x.flow.row_stride==y.flow.row_stride && bits(x.flow.values,y.flow.values),"Estimator flow bits differ");
  require(x.seam.cost_width==y.seam.cost_width && x.seam.cost_height==y.seam.cost_height && bits(x.seam.cost,y.seam.cost) && x.seam.seam_y==y.seam.seam_y && x.render_seam==y.render_seam,"Estimator seam differs");
 };
 for(unsigned frame=0;frame<(sequence?6u:2u);++frame){
  // First two frames reproduce the static-history regression; later frames
  // exercise motion with distinct per-eye changes, followed by an exact repeat.
  a=ai_pack_fixture::input(0,PixelFormat::bgra8);b=ai_pack_fixture::input(1,PixelFormat::bgra8);
  if(frame>=2){
   const unsigned phase=frame==5?4:frame;
   for(unsigned eye=0;eye<2;++eye){
    auto& image=eye?b:a;
    for(std::size_t y=0;y<image.height;++y)for(std::size_t x=0;x<image.width;++x)
     for(unsigned c=0;c<3;++c){
      auto& value=image.pixels[y*image.row_stride+x*4+c];
      value=std::uint8_t(value+phase*(eye+1)*((x/17+y/7+c*11)%53));
     }
   }
  }
  auto reference=cpu.process(a.view(),b.view()),result=gpu.process(a.view(),b.view());
  if(!reference)throw std::runtime_error(reference.status().message);if(!result)throw std::runtime_error(result.status().message);
  equal(reference.value(),result.value());if(frame==0)saved=result.value();
  require(cpu.frameCount()==frame+1 && gpu.frameCount()==frame+1,"Temporal count differs");
  require(!gpu.process({},{} ) && gpu.frameCount()==frame+1,"Input error changed history");
  std::cout<<"frame="<<frame<<" flow_and_seam_bits_equal=1"<<std::endl;
 }
 gpu.resetTemporalState();require(gpu.ready() && gpu.frameCount()==0,"Temporal reset unloaded model");
 a=ai_pack_fixture::input(0,PixelFormat::bgra8);b=ai_pack_fixture::input(1,PixelFormat::bgra8);
 auto replay=gpu.process(a.view(),b.view());if(!replay)throw std::runtime_error(replay.status().message);equal(saved,replay.value());
 gpu.reset();cpu.reset();require(!gpu.ready() && gpu.frameCount()==0,"Reset failed");
 std::cout<<"estimator_gpu_route=passed reset_replay=passed"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
