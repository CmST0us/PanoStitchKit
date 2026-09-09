#include "../src/gpu_compute_backend.hpp"
#include "../tests/ai_warp_fixture.hpp"
#include "../tests/ai_warp_golden.hpp"
#include <iostream>
#include <stdexcept>
#include <filesystem>
#include <fstream>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 bool native=false,manual_flow=false;std::filesystem::path directory;
 for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--native")native=true;else if(arg=="--manual-flow")manual_flow=true;else if(arg=="--output" && i+1<argc)directory=argv[++i];else throw std::runtime_error("Invalid arguments");}
 if(!directory.empty()){if(std::filesystem::exists(directory))throw std::runtime_error("Output exists");std::filesystem::create_directories(directory);}
 std::unique_ptr<internal::GpuComputeBackendImpl> backend;
 if(!native){auto created=internal::createGlesComputeBackend();if(!created)throw std::runtime_error(created.status().message);backend=std::move(created.value());}
 unsigned passed=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto w=ai_warp_fixture::widths[shape],h=ai_warp_fixture::heights[shape];auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=ai_temporal_fixture::image(w,h,0,trial,pf),b=ai_temporal_fixture::image(w,h,1,trial,pf);
  auto flow=ai_warp_fixture::flow(trial);auto thresholds=ai_warp_fixture::threshold(w,trial);
  const float sx=trial==3?-7.0f:float(w)/480.0f,sy=trial==3?9.0f:float(h)/48.0f;
  auto result=native?warpDjiAiImages(a.view(),b.view(),flow,thresholds,w,h,sx,sy):backend->aiWarp(a.view(),b.view(),flow,thresholds,w,h,sx,sy,manual_flow);
  if(!result)throw std::runtime_error(result.status().message);
  for(unsigned eye=0;eye<2;++eye){auto hash=ai_warp_fixture::hash(result.value()[eye]);bool match=hash==ai_warp_fixture::hashes[shape][fmt][trial][eye];passed+=match;
   if(native && !match)throw std::runtime_error("Native warp hash changed; reference invalid");
   if(!directory.empty()){const auto name=std::to_string(shape)+"-"+std::to_string(fmt)+"-"+std::to_string(trial)+"-"+std::to_string(eye)+".rgba";
    std::ofstream file(directory/name,std::ios::binary);const auto& bytes=result.value()[eye].pixels;if(!file.write(reinterpret_cast<const char*>(bytes.data()),bytes.size()))throw std::runtime_error("Output write failed");}
   std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" eye="<<eye<<" hash="<<std::hex<<hash<<std::dec<<" match="<<match<<'\n';}
 }
 std::cout<<"warp_matches="<<passed<<" total=48\n";return passed==48?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
