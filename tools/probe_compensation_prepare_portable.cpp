// Independently generated mathematical inputs; no original captures or reference hashes.
#include "../src/internal/compensation_prepare_portable.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 const bool metal=argc==3 && std::string(argv[2])=="--metal";
 if(argc!=2 && !metal)throw std::runtime_error("Pass NEW_OUTPUT [--metal]");
#ifndef __APPLE__
 if(metal)throw std::runtime_error("Metal reference is local-only");
#endif
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 const unsigned shapes[][4]={{1,1,3,5},{13,23,19,11},{259,131,127,65},{961,197,481,99},{2048,137,1024,67},{3840,257,1920,129}};
 unsigned cases=0,failed=0;std::size_t bytes=0;
 for(unsigned shape=0;shape<6;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<3;++trial){
  const auto& size=shapes[shape];Image inputs[2];std::uint32_t state=0x6397a12bu+trial;
  for(auto& image:inputs){image.width=size[0];image.height=size[1];image.row_stride=image.width*4+12;
   image.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;image.pixels.resize(image.row_stride*image.height,0xa5);
   for(unsigned y=0;y<image.height;++y)for(unsigned x=0;x<image.width*4;++x){state^=state<<13;state^=state>>17;state^=state<<5;image.pixels[y*image.row_stride+x]=state&255;}
  }
  const unsigned top=trial?(size[1]-1)/4:0,roi=trial==2?1:size[1]-top;
#ifdef __APPLE__
  auto actual=internal::prepareCompensationPortable(inputs[0].view(),inputs[1].view(),top,roi,size[2],size[3]);
#else
  auto actual=prepareDjiCompensationImages(inputs[0].view(),inputs[1].view(),top,roi,size[2],size[3]);
#endif
  if(!actual)throw std::runtime_error(actual.status().message);
#ifdef __APPLE__
  if(metal){
   auto reference=prepareDjiCompensationImages(inputs[0].view(),inputs[1].view(),top,roi,size[2],size[3]);
   if(!reference)throw std::runtime_error(reference.status().message);
   std::size_t crop=0,blur=0;
   for(unsigned eye=0;eye<2;++eye)for(std::size_t i=0;i<actual.value().cropped[eye].pixels.size();++i){
    crop+=actual.value().cropped[eye].pixels[i]!=reference.value().cropped[eye].pixels[i];
    blur+=actual.value().statistics[eye].pixels[i]!=reference.value().statistics[eye].pixels[i];
   }
   if(crop||blur){++failed;std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" crop_diff="<<crop<<" blur_diff="<<blur<<std::endl;}
   actual=std::move(reference);
  }
#endif
  for(const auto* pair:{&actual.value().cropped,&actual.value().statistics})for(const auto& image:*pair){out.write(reinterpret_cast<const char*>(image.pixels.data()),image.pixels.size());bytes+=image.pixels.size();}
  ++cases;
 }
 out.close();if(!out)throw std::runtime_error("Write failed");std::cout<<"cases="<<cases<<" bytes="<<bytes<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
