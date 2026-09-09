// Self-contained mathematical inputs: no captured fixtures or reference hashes.
#include "../src/internal/compensation_histogram_portable.hpp"
#include "../src/internal/compensation_color_portable.hpp"
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 if(argc<2 || argc>3)throw std::runtime_error("Pass NEW_OUTPUT [--metal]");
 const bool metal=argc==3 && std::string(argv[2])=="--metal";
 if(argc==3 && !metal)throw std::runtime_error("Unknown option");
#ifndef __APPLE__
 if(metal)throw std::runtime_error("Metal comparison is local-only");
#endif
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output already exists");
 std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 auto write=[&](const auto& values){out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(values[0]));};
 const unsigned widths[]={1,17,65,257,480,960},heights[]={1,19,47,96,129,193};
 for(unsigned trial=0;trial<24;++trial){
  const unsigned w=widths[trial%6],h=heights[trial%6];
  Image images[2];std::uint32_t state=0x74381925u+trial;
  auto random=[&]{state^=state<<13;state^=state>>17;state^=state<<5;return state;};
  for(unsigned eye=0;eye<2;++eye){auto& image=images[eye];image.width=w;image.height=h;
   image.format=trial%2?PixelFormat::bgra8:PixelFormat::rgba8;image.row_stride=w*4+20;
   image.pixels.resize(image.row_stride*h,0xa5);
   for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x){
    auto* p=image.pixels.data()+y*image.row_stride+x*4;
    for(unsigned c=0;c<3;++c)p[c]=random()&255;
    // Fully opaque, boundary alpha values, and a contiguous overlap band.
    p[3]=trial<6?255:(trial<12?std::uint8_t(250+random()%6):
     (eye?(y>=h/4?255:0):(y<h*3/4?255:0)));
   }
  }
  const float masked=trial%3==0?0.f:(trial%3==1?0.6f:1.f);
  const float valid=trial%4==0?1.f:0.15f;
#ifdef __APPLE__
  auto result=internal::collectCompensationHistogramPortable(images[0].view(),images[1].view(),masked,valid);
#else
  auto result=collectDjiCompensationHistogram(images[0].view(),images[1].view(),masked,valid);
#endif
#ifdef __APPLE__
  if(metal)result=collectDjiCompensationHistogram(images[0].view(),images[1].view(),masked,valid);
#endif
  if(!result)throw std::runtime_error(result.status().message);
  const auto& r=result.value();write(r.comparison.pixels);write(r.valid_left);write(r.valid_right);
  write(r.matches);write(r.histogram);write(r.gray);
  DjiCompensationGrayStatistics gray;DjiCompensationBlocks blocks;blocks.column_blocks.resize(w);
  for(unsigned x=0;x<w;++x)blocks.column_blocks[x]=x%64;
  for(unsigned block=0;block<64;++block){
   const float values[]={0.75f,0.99f,block%3==0?0.3f:0.2f,0.f};
   for(unsigned plane=0;plane<4;++plane)std::memcpy(&gray.metadata[128+plane*64+block],&values[plane],4);
   gray.metadata[384+block]=block%7==0?4:0;
  }
#ifdef __APPLE__
  auto color=internal::collectCompensationColorPortable(images[0].view(),images[1].view(),r,gray,blocks);
#else
  auto color=collectDjiCompensationColorStatistics(images[0].view(),images[1].view(),r,gray,blocks);
#endif
#ifdef __APPLE__
  if(metal)color=collectDjiCompensationColorStatistics(images[0].view(),images[1].view(),r,gray,blocks);
#endif
  if(!color)throw std::runtime_error(color.status().message);
  write(color.value().counts);write(color.value().y);write(color.value().cr);write(color.value().cb);
 }
 out.close();if(!out)throw std::runtime_error("Output write failed");
 std::cout<<"mathematical_cases=24 complete=1"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
