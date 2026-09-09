// Independent mathematical images; no captured inputs or native reference hashes.
#include "../src/internal/compensation_correct_portable.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 bool metal=argc==3 && std::string(argv[2])=="--metal";
 if(argc!=2&&!metal)throw std::runtime_error("Pass NEW_OUTPUT [--metal]");
#ifndef __APPLE__
 if(metal)throw std::runtime_error("Metal comparison is local-only");
#endif
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 const unsigned shapes[][2]={{53,1},{1,2},{17,31},{53,2},{1024,39},{1024,40},{8192,129},{16384,65},{33,16384}};
 unsigned cases=0;std::size_t bytes=0;
 for(auto& shape:shapes)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<3;++trial){
  Image a;a.width=shape[0];a.height=shape[1];a.row_stride=a.width*4+12;a.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;a.pixels.resize(a.row_stride*a.height,0xa5);Image b=a;
  std::uint32_t random=0x5137bd92u+trial;
  for(auto* im:{&a,&b})for(unsigned y=0;y<im->height;++y)for(unsigned x=0;x<im->width;++x){auto* p=im->pixels.data()+y*im->row_stride+x*4;
   for(unsigned k=0;k<3;++k){random^=random<<13;random^=random>>17;random^=random<<5;p[k]=random&255;}p[3]=trial==0?255:250+(x+y)%6;}
  DjiAiCompensation c;for(unsigned eye=0;eye<2;++eye){c.vertical_alpha[eye].resize(a.height);c.horizontal_factors[eye].resize(a.width*4,1);c.edge_gains[eye].resize(a.width*3);
   for(unsigned y=0;y<a.height;++y)c.vertical_alpha[eye][y]=trial==0?0:float(y)/a.height;
   for(unsigned x=0;x<a.width;++x)for(unsigned k=0;k<3;++k){c.horizontal_factors[eye][x*4+k]=trial==2?.7f+float((x+k)%7)*.1f:1.f;c.edge_gains[eye][x*3+k]=trial?float(int((x+k+eye)%11)-5)*.01f:0;}}

  if(cases==0){
   auto reject=[&](ConstImageView image,const DjiAiCompensation& gains,int device){auto r=internal::correctCompensationPortable(image,b.view(),gains,device);if(r||r.status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Invalid correction input accepted");};
   reject({},c,1);reject(a.view(),c,0);auto invalid=c;invalid.vertical_alpha[0].clear();reject(a.view(),invalid,1);
   invalid=c;invalid.vertical_alpha[0][0]=1.1f;reject(a.view(),invalid,1);invalid=c;invalid.edge_gains[1].pop_back();reject(a.view(),invalid,1);
  }
  auto oldA=a.pixels,oldB=b.pixels;
#ifdef __APPLE__
  auto r=internal::correctCompensationPortable(a.view(),b.view(),c,trial%2+1);
#else
  auto r=correctDjiAiSeamImages(a.view(),b.view(),c,trial%2+1);
#endif
  if(!r)throw std::runtime_error(r.status().message);
#ifdef __APPLE__
  if(metal){auto ref=correctDjiAiSeamImages(a.view(),b.view(),c,trial%2+1);if(!ref)throw std::runtime_error(ref.status().message);
   for(unsigned eye=0;eye<2;++eye)if(r.value()[eye].pixels!=ref.value()[eye].pixels)throw std::runtime_error("Metal mismatch");
   r=std::move(ref);}
#endif
  if(a.pixels!=oldA||b.pixels!=oldB)throw std::runtime_error("Input/padding changed");
  for(auto& image:r.value()){out.write(reinterpret_cast<const char*>(image.pixels.data()),image.pixels.size());bytes+=image.pixels.size();}
  ++cases;
 }
 out.close();if(!out)throw std::runtime_error("Write failed");std::cout<<"cases="<<cases<<" bytes="<<bytes<<" passed=1"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
