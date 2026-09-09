// Mathematical inputs generated here; no captured inputs or reference hashes.
#include "../src/internal/edge_mask_portable.hpp"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char** argv)try{
 using namespace panostitchkit;
 bool metal=argc==3 && std::string(argv[2])=="--metal";
 if(argc!=2 && !metal)throw std::runtime_error("Pass NEW_OUTPUT [--metal]");
#ifndef __APPLE__
 if(metal)throw std::runtime_error("Metal reference is local-only");
#endif
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 std::ofstream out(argv[1],std::ios::binary);if(!out)throw std::runtime_error("Cannot create output");
 const unsigned shapes[][2]={{32,1},{33,257},{256,256},{961,197},{1920,384},{32,16384}};
 unsigned cases=0;std::size_t bytes=0;
 for(auto& shape:shapes)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  Image a,b;a.width=shape[0];a.height=shape[1];a.row_stride=a.width*4+20;
  a.format=fmt?PixelFormat::bgra8:PixelFormat::rgba8;a.pixels.resize(a.row_stride*a.height,0xa5);b=a;
  std::uint32_t state=0xb92e1375u+trial;
  for(unsigned y=0;y<a.height;++y)for(unsigned x=0;x<a.width;++x){
   auto* p=a.pixels.data()+y*a.row_stride+x*4;auto* q=b.pixels.data()+y*b.row_stride+x*4;
   for(unsigned c=0;c<3;++c){state^=state<<13;state^=state>>17;state^=state<<5;
    p[c]=trial==3?x%256:state&255;q[c]=trial==3?y%256:(trial==2?(p[c]+20)%256:(state>>16)&255);}
   p[3]=trial==0?255:250+(x+y)%6;q[3]=trial==0?255:250+(x+2*y)%6;
  }
  auto oldA=a.pixels,oldB=b.pixels;float threshold=trial==0?0:trial==1?1:trial==2?.08f:.5f;
#ifdef __APPLE__
  auto r=internal::collectEdgeMaskPortable(a.view(),b.view(),threshold);
#else
  auto r=collectDjiEdgeCompensationMaskStatistics(a.view(),b.view(),threshold);
#endif
  if(!r)throw std::runtime_error(r.status().message);
#ifdef __APPLE__
  if(metal){auto ref=collectDjiEdgeCompensationMaskStatistics(a.view(),b.view(),threshold);
   if(!ref)throw std::runtime_error(ref.status().message);
   if(ref.value().mask.pixels!=r.value().mask.pixels || ref.value().columns!=r.value().columns)
    throw std::runtime_error("Metal comparison failed case="+std::to_string(cases));
   r=std::move(ref);
  }
#endif
  if(a.pixels!=oldA || b.pixels!=oldB)throw std::runtime_error("Input/padding changed");
  auto write=[&](const void* p,std::size_t n){out.write(static_cast<const char*>(p),n);bytes+=n;};
  write(r.value().mask.pixels.data(),r.value().mask.pixels.size());
  for(auto& c:r.value().columns)write(c.data(),c.size()*sizeof(c[0]));
  ++cases;
 }
 out.close();if(!out)throw std::runtime_error("Write failed");
 std::cout<<"cases="<<cases<<" bytes="<<bytes<<" all_passed=1\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
