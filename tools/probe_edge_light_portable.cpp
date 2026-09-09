// Mathematical inputs generated here; no captured inputs or reference hashes.
#include "../src/internal/edge_light_portable.hpp"
#include <fstream>
#include <cstring>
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
 const unsigned shapes[][2]={{1,1},{17,9},{256,257},{961,197},{1920,384},{32,16384}};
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
  b.format=PixelFormat::rgba8;
  std::vector<std::int32_t> left(a.width),right(a.width);
  for(unsigned x=0;x<a.width;++x){left[x]=trial==0?int(a.height):int((std::uint64_t(x*13+7)% (a.height+1)));right[x]=trial<2?int(a.height):int((std::uint64_t(x*29+11)%(a.height+1)));}
  auto oldA=a.pixels,oldB=b.pixels;unsigned eye=trial%2;
#ifdef __APPLE__
  auto r=internal::collectEdgeLightPortable(a.view(),b.view(),left,right,eye);
#else
  auto r=collectDjiEdgeCompensationLightStatistics(a.view(),b.view(),left,right,eye);
#endif
  if(!r)throw std::runtime_error(r.status().message);
#ifdef __APPLE__
  if(metal){auto ref=collectDjiEdgeCompensationLightStatistics(a.view(),b.view(),left,right,eye);
   if(!ref)throw std::runtime_error(ref.status().message);
   auto equal=[](const auto& a,const auto& b){return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(a[0]))==0;};
   if(!equal(ref.value().curves[0],r.value().curves[0]) || !equal(ref.value().curves[1],r.value().curves[1]) || !equal(ref.value().infos,r.value().infos) || ref.value().histogram!=r.value().histogram)
   {
    for(unsigned i=0;i<r.value().infos.size();++i)if(r.value().infos[i]!=ref.value().infos[i]){std::cerr<<"info="<<i<<" actual="<<r.value().infos[i]<<" expected="<<ref.value().infos[i]<<"\n";break;}
    for(unsigned i=0;i<r.value().curves[0].size();++i)if(r.value().curves[0][i]!=ref.value().curves[0][i]){std::cerr<<"curve="<<i<<" actual="<<std::hexfloat<<r.value().curves[0][i]<<" expected="<<ref.value().curves[0][i]<<std::defaultfloat<<"\n";break;}
    throw std::runtime_error("Metal comparison failed case="+std::to_string(cases));
   }
   r=std::move(ref);
  }
#endif
  if(a.pixels!=oldA || b.pixels!=oldB)throw std::runtime_error("Input/padding changed");
  auto write=[&](const auto& values){auto n=values.size()*sizeof(values[0]);out.write(reinterpret_cast<const char*>(values.data()),n);bytes+=n;};
  write(r.value().curves[0]);write(r.value().curves[1]);write(r.value().histogram);write(r.value().infos);
  ++cases;
 }
 out.close();if(!out)throw std::runtime_error("Write failed");
 std::cout<<"cases="<<cases<<" bytes="<<bytes<<" all_passed=1\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
