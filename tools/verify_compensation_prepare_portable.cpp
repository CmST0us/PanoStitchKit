#include "../src/internal/compensation_prepare_portable.hpp"
#include "../tests/compensation_prepare_fixture.hpp"
#include "../tests/compensation_prepare_golden.hpp"
#include <iostream>
#include <stdexcept>
int main()try{
 using namespace panostitchkit;using namespace compensation_prepare_fixture;
 unsigned passed=0,failed=0;
 {
  auto image=input(17,31,0,0,PixelFormat::rgba8);
  for(const auto& p:std::vector<std::array<unsigned,4>>{{31,1,17,31},{0,0,17,31},{0,32,17,31},{0,1,0,31},{0,1,17,0},{0,1,16385,31}}){
   auto invalid=internal::prepareCompensationPortable(image.view(),image.view(),p[0],p[1],p[2],p[3]);
   if(invalid || invalid.status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Invalid crop geometry accepted");
  }
  if(internal::prepareCompensationPortable({},image.view(),0,1,17,31))throw std::runtime_error("Empty image accepted");
 }

 for(unsigned shape=0;shape<6;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=input(widths[shape],heights[shape],0,trial,pf),b=input(widths[shape],heights[shape],1,trial,pf);
  auto oldA=a.pixels,oldB=b.pixels;
  unsigned top=trial==0?0:(heights[shape]-1)*trial/4,roi=heights[shape]-top;if(trial==3)roi=1;
  auto r=internal::prepareCompensationPortable(a.view(),b.view(),top,roi,outputWidths[shape],outputHeights[shape]);
  if(!r)throw std::runtime_error(r.status().message);
  if(oldA!=a.pixels || oldB!=b.pixels)throw std::runtime_error("Input/padding changed");
  if(hash(r.value())==hashes[shape][fmt][trial]){++passed;continue;}
  ++failed;std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" mismatch=1"<<std::endl;
#ifdef __APPLE__
  auto native=prepareDjiCompensationImages(a.view(),b.view(),top,roi,outputWidths[shape],outputHeights[shape]);
  if(!native)throw std::runtime_error(native.status().message);
  for(unsigned eye=0;eye<2;++eye){std::size_t crop=0,blur=0;
   for(std::size_t i=0;i<r.value().cropped[eye].pixels.size();++i){crop+=r.value().cropped[eye].pixels[i]!=native.value().cropped[eye].pixels[i];blur+=r.value().statistics[eye].pixels[i]!=native.value().statistics[eye].pixels[i];}
   unsigned shown=0;for(std::size_t i=0;i<r.value().cropped[eye].pixels.size() && shown<4;++i)if(r.value().cropped[eye].pixels[i]!=native.value().cropped[eye].pixels[i]){
    std::cout<<"x="<<(i/4)%outputWidths[shape]<<" y="<<(i/4)/outputWidths[shape]<<" c="<<i%4<<" expected="<<unsigned(native.value().cropped[eye].pixels[i])<<" actual="<<unsigned(r.value().cropped[eye].pixels[i])<<std::endl;++shown;
   }
   std::cout<<"eye="<<eye<<" cropped_diff="<<crop<<" statistics_diff="<<blur<<std::endl;
  }
#endif
 }
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
