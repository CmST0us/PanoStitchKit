#include "../src/internal/edge_mask_portable.hpp"
#include "../tests/edge_compensation_mask_fixture.hpp"
#include "../tests/edge_compensation_mask_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
int main()try{
 using namespace panostitchkit;using namespace edge_compensation_mask_fixture;
 unsigned passed=0;
 for(unsigned shape=0;shape<5;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial){
  auto a=input(shape,0,trial,fmt),b=input(shape,1,trial,fmt);
  auto oldA=a.pixels,oldB=b.pixels;
  auto r=internal::collectEdgeMaskPortable(a.view(),b.view(),trial==0?0:trial==1?1:.08f);
  if(!r)throw std::runtime_error(r.status().message);
  if(hash(r.value())!=hashes[shape][fmt][trial])throw std::runtime_error("Native edge mask mismatch");
  if(a.pixels!=oldA || b.pixels!=oldB)throw std::runtime_error("Input/padding modified");
  ++passed;
 }
 auto a=input(0,0,0,0);auto v=a.view();
 auto reject=[&](ConstImageView b,float t){auto r=internal::collectEdgeMaskPortable(v,b,t);
  if(r || r.status().code!=ErrorCode::invalid_argument)throw std::runtime_error("Invalid mask input accepted");};
 reject({},.08f);reject(v,-1);reject(v,1.01f);reject(v,std::numeric_limits<float>::quiet_NaN());
 reject(v,std::numeric_limits<float>::infinity());
 auto b=v;b.width=31;reject(b,.08f);b=v;b.format=PixelFormat::bgra8;reject(b,.08f);
 std::cout<<"native_cases="<<passed<<" invalid_inputs=passed\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
