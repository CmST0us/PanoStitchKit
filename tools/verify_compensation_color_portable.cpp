#include "../src/internal/compensation_color_portable.hpp"
#include "../tests/compensation_color_fixture.hpp"
#include "../tests/compensation_color_golden.hpp"
#include <iostream>
#include <limits>
int main()try{
 unsigned passed=0,failed=0;
 for(unsigned shape=0;shape<8;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<12;++trial){
  auto in=compensation_color_fixture::input(shape,fmt,trial);
  auto first=in.first.pixels,second=in.second.pixels,mask=in.histogram.comparison.pixels;auto metadata=in.gray.metadata;
  auto r=panostitchkit::internal::collectCompensationColorPortable(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  if(!r)throw std::runtime_error(r.status().message);
  if(first!=in.first.pixels || second!=in.second.pixels || mask!=in.histogram.comparison.pixels || metadata!=in.gray.metadata)
   throw std::runtime_error("Color statistics changed caller storage");
  if(compensation_color_fixture::hash(r.value())==compensation_color_fixture::hashes[shape][fmt][trial]){++passed;continue;}
  ++failed;std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" mismatch=1"<<std::endl;
#ifdef __APPLE__
  auto reference=panostitchkit::collectDjiCompensationColorStatistics(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  if(!reference)throw std::runtime_error(reference.status().message);
  std::cout<<"counts_equal="<<(reference.value().counts==r.value().counts)<<std::endl;
  const std::vector<float>* expected[]={&reference.value().y,&reference.value().cr,&reference.value().cb};
  const std::vector<float>* actual[]={&r.value().y,&r.value().cr,&r.value().cb};
  for(unsigned c=0;c<3;++c)for(std::size_t i=0;i<expected[c]->size();++i)if(std::memcmp(&(*expected[c])[i],&(*actual[c])[i],4)){
   std::cout<<"component="<<c<<" index="<<i<<" expected="<<std::hexfloat<<(*expected[c])[i]<<" actual="<<(*actual[c])[i]<<std::defaultfloat<<std::endl;break;
  }
#endif
 }
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<4;++trial){
  auto in=compensation_color_fixture::integratedInput(shape,fmt,trial);
  auto r=panostitchkit::internal::collectCompensationColorPortable(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);
  if(!r)throw std::runtime_error(r.status().message);
  if(compensation_color_fixture::hash(r.value())==compensation_color_fixture::integratedHashes[shape][fmt][trial])++passed;
  else {++failed;std::cout<<"integrated_shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" mismatch=1"<<std::endl;}
 }
 {
  auto in=compensation_color_fixture::input(4,0,4);
  auto run=[&]{return panostitchkit::internal::collectCompensationColorPortable(in.first.view(),in.second.view(),in.histogram,in.gray,in.blocks);};
  in.blocks.column_blocks[0]=64;if(run())throw std::runtime_error("Invalid block accepted");in.blocks.column_blocks[0]=0;
  in.histogram.valid_left[0]=int(in.first.height)+1;if(run())throw std::runtime_error("Invalid height accepted");in.histogram.valid_left[0]=in.first.height;
  in.gray.metadata[384]=5;if(run())throw std::runtime_error("Invalid class accepted");in.gray.metadata[384]=0;
  float nan=std::numeric_limits<float>::quiet_NaN();std::memcpy(&in.gray.metadata[128],&nan,4);
  if(run())throw std::runtime_error("NaN metadata accepted");
 }
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
