#include "../src/internal/compensation_histogram_portable.hpp"
#include "../tests/compensation_histogram_fixture.hpp"
#include "../tests/compensation_histogram_golden.hpp"
#include "../tests/compensation_statistics_golden.hpp"
#include <limits>
#include <cstring>
#include <iostream>
#include <stdexcept>
int main()try{
 using namespace panostitchkit;unsigned passed=0,failed=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<6;++trial){
  auto w=ai_warp_fixture::thresholdWidths[shape],h=ai_warp_fixture::thresholdHeights[shape];
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial,pf),b=compensation_histogram_fixture::input(w,h,1,trial,pf);
  const float masked=trial==0?0.f:0.6f,valid=trial==3?1.f:0.15f;
  auto result=internal::collectCompensationHistogramPortable(a.view(),b.view(),masked,valid);
  if(!result)throw std::runtime_error(result.status().message);
  bool equal=compensation_histogram_fixture::hash(result.value())==compensation_histogram_fixture::hashes[shape][fmt][trial];
  if(equal){++passed;continue;}++failed;
  std::cout<<"shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" hash_mismatch=1"<<std::endl;
#ifdef __APPLE__
  auto reference=collectDjiCompensationHistogram(a.view(),b.view(),masked,valid);
  if(!reference)throw std::runtime_error(reference.status().message);
  const auto& x=reference.value();const auto& y=result.value();
  std::cout<<"mask_equal="<<(x.comparison.pixels==y.comparison.pixels)<<" histogram_equal="<<(x.histogram==y.histogram)
   <<" matches_equal="<<(x.matches==y.matches)<<" valid_equal="<<(x.valid_left==y.valid_left && x.valid_right==y.valid_right)<<std::endl;
  for(std::size_t i=0;i<x.gray.size();++i)if(std::memcmp(&x.gray[i],&y.gray[i],4)){
   std::cout<<"gray_index="<<i<<" expected="<<std::hexfloat<<x.gray[i]<<" actual="<<y.gray[i]<<std::defaultfloat<<std::endl;break;
  }
#endif
 }
 for(unsigned shape=0;shape<9;++shape)for(unsigned fmt=0;fmt<2;++fmt)for(unsigned trial=0;trial<3;++trial){
  auto w=compensation_histogram_fixture::summaryWidths[shape],h=compensation_histogram_fixture::summaryHeights[shape];
  auto pf=fmt?PixelFormat::bgra8:PixelFormat::rgba8;
  auto a=compensation_histogram_fixture::input(w,h,0,trial*2,pf),b=compensation_histogram_fixture::input(w,h,1,trial*2,pf);
  auto oldA=a.pixels,oldB=b.pixels;
  auto partial=internal::collectCompensationHistogramPortable(a.view(),b.view(),0.6f,0.15f);
  if(!partial)throw std::runtime_error(partial.status().message);
  auto summary=reduceDjiCompensationHistogram(partial.value());
  if(!summary)throw std::runtime_error(summary.status().message);
  if(compensation_histogram_fixture::summaryHash(summary.value())!=compensation_histogram_fixture::summaryHashes[shape][fmt][trial]){
   ++failed;std::cout<<"summary_shape="<<shape<<" fmt="<<fmt<<" trial="<<trial<<" mismatch=1"<<std::endl;
  }else ++passed;
  if(a.pixels!=oldA || b.pixels!=oldB)throw std::runtime_error("Histogram modified source/padding");
 }
 auto a=compensation_histogram_fixture::input(17,31,0,0,PixelFormat::rgba8);
 for(float threshold:{-1.f,2.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}){
  if(internal::collectCompensationHistogramPortable(a.view(),a.view(),threshold,0.15f) ||
     internal::collectCompensationHistogramPortable(a.view(),a.view(),0.6f,threshold))
   throw std::runtime_error("Invalid threshold accepted");
 }
 if(internal::collectCompensationHistogramPortable({},a.view(),0.6f,0.15f))throw std::runtime_error("Empty input accepted");
 std::cout<<"passed="<<passed<<" failed="<<failed<<std::endl;return failed?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
