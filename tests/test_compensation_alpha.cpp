#include "fixtures/compensation_alpha_fixture.hpp"
#include "fixtures/compensation_alpha_golden.hpp"
#include "fixtures/compensation_layout_golden.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 for(unsigned shape=0;shape<9;++shape)for(unsigned trial=0;trial<8;++trial){
  const auto o=compensation_alpha_fixture::options(shape,trial);
  auto r=panostitchkit::createDjiCompensationAlpha(o);require(r.ok(),"Alpha generation failed");
  require(r.value().size()==std::size_t(std::ceil(float(o.height)*o.extent_scale)),"Alpha extent changed");
  require(compensation_alpha_fixture::hash(r.value())==compensation_alpha_fixture::hashes[shape][trial],"Native alpha float bits changed");
  for(float f:r.value())require(std::isfinite(f)&&f>=0&&f<=1,"Invalid normalized alpha");
 }
 for(unsigned shape=0;shape<9;++shape)for(unsigned trial=0;trial<4;++trial){
  auto o=compensation_alpha_fixture::layoutOptions(shape,trial);auto result=panostitchkit::createDjiCompensationAlphaLayout(o);require(result.ok(),"Layout generation failed");
  auto& r=result.value();const std::vector<float>* arrays[]={&r.main[0],&r.main[1],&r.caps[0],&r.caps[1],&r.secondary[0],&r.secondary[1]};
  for(unsigned i=0;i<6;++i)require(compensation_alpha_fixture::hash(*arrays[i])==compensation_alpha_fixture::layoutHashes[shape][trial][i],"Native layout float bits changed");
  require(r.main[0].size()==o.height&&r.secondary[0].size()==o.height,"Wrong render height");
 }
 panostitchkit::DjiCompensationAlphaOptions o;
 require(!panostitchkit::createDjiCompensationAlpha(o),"Zero height accepted");
 o.height=768;o.extent_scale=std::numeric_limits<float>::infinity();require(!panostitchkit::createDjiCompensationAlpha(o),"Infinite extent accepted");
 o.extent_scale=1;o.shape=0;require(!panostitchkit::createDjiCompensationAlpha(o),"Zero transition accepted");
 o.shape=0.15f;o.exponent_start=std::numeric_limits<float>::quiet_NaN();require(!panostitchkit::createDjiCompensationAlpha(o),"NaN exponent accepted");
 o.exponent_start=2.7f;o.exponent_end=-1;require(!panostitchkit::createDjiCompensationAlpha(o),"Negative exponent accepted");
 o.exponent_end=0.02f;o.extent_scale=1000;require(!panostitchkit::createDjiCompensationAlpha(o),"Unbounded extent accepted");
 o.height=10;o.extent_scale=1.1f;
 require(!panostitchkit::createDjiCompensationAlphaLayout(o),"Inconsistent native extent accepted");
 o.extent_scale=0.75f;require(!panostitchkit::createDjiCompensationAlphaLayout(o),"Truncated layout accepted");
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char*name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"72 native compensation alpha curves, 107074 curve and 219918 layout float bits and validation passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
