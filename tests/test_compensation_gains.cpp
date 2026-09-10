#include "fixtures/compensation_gain_factors_fixture.hpp"
#include "fixtures/compensation_gain_factors_golden.hpp"
#include "fixtures/compensation_gain_solver_fixture.hpp"
#include "fixtures/compensation_gain_solver_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}}
int main()try{
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_factors_fixture::input(shape,trial);auto gray=in.gray;auto overlap=in.areas.overlap_valid;
  auto r=panostitchkit::adjustDjiCompensationGainFactors(in.gray,in.areas,in.options);
  if(!r){std::cerr<<"shape="<<shape<<" trial="<<trial<<"\n";throw std::runtime_error(r.status().message);}require(compensation_gain_factors_fixture::hash(r.value())==compensation_gain_factors_fixture::hashes[shape][trial],"Native gain factors changed");
  require(in.gray.metadata==gray.metadata&&in.gray.peak_mass==gray.peak_mass&&in.gray.spread==gray.spread&&in.gray.similarity==gray.similarity&&in.areas.overlap_valid==overlap,"Gain adjustment changed inputs");
  for(unsigned i=0;i<r.value().classes.size();++i)require(r.value().classes[i]==int(gray.metadata[384+i]),"Classification did not follow native metadata");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_gain_solver_fixture::input(shape,trial);auto before=in.previous.values;auto classes=in.factors.classes;
  auto r=panostitchkit::calculateDjiCompensationGains(in.color,in.gray,in.blocks,in.areas,in.factors,in.previous,in.options);
  require(r.ok(),"Gain solver failed");require(compensation_gain_solver_fixture::hash(r.value())==compensation_gain_solver_fixture::hashes[shape][trial],"Native gain solver output changed");
  require(before==in.previous.values&&classes==in.factors.classes,"Gain solver changed caller state");
 }
 {
  auto in=compensation_gain_solver_fixture::input(5,17);auto run=[&](){return panostitchkit::calculateDjiCompensationGains(in.color,in.gray,in.blocks,in.areas,in.factors,in.previous,in.options);};
  in.previous.values[0].pop_back();require(!run(),"Short gain history accepted");in=compensation_gain_solver_fixture::input(5,17);
  in.color.y[0]=std::numeric_limits<float>::infinity();require(!run(),"Infinite color sum accepted");in=compensation_gain_solver_fixture::input(5,17);
  in.blocks.ends.back()+=1;require(!run(),"Gain block past image accepted");in=compensation_gain_solver_fixture::input(5,17);
  in.factors.classes[0]=5;require(!run(),"Invalid gain class accepted");in=compensation_gain_solver_fixture::input(5,17);
  in.options.invalid_y={1.2f,0.75f};require(!run(),"Reversed gain clamp accepted");
 }
 auto in=compensation_gain_factors_fixture::input(7,12);
 auto run=[&](){return panostitchkit::adjustDjiCompensationGainFactors(in.gray,in.areas,in.options);};
 in.options.peak_threshold=1;require(!run(),"Singular peak threshold accepted");in.options.peak_threshold=0.6f;
 in.options.spread_threshold=0;require(!run(),"Zero spread threshold accepted");in.options.spread_threshold=0.35f;
 in.options.channels[1].peak[0]=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN factor configuration accepted");in.options.channels[1].peak[0]=1.2f;
 in.gray.metadata[384]=5;require(!run(),"Invalid factor classification accepted");in.gray.metadata[384]=0;
 in.gray.spread[3]=-1;require(!run(),"Negative spread accepted");in.gray.spread[3]=0;
 in.areas.overlap_valid.pop_back();require(!run(),"Short overlap flags accepted");
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"512 native gain adjustment fixtures, 83776 values; 768 full gain solver fixtures, 125664 values; input validation and no private runtime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
