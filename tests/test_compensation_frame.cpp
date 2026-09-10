#include "fixtures/compensation_frame_fixture.hpp"
#include "fixtures/compensation_frame_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 for(unsigned mode=0;mode<2;++mode)for(unsigned shape=0;shape<5;++shape){
  panostitchkit::DjiCompensationHistory last;
  for(unsigned trial=0;trial<64;++trial){auto in=compensation_frame_fixture::input(shape,trial);
   if(mode){in.first_frame=trial%4==0;if(!in.first_frame){in.history=last;in.areas.initial_flags=last.gains.classes;}}
   auto before=in;
   auto r=panostitchkit::solveDjiCompensationFrame(in.color,in.gray,in.blocks,in.areas,in.history,in.summary,in.render_width,in.include_dsp,in.extent,in.first_frame);
   require(r.ok(),"Compensation CPU frame failed");require(compensation_frame_fixture::hash(r.value())==(mode?compensation_frame_fixture::sequence_hashes[shape][trial]:compensation_frame_fixture::hashes[shape][trial]),"Native compensation CPU phase changed");
   require(in.gray.means==before.gray.means&&in.gray.normalized_histogram==before.gray.normalized_histogram&&in.history.gains.values==before.history.gains.values&&in.history.normalized_histogram==before.history.normalized_histogram&&in.summary.histogram==before.summary.histogram,"Frame solver mutated caller state");
   require(r.value().history.gains.values==r.value().output.gains.values&&r.value().history.gains.classes==r.value().output.gains.classes,"History did not retain final block gains/classes");
   last=r.value().history;
  }
 }
 {
  auto in=compensation_frame_fixture::input(1,3);in.summary.gray[0].pop_back();
  require(!panostitchkit::solveDjiCompensationFrame(in.color,in.gray,in.blocks,in.areas,in.history,in.summary,in.render_width,in.include_dsp,in.extent,in.first_frame),"Mismatched color and column widths accepted");
  in=compensation_frame_fixture::input(1,3);in.history.means[0][0]=std::numeric_limits<float>::infinity();
  require(!panostitchkit::solveDjiCompensationFrame(in.color,in.gray,in.blocks,in.areas,in.history,in.summary,in.render_width,in.include_dsp,in.extent,in.first_frame),"Infinite history accepted by frame solver");
 }
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"320 independent CPU frames and 80 four-frame sequences, 24530608 native output values; validation and no private runtime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
