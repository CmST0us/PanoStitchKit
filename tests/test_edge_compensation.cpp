#include "fixtures/edge_compensation_fixture.hpp"
#include "fixtures/edge_compensation_golden.hpp"
#include "fixtures/edge_compensation_blocks_fixture.hpp"
#include "fixtures/edge_compensation_blocks_golden.hpp"
#include "fixtures/edge_compensation_history_fixture.hpp"
#include "fixtures/edge_compensation_history_golden.hpp"
#include "fixtures/edge_compensation_temporal_fixture.hpp"
#include "fixtures/edge_compensation_temporal_golden.hpp"
#include "fixtures/edge_compensation_interpolation_fixture.hpp"
#include "fixtures/edge_compensation_interpolation_golden.hpp"
#include "fixtures/edge_compensation_postprocess_fixture.hpp"
#include "fixtures/edge_compensation_postprocess_golden.hpp"
#include "fixtures/edge_compensation_areas_fixture.hpp"
#include "fixtures/edge_compensation_areas_golden.hpp"
#include "fixtures/edge_compensation_gray_fixture.hpp"
#include "fixtures/edge_compensation_gray_golden.hpp"
#include "fixtures/edge_compensation_boundary_fixture.hpp"
#include "fixtures/edge_compensation_boundary_golden.hpp"
#include "fixtures/edge_compensation_search_fixture.hpp"
#include "fixtures/edge_compensation_search_golden.hpp"
#include "fixtures/edge_compensation_regions_fixture.hpp"
#include "fixtures/edge_compensation_regions_golden.hpp"
#include "fixtures/edge_compensation_solver_fixture.hpp"
#include "fixtures/edge_compensation_solver_golden.hpp"
#include "fixtures/edge_compensation_frame_fixture.hpp"
#include "fixtures/edge_compensation_frame_golden.hpp"
#include "fixtures/edge_compensation_random_fixture.hpp"
#include "fixtures/edge_compensation_random_golden.hpp"
#include "fixtures/edge_compensation_initialization_fixture.hpp"
#include "fixtures/edge_compensation_initialization_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char* m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 for(unsigned i=0;i<sizeof(edge_compensation_initialization_fixture::shapes)/sizeof(edge_compensation_initialization_fixture::shapes[0]);++i){
  const auto& shape=edge_compensation_initialization_fixture::shapes[i];auto initialized=panostitchkit::initializeDjiEdgeCompensation(shape[0],shape[1]);
  require(bool(initialized),"Edge initialization failed");
  require(edge_compensation_initialization_fixture::hash(initialized.value())==edge_compensation_initialization_fixture::hashes[i][0],"Native edge constructor defaults changed");
  auto input=edge_compensation_initialization_fixture::frame(initialized.value());
  auto first=panostitchkit::analyzeDjiEdgeCompensationFrame(input.frame,initialized.value().state,initialized.value().options);
  require(bool(first),"First frame from initialized state failed");
  require(edge_compensation_frame_fixture::hash(first.value())==edge_compensation_initialization_fixture::hashes[i][1],"Native first frame from constructor changed");
 }
 for(const auto& shape:std::array<std::array<std::size_t,2>,5>{{{0,128},{128,0},{16385,1},{1,16385},{1,100}}}){
  auto r=panostitchkit::initializeDjiEdgeCompensation(shape[0],shape[1]);
  require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid initialization dimensions accepted");
 }

 for(unsigned i=0;i<sizeof(edge_compensation_random_fixture::shapes)/sizeof(edge_compensation_random_fixture::shapes[0]);++i){
  const auto& shape=edge_compensation_random_fixture::shapes[i];
  auto values=edge_compensation_random_fixture::source(shape[0],shape[1]);
  require(edge_compensation_random_fixture::hash(values)==edge_compensation_random_fixture::hashes[i],"Native random texture bits changed");
  for(float v:values)require(v>=0&&v<=1,"Random texel outside native range");
 }

 for(unsigned seq=0;seq<64;++seq){auto state=edge_compensation_frame_fixture::initial(seq);for(unsigned frame=0;frame<4;++frame){auto a=edge_compensation_frame_fixture::input(seq,frame);auto before=state;auto r=panostitchkit::analyzeDjiEdgeCompensationFrame(a.frame,state,a.options);if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_frame_fixture::hash(r.value())==edge_compensation_frame_fixture::hashes[seq][frame],"Native edge frame chain changed");require(!r.value().next.first_frame,"First-frame flag did not advance");require(state.gains==before.gains&&state.centers==before.centers&&state.history.y_gains==before.history.y_gains&&state.history.histogram==before.history.histogram&&state.history.classes==before.history.classes,"Frame changed caller state");require(r.value().postprocessed.history.classes==std::vector<std::int32_t>(64,1),"Search did not reset previous classes");state=std::move(r.value().next);}}
 {
  auto a=edge_compensation_frame_fixture::input(0,0);auto state=edge_compensation_frame_fixture::initial(0),before=state;a.frame.histogram[0].clear();auto r=panostitchkit::analyzeDjiEdgeCompensationFrame(a.frame,state,a.options);require(!r&&state.gains==before.gains&&state.history.classes==before.history.classes,"Failed frame changed caller state");
 }

 std::size_t solverNonzero=0,solverClassChanges=0;
 for(unsigned trial=0;trial<1536;++trial){auto a=edge_compensation_solver_fixture::input(trial);auto r=panostitchkit::solveDjiEdgeCompensationGains(a.regions.infos,a.previous,a.gray,a.mismatch,a.regions.height,a.regions.bw,a.options);if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_solver_fixture::hash(r.value())==edge_compensation_solver_fixture::hashes[trial],"Native full edge solver changed");for(const auto& g:r.value().blocks.gains)for(float x:g)solverNonzero+=x!=0;for(unsigned i=0;i<64;++i)solverClassChanges+=r.value().blocks.classes[i]!=a.previous.classes[i];require(r.value().blocks.ends==a.previous.ends&&r.value().blocks.overlap_valid==a.previous.overlap_valid,"Solver changed block layout");}
 require(solverNonzero>10000&&solverClassChanges>1000,"Solver fixtures lost nonzero/class-mutation coverage");
 {
  auto a=edge_compensation_solver_fixture::input(200);auto original=a.previous;
  auto check=[&]{auto r=panostitchkit::solveDjiEdgeCompensationGains(a.regions.infos,a.previous,a.gray,a.mismatch,a.regions.height,a.regions.bw,a.options);require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid solver inputs accepted");};
  a.previous.gains[0].clear();check();a.previous=original;a.gray.similarity.clear();check();a=edge_compensation_solver_fixture::input(200);a.options.interior_threshold=-1;check();
 }

 for(unsigned trial=0;trial<512;++trial){auto a=edge_compensation_regions_fixture::input(trial);auto r=panostitchkit::reduceDjiEdgeCompensationLightStatistics(a.infos,a.ends,a.overlap,a.classes,a.height,a.bw);if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_regions_fixture::hash(r.value())==edge_compensation_regions_fixture::hashes[trial],"Native edge region reduction changed");}
 {
  auto a=edge_compensation_regions_fixture::input(1);auto check=[&]{auto r=panostitchkit::reduceDjiEdgeCompensationLightStatistics(a.infos,a.ends,a.overlap,a.classes,a.height,a.bw);require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid edge region input accepted");};
  auto original=a;a.infos[0].clear();check();a=original;a.ends[0]=-1;check();a=original;a.ends[63]=1921;check();a=original;a.classes[0]=2;check();a=original;a.infos[0][0]=std::numeric_limits<float>::quiet_NaN();check();a=original;a.infos[1][24*1920]=float(a.height)+1;check();a=original;a.bw=0;check();
 }

 for(unsigned trial=0;trial<512;++trial){auto in=edge_compensation_boundary_fixture::input(trial);auto r=panostitchkit::updateDjiEdgeCompensationBoundary(in.peaks,in.centers,in.width,in.bw);if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_boundary_fixture::hash(r.value())==edge_compensation_boundary_fixture::hashes[trial],"Native block boundary changed");require(r.value().centers[63]==in.centers[63],"Final center changed");if(in.peaks.empty())require(r.value().centers==in.centers,"No-peak centers changed");}
 for(unsigned trial=0;trial<128;++trial){auto in=edge_compensation_search_fixture::input(trial);auto r=panostitchkit::searchDjiEdgeCompensationBoundary(in.curves,in.areas.columns,in.centers,in.areas.height,in.bw,in.alpha,in.areas.threshold);if(!r)throw std::runtime_error(r.status().message);require(edge_compensation_search_fixture::hash(r.value())==edge_compensation_search_fixture::hashes[trial],"Native full boundary search changed");}
 for(unsigned trial=0;trial<512;++trial){
  auto in=edge_compensation_areas_fixture::input(trial);
  auto areas=panostitchkit::classifyDjiEdgeCompensationAreas(in.columns,in.ends,in.height,in.threshold);
  if(!areas)throw std::runtime_error(areas.status().message);
  require(edge_compensation_areas_fixture::hash(areas.value())==edge_compensation_areas_fixture::hashes[trial],"Native edge areas changed");
  require(areas.value().classes.front()==0&&areas.value().classes.back()==0,"Area endpoint classes changed");
  for(auto c:areas.value().previous_classes)require(c==1,"Area search did not reset previous classes");
  auto histogram=edge_compensation_gray_fixture::input(trial);auto before=histogram;
  auto gray=panostitchkit::calculateDjiEdgeCompensationGrayStatistics(histogram);
  if(!gray)throw std::runtime_error(gray.status().message);
  require(edge_compensation_gray_fixture::hash(gray.value())==edge_compensation_gray_fixture::hashes[trial],"Native edge gray statistics changed");
  require(histogram==before,"Gray statistics modified input counts");
 }
 {
  auto in=edge_compensation_areas_fixture::input(1);in.ends[1]=-1;
  require(!panostitchkit::classifyDjiEdgeCompensationAreas(in.columns,in.ends,in.height),"Invalid area boundary accepted");
  auto histogram=edge_compensation_gray_fixture::input(1);histogram[0].pop_back();
  require(!panostitchkit::calculateDjiEdgeCompensationGrayStatistics(histogram),"Short gray histogram accepted");
 }
 for(unsigned trial=0;trial<512;++trial){auto in=edge_compensation_interpolation_fixture::input(trial);
  auto r=panostitchkit::interpolateDjiEdgeCompensationGains(in.base.frame.blocks,in.base.frame.stats,in.base.frame.history.classes,in.centers,in.width);
  if(!r)throw std::runtime_error(r.status().message);
  require(edge_compensation_blocks_fixture::hash(r.value())==edge_compensation_interpolation_fixture::hashes[trial],"Native interpolation changed");
 }
 for(unsigned trial=0;trial<128;++trial){auto in=edge_compensation_interpolation_fixture::input(trial);auto& f=in.base.frame;
  for(unsigned i=0;i<64;++i)f.blocks.ends[i]=(i+1)*in.width/64;
  auto before=edge_compensation_history_fixture::words(f);
  auto r=panostitchkit::postprocessDjiEdgeCompensationGains(f.blocks,f.stats,f.history,in.centers,in.base.peak,in.width,trial%2?3840:257,trial%3?2.0f:1.0f,in.base.options);
  if(!r)throw std::runtime_error(r.status().message);
  require(edge_compensation_postprocess_fixture::hash(r.value())==edge_compensation_postprocess_fixture::hashes[trial],"Native full edge postprocess changed");
  require(edge_compensation_history_fixture::words(f)==before,"Full postprocess modified input");
 }
 std::size_t guard_changes=0;
 for(unsigned mode=0;mode<2;++mode)for(unsigned trial=0;trial<64;++trial){panostitchkit::DjiEdgeCompensationHistory last;
  for(unsigned frame=0;frame<6;++frame){auto fixture=edge_compensation_temporal_fixture::input(trial,frame);auto in=fixture.frame;
   if(mode){in.first=frame==0;if(frame)in.history=last;}
   fixture.options.first_frame=in.first;auto original=edge_compensation_history_fixture::words(in);
   auto r=panostitchkit::smoothDjiEdgeCompensationTemporalGains(in.blocks,in.stats,in.history,fixture.peak,fixture.options);
   if(!r)throw std::runtime_error(r.status().message);
   require(edge_compensation_history_fixture::words(in)==original,"Temporal call changed input state");
   if(!in.first){auto flipped=fixture.options;flipped.preceding_overlap=1-flipped.preceding_overlap;
    auto other=panostitchkit::smoothDjiEdgeCompensationTemporalGains(in.blocks,in.stats,in.history,fixture.peak,flipped);
    require(other.ok(),"Guard comparison failed");guard_changes+=other.value().gains!=r.value().gains;}
   in.blocks.gains=r.value().gains;in.history=r.value().history;
   if(mode){auto status=panostitchkit::refreshDjiEdgeCompensationHistory(in.blocks,in.stats,in.scratch,in.history,in.first);if(!status)throw std::runtime_error(status.message);}
   require(edge_compensation_history_fixture::hash(in)==edge_compensation_temporal_fixture::hashes[mode][trial][frame],"Native temporal/history output changed");last=in.history;
  }
 }
 require(guard_changes>0,"Native preceding-overlap branch not covered");
 {
  auto in=edge_compensation_temporal_fixture::input(3,1);auto options=in.options;
  options.first_frame=true;
  auto first=panostitchkit::smoothDjiEdgeCompensationTemporalGains(in.frame.blocks,{}, {},{},options);
  require(first.ok()&&first.value().gains==in.frame.blocks.gains,"First frame read history");
  options.first_frame=false;
  require(!panostitchkit::smoothDjiEdgeCompensationTemporalGains(in.frame.blocks,{}, {},{},options),"Missing temporal statistics accepted");
  options.preceding_overlap=2;
  require(!panostitchkit::smoothDjiEdgeCompensationTemporalGains(in.frame.blocks,in.frame.stats,in.frame.history,in.peak,options),"Invalid temporal guard accepted");
 }
 for(unsigned mode=0;mode<2;++mode)for(unsigned trial=0;trial<64;++trial){panostitchkit::DjiEdgeCompensationHistory last;
  for(unsigned frame=0;frame<6;++frame){auto in=edge_compensation_history_fixture::input(trial,frame);
   if(mode){in.first=frame==0;if(frame)in.history=last;else in.history={};}
   auto status=panostitchkit::refreshDjiEdgeCompensationHistory(in.blocks,in.stats,in.scratch,in.history,in.first);
   if(!status)throw std::runtime_error(status.message);
   require(edge_compensation_history_fixture::hash(in)==edge_compensation_history_fixture::hashes[mode][trial][frame],"Native edge history changed");last=in.history;
  }
 }
 for(unsigned trial=0;trial<6;++trial){auto in=edge_compensation_history_fixture::input(7,1);
  switch(trial){case 0:in.history.histogram[0].pop_back();break;case 1:in.scratch.columns[2].pop_back();break;
   case 2:in.scratch.histogram[1].resize(1023);break;case 3:in.scratch.similarity[0]=std::numeric_limits<float>::quiet_NaN();break;
   case 4:in.blocks.classes.pop_back();break;case 5:in.stats.histogram[1][0]=-1;break;}
  auto before=edge_compensation_history_fixture::words(in);
  auto status=panostitchkit::refreshDjiEdgeCompensationHistory(in.blocks,in.stats,in.scratch,in.history,in.first);
  require(!status&&status.code==panostitchkit::ErrorCode::invalid_argument,"Invalid history accepted");
  require(edge_compensation_history_fixture::words(in)==before,"Failed refresh changed state");
 }
 std::size_t changed=0,zeroed=0;
 for(unsigned mode=0;mode<3;++mode)for(unsigned trial=0;trial<256;++trial){
  auto in=edge_compensation_blocks_fixture::input(trial);auto before=in.blocks.gains;
  auto actual=in.blocks.gains;
  if(mode!=1){auto r=panostitchkit::removeDjiEdgeCompensationOutliers(in.blocks);if(!r)throw std::runtime_error(r.status().message);actual=std::move(r.value());}
  if(mode!=0){auto r=panostitchkit::smoothDjiEdgeCompensationBlocks(actual,in.stats,in.y,in.chroma);if(!r)throw std::runtime_error(r.status().message);actual=std::move(r.value());}
  require(edge_compensation_blocks_fixture::hash(actual)==edge_compensation_blocks_fixture::hashes[mode][trial],"Native edge block output changed");
  require(in.blocks.gains==before,"Edge block filters modified inputs");
  if(mode==0)for(unsigned c=0;c<6;++c)for(unsigned i=0;i<64;++i){changed+=actual[c][i]!=before[c][i];zeroed+=actual[c][i]==0&&before[c][i]!=0;}
 }
 require(changed==33239&&zeroed==24402,"Outlier branches no longer exercised");
 {
  auto in=edge_compensation_blocks_fixture::input(17);in.blocks.gains[0].pop_back();
  require(!panostitchkit::removeDjiEdgeCompensationOutliers(in.blocks),"Short native outlier vector accepted");
  require(!panostitchkit::smoothDjiEdgeCompensationBlocks(in.blocks.gains,in.stats),"Short native spatial vector accepted");
  in=edge_compensation_blocks_fixture::input(17);in.stats.histogram[0].pop_back();
  require(!panostitchkit::smoothDjiEdgeCompensationBlocks(in.blocks.gains,in.stats),"Short spatial histogram accepted");
  in=edge_compensation_blocks_fixture::input(17);in.stats.histogram[0][0]=-1;
  require(!panostitchkit::smoothDjiEdgeCompensationBlocks(in.blocks.gains,in.stats),"Negative spatial histogram accepted");
  in=edge_compensation_blocks_fixture::input(17);
  require(!panostitchkit::smoothDjiEdgeCompensationBlocks(in.blocks.gains,in.stats,1.01f),"Invalid spatial strength accepted");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=edge_compensation_fixture::input(shape,trial);auto before=in.blocks.gains;
  auto r=panostitchkit::extendDjiEdgeCompensationGains(in.blocks,in.dsp_width,in.width,in.extent);
  if(!r)throw std::runtime_error(r.status().message);
  require(edge_compensation_fixture::hash(r.value())==edge_compensation_fixture::hashes[shape][trial],"Native edge columns changed");
  require(in.blocks.gains==before,"Edge columns modified block inputs");
  for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<3;++c)for(std::size_t x=0;x<in.width;++x)
   require(r.value().gains[c*2+eye][x]==(in.extent>1?r.value().filtered[eye][x*3+c]:0.0f),"Edge planar export differs");
 }
 for(unsigned trial=0;trial<8;++trial){auto in=edge_compensation_fixture::input(4,4);
  switch(trial){case 0:in.blocks.ends[1]=-1;break;case 1:in.blocks.ends[1]=20000;break;
   case 2:in.blocks.gains[0].pop_back();break;case 3:in.blocks.gains[1][0]=std::numeric_limits<float>::quiet_NaN();break;
   case 4:in.width=0;break;case 5:in.dsp_width=0;break;case 6:in.extent=std::numeric_limits<float>::infinity();break;
   case 7:in.blocks.overlap_valid.clear();break;}
  auto r=panostitchkit::extendDjiEdgeCompensationGains(in.blocks,in.dsp_width,in.width,in.extent);
  require(!r&&r.status().code==panostitchkit::ErrorCode::invalid_argument,"Invalid edge inputs accepted");
 }
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"64 four-frame edge sequences passed; 1536 full edge solver fixtures passed; 512 area and 512 gray statistics cases passed; 512 interpolation and 128 full native postprocess cases passed; 768 native edge temporal/history cases, 8094252 exact values; 768 native edge history frames, 8094252 exact values; 768 native edge outlier/spatial cases, 294912 exact values; 512 native edge expansion/smoothing cases, 28281600 exact values; validation and no private runtime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
