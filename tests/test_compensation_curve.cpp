#include "fixtures/compensation_curve_fixture.hpp"
#include "fixtures/compensation_curve_golden.hpp"
#include "fixtures/compensation_blocks_fixture.hpp"
#include "fixtures/compensation_blocks_golden.hpp"
#include "fixtures/compensation_areas_fixture.hpp"
#include "fixtures/compensation_areas_golden.hpp"
#include "fixtures/compensation_boundary_fixture.hpp"
#include "fixtures/compensation_boundary_golden.hpp"
#include "fixtures/compensation_gray_fixture.hpp"
#include "fixtures/compensation_gray_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main()try{
 require(compensation_gray_fixture::input(0,63).previous[0][0]<0,"Negative gray prior fixture is not exercised");
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<6;++trial){
  auto input=compensation_curve_fixture::input(shape,trial);auto hist=input.histogram;
  require(panostitchkit::filterDjiCompensationGrayCurves(input,compensation_curve_fixture::alphas[trial]).ok(),"Curve filter failed");
  require(compensation_histogram_fixture::summaryHash(input)==compensation_curve_fixture::hashes[shape][trial],"Native curve output changed");
  require(hist==input.histogram,"Curve filter changed histograms");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<6;++trial){
  const auto centers=compensation_blocks_fixture::centers(shape),peaks=compensation_blocks_fixture::peaks(shape,trial);
  auto r=panostitchkit::adjustDjiCompensationBlocks(compensation_blocks_fixture::widths[shape],compensation_blocks_fixture::blockWidths[shape],centers,peaks);require(r.ok(),"Block adjustment failed");
  require(compensation_blocks_fixture::hash(r.value())==compensation_blocks_fixture::hashes[shape][trial],"Native block layout changed");
  require(r.value().centers.back()==centers.back(),"Last center state changed");
 }
 require(!panostitchkit::adjustDjiCompensationBlocks(10,0,{1},{}),"Zero block width accepted");
 require(!panostitchkit::adjustDjiCompensationBlocks(10,6,{1,7},{}),"Oversized block geometry accepted");
 require(!panostitchkit::adjustDjiCompensationBlocks(10,2,{1,3,5,7,9},{5,1}),"Unsorted peaks accepted");
 require(!panostitchkit::adjustDjiCompensationBlocks(10,2,{1,3,5,7,9},{10}),"Out of range peak accepted");
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<6;++trial){
  const auto in=compensation_areas_fixture::input(shape,trial);
  auto r=panostitchkit::evaluateDjiCompensationAreas(in.height,in.left,in.right,in.matches,in.ends);require(r.ok(),"Area evaluation failed");require(compensation_areas_fixture::hash(r.value())==compensation_areas_fixture::hashes[shape][trial],"Native area statistics changed");
 }
 require(!panostitchkit::evaluateDjiCompensationAreas(0,{1},{1},{1},{1}),"Zero area height accepted");
 require(!panostitchkit::evaluateDjiCompensationAreas(1,{1},{1},{2},{1}),"Excessive match count accepted");
 require(!panostitchkit::evaluateDjiCompensationAreas(1,{1,1},{1,1},{1,1},{2,1}),"Nonmonotonic area ends accepted");
 for(unsigned shape=0;shape<10;++shape)for(unsigned trial=0;trial<8;++trial){
  const auto in=compensation_boundary_fixture::input(shape,trial);auto before=compensation_histogram_fixture::summaryHash(in.summary);
  auto r=panostitchkit::searchDjiCompensationBoundary(in.summary,in.partial,in.height,in.block_width,in.centers,in.alpha);require(r.ok(),"Boundary search failed");require(compensation_boundary_fixture::hash(r.value())==compensation_boundary_fixture::hashes[shape][trial],"Native complete boundary output changed");
  require(before==compensation_histogram_fixture::summaryHash(in.summary),"Boundary search changed input curves");
 }
 for(unsigned shape=0;shape<10;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gray_fixture::input(shape,trial);auto previous=in.previous;
  auto r=panostitchkit::calculateDjiCompensationGrayStatistics(in.summary,in.blocks,in.areas,in.block_width,in.previous,in.threshold);
  require(r.ok(),"Gray statistics failed");require(compensation_gray_fixture::hash(r.value())==compensation_gray_fixture::hashes[shape][trial],"Native gray statistics changed");
  require(previous==in.previous,"Gray statistics changed caller's prior state");
 }
 {
  auto in=compensation_gray_fixture::input(6,3);
  auto run=[&](){return panostitchkit::calculateDjiCompensationGrayStatistics(in.summary,in.blocks,in.areas,in.block_width,in.previous,in.threshold);};
  in.threshold=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN gray threshold accepted");in.threshold=0.15f;
  in.previous[1].pop_back();require(!run(),"Short gray prior state accepted");in=compensation_gray_fixture::input(6,3);
  in.summary.histogram[0][0]=-1;require(!run(),"Negative gray histogram accepted");in=compensation_gray_fixture::input(6,3);
  in.blocks.ends[1]=in.blocks.ends[0];require(!run(),"Empty gray block accepted");in=compensation_gray_fixture::input(6,3);
  in.areas.coverage[0]=2.0f;require(!run(),"Invalid gray coverage accepted");
 }
 auto invalid=compensation_boundary_fixture::input(5,3);invalid.partial.valid_left.pop_back();
 require(!panostitchkit::searchDjiCompensationBoundary(invalid.summary,invalid.partial,invalid.height,invalid.block_width,invalid.centers,invalid.alpha),"Mismatched boundary inputs accepted");
 auto input=compensation_curve_fixture::input(5,2);const auto original=input;
 require(!panostitchkit::filterDjiCompensationGrayCurves(input,std::numeric_limits<float>::quiet_NaN()),"NaN alpha accepted");
 require(input.gray==original.gray&&input.reversed_gray==original.reversed_gray,"Invalid alpha mutated curves");
 input.reversed_gray[1].pop_back();auto before=input;
 require(!panostitchkit::filterDjiCompensationGrayCurves(input,0.5f),"Short reverse curve accepted");
 require(input.gray==before.gray&&input.reversed_gray==before.reversed_gray,"Invalid curve sizes caused partial mutation");
 input=original;input.reversed_gray[1].back()=-1;before=input;
 require(!panostitchkit::filterDjiCompensationGrayCurves(input,0.5f),"Negative gray value accepted");
 require(input.gray==before.gray&&input.reversed_gray==before.reversed_gray,"Invalid curve value caused partial mutation");
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char*name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"48 native curve fixtures, 229056 float bits, 48 block fixtures and 66450 integers, 48 area fixtures and 13440 values, 80 complete boundary fixtures, 640 gray statistics fixtures with 2004352 values, validation and preserved histograms passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
