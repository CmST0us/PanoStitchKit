#include "fixtures/compensation_postprocess_fixture.hpp"
#include "fixtures/compensation_postprocess_golden.hpp"
#include "fixtures/compensation_gain_column_smoothing_fixture.hpp"
#include "fixtures/compensation_gain_column_smoothing_golden.hpp"
#include "fixtures/compensation_gain_columns_fixture.hpp"
#include "fixtures/compensation_gain_columns_golden.hpp"
#include "fixtures/compensation_gain_spatial_fixture.hpp"
#include "fixtures/compensation_gain_spatial_golden.hpp"
#include "fixtures/compensation_history_fixture.hpp"
#include "fixtures/compensation_history_golden.hpp"
#include "fixtures/compensation_gain_temporal_fixture.hpp"
#include "fixtures/compensation_gain_temporal_golden.hpp"
#include "fixtures/compensation_gain_interpolation_fixture.hpp"
#include "fixtures/compensation_gain_interpolation_golden.hpp"
#include "fixtures/compensation_gain_outliers_fixture.hpp"
#include "fixtures/compensation_gain_outliers_golden.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}}
int main()try{
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_interpolation_fixture::input(shape,trial);auto gains=in.gains.values;auto means=in.gray.means;auto flags=in.areas.initial_flags;
  auto r=panostitchkit::interpolateDjiCompensationInvalidGains(in.gains,in.gray,in.blocks,in.areas,in.width);
  require(r.ok(),"Gain interpolation failed");require(compensation_gain_interpolation_fixture::hash(r.value())==compensation_gain_interpolation_fixture::hashes[shape][trial],"Native gain interpolation changed");
  require(in.gains.values==gains&&in.gray.means==means&&in.areas.initial_flags==flags,"Interpolation changed caller inputs");
  for(unsigned c:{1u,2u,4u,5u})require(r.value().gains.values[c]==gains[c],"Interpolation changed chroma gains");
  if(shape>=3){auto filtered=panostitchkit::removeDjiCompensationGainOutliers(r.value().gains,in.areas);require(filtered.ok(),"Connected outlier filter failed");r.value().gains=std::move(filtered.value());require(compensation_gain_interpolation_fixture::hash(r.value())==compensation_gain_interpolation_fixture::combinedHashes[shape][trial],"Native interpolation/outlier sequence changed");}
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_outliers_fixture::input(shape,trial);auto before=in.gains.values;auto r=panostitchkit::removeDjiCompensationGainOutliers(in.gains,in.areas);
  require(r.ok(),"Gain outlier filter failed");require(compensation_gain_outliers_fixture::hash(r.value())==compensation_gain_outliers_fixture::hashes[shape][trial],"Native outlier output changed");require(in.gains.values==before,"Outlier filter changed input snapshot");require(in.gains.classes==r.value().classes,"Outlier filter changed classifications");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_gain_temporal_fixture::input(shape,trial);const auto before=in;
  auto r=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.previous,in.previous_histogram,in.options);
  require(r.ok(),"Temporal gain filter failed");require(compensation_gain_temporal_fixture::hash(r.value())==compensation_gain_temporal_fixture::hashes[shape][trial],"Native temporal gain output changed");
  require(in.gains.values==before.gains.values&&in.previous.values==before.previous.values&&in.gray.normalized_histogram==before.gray.normalized_histogram&&in.previous_histogram==before.previous_histogram&&in.gray.peak_mass==before.gray.peak_mass&&in.areas.overlap_valid==before.areas.overlap_valid,"Temporal filter changed input state");
  require(r.value().classes==in.gains.classes,"Temporal filter changed classification");
  if(in.options.first_frame)require(r.value().values==in.gains.values,"First frame was smoothed");
 }
 {
  auto in=compensation_gain_temporal_fixture::input(4,3);
  auto run=[&](){return panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.previous,in.previous_histogram,in.options);};
  in.previous_histogram[0].pop_back();require(!run(),"Short temporal histogram accepted");
  in.options.first_frame=true;require(run().ok(),"First frame requires unused history");
  in=compensation_gain_temporal_fixture::input(4,3);in.options.y_scale=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN temporal weight accepted");
  in.options.y_scale=0.7f;in.previous.values[2][0]=std::numeric_limits<float>::infinity();require(!run(),"Infinite temporal history gain accepted");
  in.previous.values[2][0]=1;in.gray.peak_mass[0]=-1;require(!run(),"Negative temporal peak accepted");
 }
 {
  // Identical histograms tie: the native search selects the previous ring block.
  auto in=compensation_gain_temporal_fixture::input(4,3);in.options={false,1,1};
  std::fill(in.gray.peak_mass.begin(),in.gray.peak_mass.end(),0.8f);
  auto r=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.previous,in.previous_histogram,in.options);require(r.ok(),"Temporal tie case failed");
  for(std::size_t i=0;i<in.gains.classes.size();++i)for(unsigned c:{1u,2u,4u,5u}){
   float expected=std::fma(0.35f,in.previous.values[c][(i+15)%16]-in.gains.values[c][i],in.gains.values[c][i]);
   require(r.value().values[c][i]==expected,"Temporal tie did not select previous block");
  }
  // The weak-match path uses history at the same index and preserves chroma.
  for(auto& h:in.gray.normalized_histogram)std::fill(h.begin(),h.end(),0);
  r=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.previous,in.previous_histogram,in.options);require(r.ok(),"Temporal weak case failed");
  for(std::size_t i=0;i<16;++i)for(unsigned c=0;c<6;++c){float expected=in.gains.values[c][i];if(c%3==0)expected=std::fma(in.previous.values[c][i]-expected,0.5f,expected);require(r.value().values[c][i]==expected,"Temporal fallback state changed");}
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_history_fixture::input(shape,trial);auto before=in;
  auto status=panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,in.first_frame);
  require(status.ok(),"History refresh failed");require(compensation_history_fixture::hash(in)==compensation_history_fixture::hashes[shape][trial],"Native history refresh changed");
  require(in.gains.values==before.gains.values&&in.gains.classes==before.gains.classes&&in.gray.means==before.gray.means&&in.gray.similarity==before.gray.similarity,"History refresh changed current non-histogram inputs");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned sequence=0;sequence<16;++sequence){
  panostitchkit::DjiCompensationHistory history;
  for(unsigned frame=0;frame<6;++frame){
   auto in=compensation_history_fixture::input(shape,sequence*6+frame);in.first_frame=frame==0;if(frame)in.history=history;
   auto filtered=panostitchkit::smoothDjiCompensationTemporalGains(in.gains,in.gray,in.areas,in.history.gains,in.history.normalized_histogram,{in.first_frame,0.7f,0.4f});require(filtered.ok(),"History sequence temporal filtering failed");in.gains=std::move(filtered.value());
   require(panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,in.first_frame).ok(),"History sequence refresh failed");
   require(compensation_history_fixture::hash(in)==compensation_history_fixture::sequence_hashes[shape][sequence][frame],"Native multi-frame temporal/refresh sequence changed");history=in.history;
  }
 }
 {
  auto in=compensation_history_fixture::input(4,3);in.history={};
  require(panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,true).ok(),"First frame cannot initialize empty history");
  in=compensation_history_fixture::input(4,4);in.history.means[1].pop_back();auto before=compensation_history_fixture::words(in);
  require(!panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,false),"Short history means accepted");require(before==compensation_history_fixture::words(in),"Invalid refresh changed state");
  in=compensation_history_fixture::input(4,4);in.gray.similarity[0]=std::numeric_limits<float>::quiet_NaN();before=compensation_history_fixture::words(in);
  require(!panostitchkit::refreshDjiCompensationHistory(in.gains,in.gray,in.summary,in.history,false),"NaN history similarity accepted");require(before==compensation_history_fixture::words(in),"NaN refresh changed state");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<96;++trial){
  auto in=compensation_gain_spatial_fixture::input(shape,trial);auto before=in;
  auto r=panostitchkit::smoothDjiCompensationSpatialGains(in.gains,in.means,in.blocks);
  require(r.ok(),"Spatial gain filter failed");require(compensation_gain_spatial_fixture::hash(r.value())==compensation_gain_spatial_fixture::hashes[shape][trial],"Native spatial gains changed");
  require(in.gains.values==before.gains.values&&in.means==before.means&&in.blocks.peak_groups==before.blocks.peak_groups,"Spatial filter changed input snapshot");
  require(r.value().gains.classes==in.gains.classes,"Spatial filter changed classes");
  for(unsigned c:{1u,2u,4u,5u}){const auto& v=r.value().gains.values[c];require(v.front()==1&&v.back()==1,"Spatial chroma endpoints changed");for(std::size_t i=1;i+1<v.size();++i)require(v[i]==in.gains.values[c][i],"Spatial filter changed interior chroma");}
 }
 {
  auto in=compensation_gain_spatial_fixture::input(0,1);auto run=[&](){return panostitchkit::smoothDjiCompensationSpatialGains(in.gains,in.means,in.blocks);};
  in.means[1][0]=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN spatial mean accepted");in.means[1][0]=0;
  in.blocks.peak_groups.pop_back();require(!run(),"Short spatial peak groups accepted");
  for(auto& v:in.gains.values)v.resize(1);in.gains.classes.resize(1);for(auto& v:in.means)v.resize(1);require(!run(),"Unsafe single-block spatial filter accepted");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_columns_fixture::input(shape,trial);auto before=in;
  auto r=panostitchkit::extendDjiCompensationGains(in.gains,in.means,in.blocks,in.gray,in.render_width,in.include_dsp);
  require(r.ok(),"Column gain extension failed");require(compensation_gain_columns_fixture::hash(r.value())==compensation_gain_columns_fixture::hashes[shape][trial],"Native column gain extension changed");
  require(in.gains.values==before.gains.values&&in.means==before.means&&in.gray==before.gray&&in.blocks.ends==before.blocks.ends,"Column extension changed inputs");
  require(r.value().render[0]==r.value().render[2]&&r.value().render[1]==r.value().render[3],"Column filter copies differ");
  if(!in.include_dsp)for(const auto& v:r.value().dsp)require(v.empty(),"Unrequested DSP columns generated");
 }
 {
  auto in=compensation_gain_columns_fixture::input(4,7);auto run=[&](){return panostitchkit::extendDjiCompensationGains(in.gains,in.means,in.blocks,in.gray,in.render_width,in.include_dsp);};
  in.render_width=0;require(!run(),"Zero column output width accepted");in.render_width=480;
  in.gray[1][0]=std::numeric_limits<float>::infinity();require(!run(),"Infinite column gray accepted");in.gray[1][0]=0;
  in.blocks.ends[1]=-1;require(!run(),"Negative column block end accepted");in.blocks.ends[1]=0;in.blocks.ends[0]=100;require(!run(),"Descending column block ends accepted");
 }
 for(unsigned shape=0;shape<8;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_gain_column_smoothing_fixture::input(shape,trial);auto before=in;
  auto r=panostitchkit::smoothDjiCompensationColumnGains(in.columns,in.blocks,in.areas,in.classes,in.dsp_width,in.extent);
  require(r.ok(),"Column gain smoothing failed");require(compensation_gain_column_smoothing_fixture::hash(r.value())==compensation_gain_column_smoothing_fixture::hashes[shape][trial],"Native column gain smoothing changed");
  require(in.columns.render==before.columns.render&&in.columns.dsp==before.columns.dsp&&in.areas.coverage==before.areas.coverage,"Column smoothing changed input state");
  if(in.extent<=1)for(const auto& v:r.value().gains)for(float f:v)require(f==1,"Unit planar gain gate changed");
  for(unsigned eye=0;eye<2;++eye)for(std::size_t x=0;x<r.value().gray[eye].size();++x)require(r.value().gray[eye][x]==r.value().columns.render[eye][x*4+3],"Planar gray differs from filtered gray");
 }
 {
  auto in=compensation_gain_column_smoothing_fixture::input(4,7);auto run=[&](){return panostitchkit::smoothDjiCompensationColumnGains(in.columns,in.blocks,in.areas,in.classes,in.dsp_width,in.extent);};
  in.columns.render[3].pop_back();require(!run(),"Short reverse column buffer accepted");
  in=compensation_gain_column_smoothing_fixture::input(4,7);in.areas.coverage[0]=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN column coverage accepted");
  in.areas.coverage[0]=0;in.dsp_width=0;require(!run(),"Zero DSP width accepted for smoothing");
 }
 for(unsigned shape=0;shape<5;++shape)for(unsigned trial=0;trial<64;++trial){
  auto in=compensation_postprocess_fixture::input(shape,trial);auto before=in;
  auto r=panostitchkit::postprocessDjiCompensationGains(in.gains,in.gray,in.blocks,in.areas,in.history,in.column_gray,in.render_width,in.include_dsp,in.extent,in.temporal);
  require(r.ok(),"Complete gain postprocess failed");require(compensation_postprocess_fixture::hash(r.value())==compensation_postprocess_fixture::hashes[shape][trial],"Native complete gain postprocess changed");
  require(in.gains.values==before.gains.values&&in.gray.means==before.gray.means&&in.history.gains.values==before.history.gains.values&&in.history.normalized_histogram==before.history.normalized_histogram&&in.column_gray==before.column_gray&&in.areas.initial_flags==before.areas.initial_flags,"Complete postprocess changed caller state");
 }
 {
  // This native-valid case has a negative mean between interpolation and spatial
  // smoothing. Its original full-function golden guards against rejecting it.
  auto in=compensation_postprocess_fixture::input(1,7);
  auto interpolation=panostitchkit::interpolateDjiCompensationInvalidGains(in.gains,in.gray,in.blocks,in.areas,in.column_gray[0].size());require(interpolation.ok(),"Signed intermediate fixture failed");
  bool negative=false;for(const auto& v:interpolation.value().means)for(float f:v)negative=negative||f<0;require(negative,"Signed intermediate coverage lost");
  in.temporal.first_frame=true;in.history={};
  auto r=panostitchkit::postprocessDjiCompensationGains(in.gains,in.gray,in.blocks,in.areas,in.history,in.column_gray,in.render_width,in.include_dsp,in.extent,in.temporal);require(r.ok(),"First-frame complete postprocess requires unused history");
 }
 {
  auto in=compensation_gain_interpolation_fixture::input(4,12);auto run=[&](){return panostitchkit::interpolateDjiCompensationInvalidGains(in.gains,in.gray,in.blocks,in.areas,in.width);};
  in.blocks.centers[0]=int(in.width);require(!run(),"Out of range interpolation center accepted");in.blocks.centers[0]=0;
  in.gray.normalized_histogram[0][0]=std::numeric_limits<float>::quiet_NaN();require(!run(),"NaN interpolation histogram accepted");in.gray.normalized_histogram[0][0]=0;
  in.areas.initial_flags.pop_back();require(!run(),"Short interpolation reliability flags accepted");
 }
 {
  panostitchkit::DjiCompensationBlockGains gains;panostitchkit::DjiCompensationGrayStatistics gray;panostitchkit::DjiCompensationBlocks blocks;panostitchkit::DjiCompensationAreas areas;
  gains.classes={1};for(auto&v:gains.values)v={1};for(auto&v:gray.means)v={0.5f};for(auto&v:gray.normalized_histogram)v.assign(24,0);blocks.centers={0};areas.initial_flags={1};areas.mismatch={0};
  require(!panostitchkit::interpolateDjiCompensationInvalidGains(gains,gray,blocks,areas,30),"Unsafe single-block interpolation accepted");
  gains.classes.assign(4,1);for(auto&v:gains.values)v.assign(4,1);areas.overlap_valid.assign(4,0);require(!panostitchkit::removeDjiCompensationGainOutliers(gains,areas),"Outlier radius exceeding block count accepted");
 }
#ifdef __APPLE__
 for(std::uint32_t i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(const char* name:{"DJI Studio.app","DualStitcher.framework","openmcv2.framework","libdInfer"})require(path.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"512 native interpolation fixtures, 110016 values; 512 outlier fixtures, 101696 values; 320 connected sequences, 104832 values; 768 temporal fixtures, 126336 values; 768 history fixtures and 128 six-frame sequences, 8544768 values; 768 spatial fixtures, 165024 values; 512 column fixtures, 48108864 values; 512 column smoothing fixtures, 64419840 values; 320 complete postprocess fixtures, 23524912 values; validation and no private runtime passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
