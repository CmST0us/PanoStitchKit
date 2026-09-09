#pragma once
#include "panostitchkit/pis_flow_ai_warp.hpp"
#include "stage_profile.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace panostitchkit::internal {
inline Result<DjiCompensationAnalyzedImages> analyzePreparedOrdinaryStatistics(
 const DjiPreparedOrdinaryStatistics& input,const DjiCompensationImageState& state,
 const DjiCompensationImageOptions& options) {
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 const auto w=input.width,h=input.height;
 const auto invalid=[] {return Status::error(ErrorCode::invalid_argument,"Invalid prepared ordinary statistics");};
 if(!w || w>16384 || !h || h>16384 || input.gray.size()!=w*4 ||
    input.thresholds!=std::array<float,2>{options.masked_threshold,options.valid_threshold})return invalid();
 for(float value:input.thresholds)if(!std::isfinite(value) || value<0 || value>1)return invalid();
 for(const auto& column:input.columns){
  if(column.size()!=w)return invalid();
  for(auto value:column)if(value<0 || std::size_t(value)>h)return invalid();
 }
 for(std::size_t x=0;x<w;++x)for(unsigned c=0;c<4;++c){
  const float value=input.gray[x*4+c];
  if(!std::isfinite(value) || value<0 || value>float(h))return invalid();
 }
 const auto bw=std::max<std::size_t>(w/64,1);
 for(const auto& histogram:input.histogram){
  if(histogram.size()!=64*24)return invalid();
  for(unsigned block=0;block<64;++block){
   const auto first=std::min(block*bw,w),last=block==63?w:std::min((block+1)*bw,w);
   for(unsigned bin=0;bin<24;++bin){const auto value=histogram[block*24+bin];
    if(value<0 || std::size_t(value)>h*(last-first))return invalid();}
  }
 }
 for(const auto& color:input.colors){
  if(color.counts.size()!=w*4 || color.y.size()!=w*4 || color.cr.size()!=w*4 || color.cb.size()!=w*4)return invalid();
  for(auto count:color.counts)if(count<0 || std::size_t(count)>h)return invalid();
  for(const auto* channel:{&color.y,&color.cr,&color.cb})for(float value:*channel)
   if(!std::isfinite(value) || value<0 || value>float(h))return invalid();
 }
 StageProfile profile;
 DjiCompensationHistogram partial;
 partial.valid_left=input.columns[0];partial.valid_right=input.columns[1];partial.matches=input.columns[2];
 DjiCompensationHistogramSummary summary;summary.histogram=input.histogram;
 for(unsigned eye=0;eye<2;++eye){summary.gray[eye].resize(w);summary.reversed_gray[eye].resize(w);
  for(std::size_t x=0;x<w;++x){
   // Same multiply, add and division as reduceDjiCompensationHistogram.
   const float value=(input.gray[x*4+eye*2]*255.0f)/(input.gray[x*4+eye*2+1]+9.999999747378752e-6f);
   if(!std::isfinite(value))return invalid();
   summary.gray[eye][x]=value;summary.reversed_gray[eye][w-1-x]=value;
  }
 }
 auto boundary=searchDjiCompensationBoundary(summary,partial,h,options.block_width,state.centers,options.curve_alpha);
 if(!boundary)return boundary.status();
 auto gray=calculateDjiCompensationGrayStatistics(boundary.value().filtered,boundary.value().blocks,
  boundary.value().areas,options.block_width,state.current_means,.35f);if(!gray)return gray.status();
 profile.mark("cpst_boundary_gray");
 std::array<bool,64> accept{};
 for(unsigned block=0;block<64;++block){
  float values[4];for(unsigned plane=0;plane<4;++plane)
   std::memcpy(&values[plane],&gray.value().metadata[128+plane*64+block],4);
  accept[block]=values[1]>=.99f && values[0]>=.75f && std::abs(values[2]-values[3])<.3f &&
   gray.value().metadata[384+block]!=4;
 }
 auto color=input.colors[0];
 for(std::size_t x=0;x<w;++x){
  const auto block=boundary.value().blocks.column_blocks[x];
  if(block<0 || block>=64)return invalid();
  if(!accept[block])continue;
  // Candidate 1 already applies the exact per-column overlap > .95 test.
  for(unsigned plane=0;plane<4;++plane){const auto at=plane*w+x;
   color.counts[at]=input.colors[1].counts[at];color.y[at]=input.colors[1].y[at];
   color.cr[at]=input.colors[1].cr[at];color.cb[at]=input.colors[1].cb[at];
  }
 }
 profile.mark("cpst_color_select");
 auto frame=solveDjiCompensationFrame(color,gray.value(),boundary.value().blocks,boundary.value().areas,
  state.history,boundary.value().filtered,options.render_width,options.include_dsp,options.extent,state.first_frame);
 if(!frame)return frame.status();profile.mark("cpst_solve");
 DjiCompensationAnalyzedImages result;result.state.centers=boundary.value().blocks.centers;
 result.state.current_means=frame.value().output.means;result.state.history=frame.value().history;result.state.first_frame=false;
 result.boundary=std::move(boundary).value();result.frame=std::move(frame).value();return result;
}
} // namespace panostitchkit::internal
