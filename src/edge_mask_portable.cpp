#include "internal/edge_mask_portable.hpp"
#include "internal/temporal_half.hpp"
#include "internal/edge_mask_byte_tables.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>

namespace panostitchkit::internal {
Result<DjiEdgeCompensationMaskStatistics> collectEdgeMaskPortable(
    ConstImageView a, ConstImageView b, float threshold) {
 if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height ||
    a.format!=b.format || !hasAlpha(a.format) || a.width<32 || a.width>16384 ||
    a.height>16384 || !std::isfinite(threshold) || threshold<0 || threshold>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid edge mask images");
 DjiEdgeCompensationMaskStatistics out;
 auto& mask=out.mask;mask.width=a.width;mask.height=a.height;
 mask.format=PixelFormat::rgba8;mask.row_stride=a.width*4;
 mask.pixels.resize(mask.row_stride*mask.height);
 for(auto& column:out.columns)column.resize(a.width);
 // The normalized half values are monotonic. Convert the exact shader
 // difference comparison to inclusive byte intervals once per invocation;
 // this removes three software half conversions per image pixel.
 const EdgeMaskByteTables tables(threshold);
 const auto& normalized=tables.normalized;
 const auto& lower=tables.lower;const auto& upper=tables.upper;
 const float alpha=tables.alpha;
 // Column sums are exact integers: the Metal mask contains only zero and one,
 // and the supported height is below binary32's exact integer range.
 // Each worker owns complete column tiles and their integer bins. Walking
 // across a cache line before advancing to the next row avoids repeatedly
 // fetching the full image for neighboring columns, without an atomic merge.
 constexpr std::size_t tile_width=16;
 parallelForRows((a.width+tile_width-1)/tile_width,[&](std::size_t begin,std::size_t end){
  for(auto tile=begin;tile<end;++tile)for(std::size_t y=0;y<a.height;++y)for(auto x=tile*tile_width;x<std::min((tile+1)*tile_width,a.width);++x){
   const auto* p=a.data+y*a.row_stride+x*4;
   const auto* q=b.data+y*b.row_stride+x*4;
   const bool left=normalized[p[3]]>alpha,right=normalized[q[3]]>alpha;
   // Both images share their format; max RGB difference is channel-order invariant.
   const bool match=left && right && p[0]>=lower[q[0]] && p[0]<=upper[q[0]] &&
    p[1]>=lower[q[1]] && p[1]<=upper[q[1]] && p[2]>=lower[q[2]] && p[2]<=upper[q[2]];
   auto* target=mask.pixels.data()+y*mask.row_stride+x*4;
   target[0]=left?255:0;target[1]=right?255:0;target[2]=match?255:0;
   out.columns[0][x]+=left;out.columns[1][x]+=right;out.columns[2][x]+=match;
  }
 });
 return out;
}
}
