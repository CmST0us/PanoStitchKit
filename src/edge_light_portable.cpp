#include "internal/edge_light_portable.hpp"
#include "internal/edge_mask_portable.hpp"
#include "internal/edge_mask_byte_tables.hpp"
#include "internal/temporal_half.hpp"
#include "internal/metal_reciprocal.hpp"
#include "internal/gpu_image_processing.hpp"
#include "internal/stage_profile.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
namespace panostitchkit::internal {
namespace {
#if defined(__aarch64__)
bool edgeLightNativeHalfEnvironment() noexcept {
 std::uint64_t fpcr;
 asm volatile("mrs %0, fpcr" : "=r"(fpcr));
 // IEEE half, round-to-nearest-even, with float and half subnormals enabled.
 // Check on the worker: a reused worker need not share the caller's FPCR.
 constexpr std::uint64_t incompatible=(3ULL<<22)|(1ULL<<24)|(1ULL<<19)|(1ULL<<26);
 return (fpcr&incompatible)==0;
}
float edgeLightNativeHalfRound(float value) noexcept {
 const __fp16 rounded=static_cast<__fp16>(value);
 return static_cast<float>(rounded);
}
#endif
}
Result<DjiEdgeCompensationLightStatistics> collectEdgeLightPortable(
 ConstImageView a,ConstImageView mask,const std::vector<std::int32_t>& left,
 const std::vector<std::int32_t>& right,std::int32_t eye){
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid edge light inputs");};
 if(!a.validate()||!mask.validate()||!hasAlpha(a.format)||mask.format!=PixelFormat::rgba8||
    a.width!=mask.width||a.height!=mask.height||a.width>1920||a.height>16384||
    left.size()!=a.width||right.size()!=a.width||(eye!=0&&eye!=1))return invalid();
 const auto w=a.width;const int h=int(a.height);
 for(std::size_t x=0;x<w;++x)if(left[x]<0||right[x]<0||left[x]>h||right[x]>h)return invalid();
 DjiEdgeCompensationLightStatistics out;
 for(auto& curve:out.curves)curve.resize(w);
 out.histogram.resize(1024);out.infos.resize(32*1920);
 // Each column owns its bins; merge exact integer counts after parallel work.
 std::vector<std::int32_t> bins(w*16);
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=halfRound(float(i)/255.f);
 // A tile preserves the original y-order of every half accumulation while
 // reading neighboring pixels together. Per-column state stays in L1.
 constexpr std::size_t tile_width=8;
 const unsigned red_channel=a.format==PixelFormat::bgra8?2:0,blue_channel=2-red_channel;
 struct Column {
  int overlap,start,lo,hi;float missing,invSpan,edge;
  int counts[8]={};float sums[8][3]={},luminance=0;
 };
 auto processTiles=[&](std::size_t begin,std::size_t finish,auto roundHalf){
  for(auto tile=begin;tile<finish;++tile){
   const auto first=tile*tile_width,last=std::min(first+tile_width,w);
   Column columns[tile_width];int first_y=h,last_y=0;
   for(auto x=first;x<last;++x){
   int overlap=std::max(left[x]-h+right[x],0);
   int start=h-right[x],end=left[x],lo=start,hi=end;
   float missing=std::fma(-float(overlap),metalFastReciprocal(float(h)),1.f);
   if(eye==0&&missing>.3f)lo=std::clamp(start-int(std::ceil(float(h)*.05f)),0,h);
   else if(eye!=0&&missing>.3f)hi=std::clamp(end+int(std::ceil(float(h)*.05f)),0,h);
   if(missing>1e-4f){lo=std::clamp(start+4,0,h);hi=std::clamp(end-4,0,h);}
   float invSpan=overlap>1?metalFastReciprocal(float(overlap)-1.f):0.f;
   float edge=overlap>0?std::max(.1f,4.f*metalFastReciprocal(float(overlap))):.1f;
   auto& column=columns[x-first];column.overlap=overlap;column.start=start;
   column.lo=lo;column.hi=hi;column.missing=missing;column.invSpan=invSpan;column.edge=edge;
   first_y=std::min(first_y,lo);last_y=std::max(last_y,hi);
   }
   for(int y=first_y;y<last_y;++y)for(auto x=first;x<last;++x){
    auto& column=columns[x-first];if(y<column.lo||y>=column.hi)continue;
    const auto overlap=column.overlap,start=column.start;
    const float missing=column.missing,invSpan=column.invSpan,edge=column.edge;
    auto& counts=column.counts;auto& sums=column.sums;auto& luminance=column.luminance;
    const auto* p=a.data+std::size_t(y)*a.row_stride+x*4;
    if(normalized[p[3]]<.99f)continue;
    float t=overlap>1?std::clamp((float(y)-float(start))*invSpan,0.f,1.f):0.f;
    if((missing<.3f||(t>.1f&&t<.9f)) && !(normalized[mask.data[std::size_t(y)*mask.row_stride+x*4]]>.5f))continue;
    float r=normalized[p[red_channel]],g=normalized[p[1]],b=normalized[p[blue_channel]];
    float Y=std::fma(b,.114f,std::fma(g,.587f,r*.299f));
    float color[]={roundHalf(Y),roundHalf(std::fma(r-Y,.713f,.5f)),roundHalf(std::fma(b-Y,.564f,.5f))};
    bool regions[]={t<edge,t<.3f,t>=.05f&&t<.35f,t>=.2f&&t<.6f,t>=.4f&&t<.8f,t>=.65f&&t<.95f,t>=.7f,t>=1.f-edge};
    for(unsigned region=0;region<8;++region)if(regions[region]){++counts[region];for(unsigned c=0;c<3;++c)sums[region][c]=roundHalf(sums[region][c]+color[c]);}
    if(t>=.3f&&t<.7f){luminance+=color[0];++bins[x*16+std::clamp(int(std::fma(Y,15.f,.5f)),0,15)];}
   }
   for(auto x=first;x<last;++x){
   auto& column=columns[x-first];auto& counts=column.counts;auto& sums=column.sums;
   auto overlap=column.overlap;auto luminance=column.luminance;
   for(unsigned region=0;region<8;++region){
    for(unsigned c=0;c<3;++c)out.infos[(c*8+region)*1920+x]=sums[region][c];
    out.infos[(24+region)*1920+x]=float(counts[region]);
   }
   float curve=luminance*255.f*metalFastReciprocal(std::fma(float(overlap),.4f,1e-5f));
   out.curves[0][x]=curve;out.curves[1][w-1-x]=curve;
   }
  }
 };
 // Capture this invocation's opt-in before starting parallel workers; the
 // thread-local rendering scope is intentionally not global state.
#if defined(__aarch64__)
 const bool nativeHalf=useFastGpuImageProcessing;
#endif
 parallelForRows((w+tile_width-1)/tile_width,[&](std::size_t begin,std::size_t finish){
#if defined(__aarch64__)
  if(nativeHalf&&edgeLightNativeHalfEnvironment()){
   processTiles(begin,finish,[](float value){return edgeLightNativeHalfRound(value);});
   return;
  }
#endif
  processTiles(begin,finish,[](float value){return halfRound(value);});
 });
 for(std::size_t x=0;x<w;++x){auto block=std::min(x/std::max(w/64,std::size_t(1)),std::size_t(63));
  for(unsigned bin=0;bin<16;++bin)out.histogram[block*16+bin]+=bins[x*16+bin];}
 return out;
}
Result<DjiEdgeCompensationFrameInput> collectEdgeFrameInputPortable(
 ConstImageView a,ConstImageView b,float threshold){
 if(!a.validate() || !b.validate() || a.width!=b.width || a.height!=b.height ||
    a.format!=b.format || !hasAlpha(a.format) || a.width<32 || a.width>1920 ||
    a.height>16384 || !std::isfinite(threshold) || threshold<0 || threshold>1)
  return Status::error(ErrorCode::invalid_argument,"Invalid fused edge statistics images");
 const auto w=a.width;const int h=int(a.height);
 DjiEdgeCompensationFrameInput out;
 for(auto& v:out.columns)v.resize(w);
 for(auto& v:out.curves)v.resize(w);
 for(auto& v:out.histogram)v.resize(1024);
 for(auto& v:out.light_infos)v.resize(32*1920);
 std::array<std::vector<std::int32_t>,2> bins;
 for(auto& v:bins)v.resize(w*16);
 const EdgeMaskByteTables tables(threshold);
 const auto& normalized=tables.normalized;
 const unsigned red_channel=a.format==PixelFormat::bgra8?2:0,blue_channel=2-red_channel;
 const ConstImageView images[]={a,b};
 constexpr std::size_t tile_width=8;
 struct Column {
  int overlap,start,lo,hi;float missing,invSpan,edge;
  int counts[8]={};float sums[8][3]={},luminance=0;
 };
 auto processTiles=[&](std::size_t begin,std::size_t finish,auto roundHalf){
  for(auto tile=begin;tile<finish;++tile){
   const auto first=tile*tile_width,last=std::min(first+tile_width,w);
   // Light statistics depend only on this tile's column counts. Finish those
   // counts first, then consume both eyes while their pixels remain nearby in
   // cache. No full-image mask or intermediate worker barrier is needed.
   for(int y=0;y<h;++y)for(auto x=first;x<last;++x){
    const auto* p=a.data+std::size_t(y)*a.row_stride+x*4;
    const auto* q=b.data+std::size_t(y)*b.row_stride+x*4;
    const bool left=normalized[p[3]]>tables.alpha,right=normalized[q[3]]>tables.alpha;
    const bool match=left && right && p[0]>=tables.lower[q[0]] && p[0]<=tables.upper[q[0]] &&
     p[1]>=tables.lower[q[1]] && p[1]<=tables.upper[q[1]] && p[2]>=tables.lower[q[2]] && p[2]<=tables.upper[q[2]];
    out.columns[0][x]+=left;out.columns[1][x]+=right;out.columns[2][x]+=match;
   }
   Column columns[2][tile_width];int first_y=h,last_y=0;
   for(unsigned eye=0;eye<2;++eye)for(auto x=first;x<last;++x){
    int overlap=std::max(out.columns[0][x]-h+out.columns[1][x],0);
    int start=h-out.columns[1][x],end=out.columns[0][x],lo=start,hi=end;
    float missing=std::fma(-float(overlap),metalFastReciprocal(float(h)),1.f);
    if(eye==0&&missing>.3f)lo=std::clamp(start-int(std::ceil(float(h)*.05f)),0,h);
    else if(eye!=0&&missing>.3f)hi=std::clamp(end+int(std::ceil(float(h)*.05f)),0,h);
    if(missing>1e-4f){lo=std::clamp(start+4,0,h);hi=std::clamp(end-4,0,h);}
    auto& column=columns[eye][x-first];column.overlap=overlap;column.start=start;
    column.lo=lo;column.hi=hi;column.missing=missing;
    column.invSpan=overlap>1?metalFastReciprocal(float(overlap)-1.f):0.f;
    column.edge=overlap>0?std::max(.1f,4.f*metalFastReciprocal(float(overlap))):.1f;
    first_y=std::min(first_y,lo);last_y=std::max(last_y,hi);
   }
   // Interleave independent eyes, never rows within a column: every half sum
   // and luminance accumulation retains the public collector's exact y order.
   for(int y=first_y;y<last_y;++y)for(auto x=first;x<last;++x){
    // The old RGBA mask's R channel is first-eye validity, including when the
    // second eye is being analyzed. Its match/B channel is used only above.
    const bool maskValid=normalized[a.data[std::size_t(y)*a.row_stride+x*4+3]]>tables.alpha;
    for(unsigned eye=0;eye<2;++eye){
     auto& column=columns[eye][x-first];if(y<column.lo||y>=column.hi)continue;
     const auto& input=images[eye];const auto* p=input.data+std::size_t(y)*input.row_stride+x*4;
     if(normalized[p[3]]<.99f)continue;
     const auto overlap=column.overlap,start=column.start;
     float t=overlap>1?std::clamp((float(y)-float(start))*column.invSpan,0.f,1.f):0.f;
     if((column.missing<.3f||(t>.1f&&t<.9f)) && !maskValid)continue;
     float r=normalized[p[red_channel]],g=normalized[p[1]],blue=normalized[p[blue_channel]];
     float Y=std::fma(blue,.114f,std::fma(g,.587f,r*.299f));
     float color[]={roundHalf(Y),roundHalf(std::fma(r-Y,.713f,.5f)),roundHalf(std::fma(blue-Y,.564f,.5f))};
     const float edge=column.edge;
     bool regions[]={t<edge,t<.3f,t>=.05f&&t<.35f,t>=.2f&&t<.6f,t>=.4f&&t<.8f,t>=.65f&&t<.95f,t>=.7f,t>=1.f-edge};
     for(unsigned region=0;region<8;++region)if(regions[region]){
      ++column.counts[region];
      for(unsigned c=0;c<3;++c)column.sums[region][c]=roundHalf(column.sums[region][c]+color[c]);
     }
     if(t>=.3f&&t<.7f){column.luminance+=color[0];++bins[eye][x*16+std::clamp(int(std::fma(Y,15.f,.5f)),0,15)];}
    }
   }
   for(unsigned eye=0;eye<2;++eye)for(auto x=first;x<last;++x){
    const auto& column=columns[eye][x-first];
    for(unsigned region=0;region<8;++region){
     for(unsigned c=0;c<3;++c)out.light_infos[eye][(c*8+region)*1920+x]=column.sums[region][c];
     out.light_infos[eye][(24+region)*1920+x]=float(column.counts[region]);
    }
    float curve=column.luminance*255.f*metalFastReciprocal(std::fma(float(column.overlap),.4f,1e-5f));
    out.curves[eye*2][x]=curve;out.curves[eye*2+1][w-1-x]=curve;
   }
  }
 };
#if defined(__aarch64__)
 const bool nativeHalf=useFastGpuImageProcessing;
#endif
 parallelForRows((w+tile_width-1)/tile_width,[&](std::size_t begin,std::size_t finish){
#if defined(__aarch64__)
  if(nativeHalf&&edgeLightNativeHalfEnvironment()){
   processTiles(begin,finish,[](float value){return edgeLightNativeHalfRound(value);});return;
  }
#endif
  processTiles(begin,finish,[](float value){return halfRound(value);});
 });
 for(std::size_t x=0;x<w;++x){const auto block=std::min(x/std::max(w/64,std::size_t(1)),std::size_t(63));
  for(unsigned eye=0;eye<2;++eye)for(unsigned bin=0;bin<16;++bin)out.histogram[eye][block*16+bin]+=bins[eye][x*16+bin];
 }
 return out;
}
Result<DjiEdgeCompensationFrame> analyzeEdgeImagesPortable(ConstImageView first,ConstImageView second,
 const DjiEdgeCompensationFrameState& state,DjiEdgeCompensationFrameOptions options,float threshold){
 if(options.height!=first.height||first.width>1920)return Status::error(ErrorCode::invalid_argument,"Invalid edge DSP geometry");
 StageProfile profile;
 const char* fused=std::getenv("PSK_FUSED_EDGE_STATISTICS");
 if(!fused || std::strcmp(fused,"0")!=0){
  auto input=collectEdgeFrameInputPortable(first,second,threshold);if(!input)return input.status();
  profile.mark("cpst_edge_collect");
  auto result=analyzeDjiEdgeCompensationFrame(input.value(),state,options);
  profile.mark("cpst_edge_solve");return result;
 }
 // Diagnostic A/B route retains the independently callable public kernels.
 auto mask=collectEdgeMaskPortable(first,second,threshold);if(!mask)return mask.status();
 DjiEdgeCompensationFrameInput input;input.columns=mask.value().columns;ConstImageView images[]={first,second};
 for(unsigned eye=0;eye<2;++eye){auto light=collectEdgeLightPortable(images[eye],mask.value().mask.view(),input.columns[0],input.columns[1],eye);
  if(!light)return light.status();input.curves[eye*2]=std::move(light.value().curves[0]);input.curves[eye*2+1]=std::move(light.value().curves[1]);
  input.histogram[eye]=std::move(light.value().histogram);input.light_infos[eye]=std::move(light.value().infos);
 }
 profile.mark("cpst_edge_collect");
 auto result=analyzeDjiEdgeCompensationFrame(input,state,options);
 profile.mark("cpst_edge_solve");return result;
}
}
