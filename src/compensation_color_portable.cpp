#include "internal/compensation_color_portable.hpp"
#include "internal/temporal_half.hpp"
#include "internal/gpu_image_processing.hpp"
#include "parallel_for_rows.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace panostitchkit::internal {
namespace {
#if defined(__aarch64__)
bool colorNativeHalfEnvironment() noexcept {
 std::uint64_t fpcr;asm volatile("mrs %0, fpcr" : "=r"(fpcr));
 return (fpcr&((3ULL<<22)|(1ULL<<24)|(1ULL<<19)|(1ULL<<26)))==0;
}
float colorNativeHalfRound(float value) noexcept {return static_cast<float>(static_cast<__fp16>(value));}
#endif
}
Result<DjiCompensationColorStatistics> collectCompensationColorPortable(
 ConstImageView a,ConstImageView b,const DjiCompensationHistogram& histogram,
 const DjiCompensationGrayStatistics& gray,const DjiCompensationBlocks& blocks){
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation color inputs");};
 const auto mask=histogram.comparison.view();
 if(!a.validate()||!b.validate()||!mask.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||mask.width!=a.width||mask.height!=a.height||mask.format!=a.format||
    histogram.valid_left.size()!=a.width||histogram.valid_right.size()!=a.width||blocks.column_blocks.size()!=a.width)return invalid();
 auto metadata=[&](unsigned plane,unsigned block){float v;std::memcpy(&v,&gray.metadata[128+plane*64+block],4);return v;};
 bool checked[64]={},blockAccept[64]={};
 for(std::size_t x=0;x<a.width;++x){
  for(int v:{histogram.valid_left[x],histogram.valid_right[x]})if(v<0||v>int(a.height))return invalid();
  int block=blocks.column_blocks[x];if(block<0||block>=64||gray.metadata[384+block]>4)return invalid();
  if(!checked[block]){
   for(unsigned plane=0;plane<4;++plane){float v=metadata(plane,block);if(!std::isfinite(v)||v<0)return invalid();}
   checked[block]=true;blockAccept[block]=metadata(1,block)>=0.99f && metadata(0,block)>=0.75f &&
    std::abs(metadata(2,block)-metadata(3,block))<0.3f && gray.metadata[384+block]!=4;
  }
 }
 const auto w=a.width;const int h=int(a.height);
 DjiCompensationColorStatistics out;out.counts.resize(w*4);out.y.resize(w*4);out.cr.resize(w*4);out.cb.resize(w*4);
 float normalized[256];for(unsigned i=0;i<256;++i)normalized[i]=float(i)/255.f;
 const float alpha=halfRound(0.99f);
 auto read=[&](ConstImageView image,std::size_t x,int row,float* c){
  const auto* p=image.data+std::size_t(row)*image.row_stride+x*4;
  for(unsigned i=0;i<4;++i)c[i]=normalized[p[image.format==PixelFormat::bgra8 && i<3?2-i:i]];
 };
 constexpr std::size_t tile_width=8;
 struct Column {int start,end;bool accept;float sums[4][3]={};int counts[4]={};};
 auto processTiles=[&](std::size_t begin,std::size_t finish,auto roundHalf){
  for(auto tile=begin;tile<finish;++tile){
   const auto first=tile*tile_width,last=std::min(first+tile_width,w);
   Column columns[tile_width];int first_row=h,last_row=0;
   for(auto x=first;x<last;++x){auto& column=columns[x-first];
    column.start=h-histogram.valid_right[x];column.end=histogram.valid_left[x];
    const float overlap=std::clamp(float(column.end-column.start)/float(h),0.f,1.f);
    column.accept=blockAccept[blocks.column_blocks[x]]&&overlap>0.95f;
    first_row=std::min(first_row,column.start);last_row=std::max(last_row,column.end);
   }
   for(int row=first_row;row<last_row;++row)for(auto x=first;x<last;++x){
    auto& column=columns[x-first];const int start=column.start,end=column.end;
    if(row<start||row>=end)continue;
    const auto maskValue=mask.data[std::size_t(row)*mask.row_stride+x*4+(mask.format==PixelFormat::bgra8?2:0)];
    if(!(normalized[maskValue]>0.5f || column.accept))continue;
    float l[4],r[4];read(a,x,row,l);read(b,x,row,r);
    const bool vl=!(l[3]<alpha),vr=!(r[3]<alpha);
    auto ycc=[](float* c,bool valid,float* result){
     for(unsigned i=0;i<3;++i)c[i]*=float(valid);
     const float y=std::fma(c[2],0.114f,std::fma(c[1],0.587f,c[0]*0.299f));
     result[0]=y;result[1]=std::fma(c[0]-y,0.713f,0.5f);result[2]=std::fma(c[2]-y,0.564f,0.5f);
    };
    float left[3],right[3];ycc(l,vl,left);ycc(r,vr,right);
    auto add=[&](unsigned plane,const float* values){++column.counts[plane];for(unsigned c=0;c<3;++c)column.sums[plane][c]=roundHalf(column.sums[plane][c]+values[c]);};
    if(vl && vr && row>=start+4 && row<end-4){add(1,left);add(2,right);}
    if(vl)add(0,left);if(vr)add(3,right);
   }
   for(auto x=first;x<last;++x){const auto& column=columns[x-first];
    for(unsigned plane=0;plane<4;++plane){const auto i=x+plane*w;
     out.counts[i]=column.counts[plane];out.y[i]=column.sums[plane][0];out.cr[i]=column.sums[plane][1];out.cb[i]=column.sums[plane][2];}
   }
  }
 };
#if defined(__aarch64__)
 const bool nativeHalf=useFastGpuImageProcessing;
#endif
 parallelForRows((w+tile_width-1)/tile_width,[&](std::size_t begin,std::size_t finish){
#if defined(__aarch64__)
  if(nativeHalf&&colorNativeHalfEnvironment()){
   processTiles(begin,finish,[](float value){return colorNativeHalfRound(value);});return;
  }
#endif
  processTiles(begin,finish,[](float value){return halfRound(value);});
 });
 return out;
}
}
