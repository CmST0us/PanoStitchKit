#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/compensation_histogram.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace pano::recipes::studio1211 {

Result<CompensationHistogramSummary> reduceHistogram(const CompensationHistogram& in){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.reduceHistogram"};
 const auto w=in.validLeft.size();
 if(!w||w>16384||in.validRight.size()!=w||in.matches.size()!=w||in.gray.size()!=w*4||in.histogram.size()!=w*48)
  return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid partial histogram dimensions");
 for(float v:in.gray)if(!std::isfinite(v)||v<0)return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid partial gray statistic");
 for(auto v:in.histogram)if(v<0||v>16384)return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid partial histogram count");
 CompensationHistogramSummary out;
 for(unsigned eye=0;eye<2;++eye){out.gray[eye].resize(w);out.reversedGray[eye].resize(w);out.histogram[eye].resize(64*24,0);}
 const auto blockWidth=std::max<std::size_t>(w/64,1);
 for(std::size_t x=0;x<w;++x){
  const auto block=std::min<std::size_t>(x/blockWidth,63);
  for(unsigned eye=0;eye<2;++eye){
   const float value=(in.gray[x*4+eye*2]*255.0f)/(in.gray[x*4+eye*2+1]+9.999999747378752e-6f);
   if(!std::isfinite(value))return makeError(domain::contracts, ErrorCode::invalidArgument, "Partial gray average overflow");
   out.gray[eye][x]=value;out.reversedGray[eye][w-1-x]=value;
   for(unsigned bin=0;bin<24;++bin)out.histogram[eye][block*24+bin]+=in.histogram[x*48+eye*24+bin];
  }
 }
 return out;
}
Status filterGrayCurves(CompensationHistogramSummary& in,float alpha){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 const auto w=in.gray[0].size();
 if(!w||w>16384||!std::isfinite(alpha)||alpha<0||alpha>1)
  return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation curve filter parameters");
 for(unsigned eye=0;eye<2;++eye){
  if(in.gray[eye].size()!=w||in.reversedGray[eye].size()!=w)return makeError(domain::contracts, ErrorCode::invalidArgument, "Compensation curve sizes differ");
  for(auto* v:{&in.gray[eye],&in.reversedGray[eye]})for(float x:*v)if(!std::isfinite(x)||x<0||x>255)return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation gray curve value");
 }
 for(unsigned eye=0;eye<2;++eye){
  auto& forward=in.gray[eye];auto& reverse=in.reversedGray[eye];
  for(std::size_t i=0;i<w;++i){const auto previous=i?i-1:w-1;
   forward[i]=std::fma(alpha,forward[previous]-forward[i],forward[i]);
   reverse[i]=std::fma(alpha,reverse[previous]-reverse[i],reverse[i]);
  }
  for(std::size_t i=0;i<w;++i)forward[i]=(reverse[w-1-i]+forward[i])*0.5f;
 }
 return success();
}

Result<CompensationBlocks> adjustBlocks(std::size_t width,std::size_t blockWidth,
 const std::vector<std::int32_t>& centers,const std::vector<std::int32_t>& peaks){
 const auto n=centers.size();
 if(!width||width>16384||!blockWidth||blockWidth>width||!n||n>width/blockWidth||!std::is_sorted(peaks.begin(),peaks.end()))
  return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation block geometry");
 for(auto* v:{&centers,&peaks})for(auto x:*v)if(x<0||x>=int(width))return makeError(domain::contracts, ErrorCode::invalidArgument, "Compensation block coordinate out of range");
 CompensationBlocks out;out.centers=centers;out.ends.resize(n);out.peakGroups.resize(n,0);out.columnBlocks.resize(width);
 for(std::size_t i=0;i<n;++i)out.ends[i]=i+1<n?int((i+1)*blockWidth):int(width);
 if(!peaks.empty()){
  auto desired=out.ends;std::vector<int> distance(n,2147483647);
  for(int peak:peaks){const int block=(peak-int(blockWidth/2))/int(blockWidth);
   if(block>=0&&block<int(n)){int d=std::abs(peak-out.ends[block]);if(d<distance[block]){distance[block]=d;desired[block]=peak;}}
  }
  for(std::size_t i=0;i+1<n;++i){
   out.ends[i]=std::clamp(desired[i],int(i*blockWidth+blockWidth/2),int((i+2)*blockWidth-blockWidth/2));
   out.centers[i]=(out.ends[(i+n-1)%n]%int(width)+out.ends[i])/2;
  }
  std::size_t block=0;
  for(std::size_t peak=0;peak<peaks.size();++peak){
   while(block<n){out.peakGroups[block]=peak+1==peaks.size()?out.peakGroups[0]:int(peak);
    const bool reached=out.ends[block]>=peaks[peak];++block;if(reached)break;
   }
  }
 }
 std::size_t x=0;for(std::size_t block=0;block<n;++block)while(x<std::size_t(out.ends[block]))out.columnBlocks[x++]=int(block);
 return out;
}

Result<CompensationAreas> evaluateAreas(std::size_t height,
 const std::vector<std::int32_t>& left,const std::vector<std::int32_t>& right,
 const std::vector<std::int32_t>& matches,const std::vector<std::int32_t>& ends){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 const auto w=left.size(),n=ends.size();
 if(!height||height>16384||!w||w>16384||right.size()!=w||matches.size()!=w||!n||n>w||!std::is_sorted(ends.begin(),ends.end())||ends.front()<0||ends.back()!=int(w))
  return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation area geometry");
 for(auto* v:{&left,&right,&matches})for(int x:*v)if(x<0||x>int(height))return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation column count");
 CompensationAreas out;out.overlapValid.resize(n,0);out.usable.resize(n,1);out.initialFlags.resize(n,1);out.mismatch.resize(n);out.coverage.resize(n);
 float mismatch=0,coverage=0;int start=0;const float h=float(height);
 for(std::size_t block=0;block<n;++block){
  int valid=0;
  for(int x=start;x<ends[block];++x){
   float overlap=float(std::clamp(left[x]+right[x]-int(height),0,int(height)));
   valid+=overlap/h>=0.699999988079071f;
   coverage+=overlap/(h+9.999999974752427e-7f);
   mismatch+=1.0f-(float(matches[x])+9.999999747378752e-5f)/(overlap+9.999999747378752e-5f);
  }
  float size=static_cast<float>(double(ends[block]-start)+1e-6);
  // Original accumulators carry the previous block's normalized value forward.
  mismatch/=size;float valid_ratio=float(valid)/size;
  if(double(valid_ratio)>0.45)out.overlapValid[block]=1;
  if(double(mismatch)>(out.overlapValid[block]?0.7:0.3))out.usable[block]=0;
  coverage/=size;out.mismatch[block]=std::clamp(mismatch,0.0f,1.0f);out.coverage[block]=std::clamp(coverage,0.0f,1.0f);
  start=ends[block];
 }
 out.usable.front()=out.usable.back()=0;
 for(std::size_t block=0;block<n;++block)if(out.usable[block]){
  const auto previous=(block+n-1)%n,next=(block+1)%n;
  if(!out.usable[previous]||!out.usable[next]){
   double center=out.overlapValid[block]?-0.7:-0.3;
   double radius=out.overlapValid[block]?0.10000000149011612:0.15000000596046448;
   if(std::abs(double(out.mismatch[block])+center)<radius)out.usable[block]=0;
  }
 }
 return out;
}

Result<CompensationBoundary> searchBoundary(const CompensationHistogramSummary& summary,
 const CompensationHistogram& partial,std::size_t height,std::size_t blockWidth,
 const std::vector<std::int32_t>& centers,float alpha){
    ProfileScope profile{"cpu.searchBoundary"};
 const auto w=summary.gray[0].size();
 if(w!=partial.validLeft.size())return makeError(domain::contracts, ErrorCode::invalidArgument, "Boundary curve and count widths differ");
 auto geometry=adjustBlocks(w,blockWidth,centers,{});if(!geometry)return std::move(geometry).error();
 CompensationBoundary out;out.filtered=summary;
 auto status=filterGrayCurves(out.filtered,alpha);if(!status)return std::move(status).error();
 std::vector<std::pair<int,float>> candidates;
 for(std::size_t i=0;i+1<w;++i){float strength=std::abs(out.filtered.gray[0][i+1]-out.filtered.gray[0][i]);if(strength>0.699999988079071f)candidates.emplace_back(int(i),strength);}
 // Native comparator has no coordinate tie-breaker. Its libc++ sort order is
 // covered by the reference tests, including dense equal-strength candidates.
 std::sort(candidates.begin(),candidates.end(),[](const auto&a,const auto&b){return a.second>b.second;});
 std::vector<bool> suppressed(w,false);
 for(auto p:candidates)if(!suppressed[p.first]){
  out.peaks.push_back(p.first);
  const int first=std::max(0,p.first-int(blockWidth)),last=std::min(int(w)-1,p.first+int(blockWidth));
  for(int i=first;i<=last;++i)suppressed[i]=true;
 }
 std::sort(out.peaks.begin(),out.peaks.end());
 auto blocks=adjustBlocks(w,blockWidth,centers,out.peaks);if(!blocks)return std::move(blocks).error();out.blocks=std::move(blocks).value();
 auto areas=evaluateAreas(height,partial.validLeft,partial.validRight,partial.matches,out.blocks.ends);if(!areas)return std::move(areas).error();out.areas=std::move(areas).value();
 return out;
}

Result<CompensationGrayStatistics> calculateGrayStatistics(
 const CompensationHistogramSummary& summary,const CompensationBlocks& blocks,
 const CompensationAreas& areas,std::size_t blockWidth,
 const std::array<std::vector<float>,2>& previousMeans,float spreadThreshold){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.calculateGrayStatistics"};
 const auto w=summary.gray[0].size(),n=blocks.ends.size();
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation gray statistics inputs");};
 if(!w||w>16384||!n||n>64||!blockWidth||blockWidth>w||n>w/blockWidth||
    areas.usable.size()!=n||areas.overlapValid.size()!=n||areas.mismatch.size()!=n||areas.coverage.size()!=n||
    !std::isfinite(spreadThreshold)||spreadThreshold<0||spreadThreshold>2)return invalid();
 int start=0;
 for(auto end:blocks.ends){if(end<=start||end>int(w))return invalid();start=end;}
 if(start!=int(w))return invalid();
 for(unsigned eye=0;eye<2;++eye){
  if(summary.gray[eye].size()!=w||summary.histogram[eye].size()!=1536||previousMeans[eye].size()!=n)return invalid();
  for(float v:summary.gray[eye])if(!std::isfinite(v)||v<0||v>255)return invalid();
  // Prior current means can be signed after native invalid-block interpolation.
  for(float v:previousMeans[eye])if(!std::isfinite(v))return invalid();
  for(auto v:summary.histogram[eye])if(v<0)return invalid();
 }
 for(std::size_t i=0;i<n;++i){
  if(areas.usable[i]<0||areas.usable[i]>1||areas.overlapValid[i]<0||areas.overlapValid[i]>1)return invalid();
  for(float v:{areas.mismatch[i],areas.coverage[i]})if(!std::isfinite(v)||v<0||v>1)return invalid();
 }
 CompensationGrayStatistics out;out.means=previousMeans;out.classes=areas.usable;
 out.similarity.resize(n);out.peakMass.resize(n);out.spread.resize(n);
 for(auto& h:out.normalizedHistogram)h.resize(n*24);
 for(std::size_t i=0;i<n;++i){
  const int begin=i?blocks.ends[i-1]:-int(blockWidth/3);
  const int end=i+1==n?int(w+blockWidth/3):blocks.ends[i];
  for(int x=begin;x<end;++x)for(unsigned eye=0;eye<2;++eye)
   out.means[eye][i]=summary.gray[eye][(x+int(w))%int(w)]+out.means[eye][i];
  for(unsigned eye=0;eye<2;++eye)out.means[eye][i]=std::clamp(out.means[eye][i]/float(end-begin),0.0f,255.0f)/255.0f;
  for(unsigned eye=0;eye<2;++eye){
   float sum=0;for(unsigned b=0;b<24;++b)sum+=float(summary.histogram[eye][i*24+b]);
   for(unsigned b=0;b<24;++b)out.normalizedHistogram[eye][i*24+b]=double(std::abs(sum))>0.0001?float(summary.histogram[eye][i*24+b])/sum:0.0f;
  }
  const float* l=out.normalizedHistogram[0].data()+i*24;
  const float* r=out.normalizedHistogram[1].data()+i*24;
  float dot=0,ll=1e-5f,rr=1e-5f;
  for(unsigned b=0;b<24;++b){dot=std::fma(l[b],r[b],dot);ll=std::fma(l[b],l[b],ll);rr=std::fma(r[b],r[b],rr);}
  ll=std::sqrt(ll);rr=std::sqrt(rr);
  out.similarity[i]=(ll<1e-4f||rr<1e-4f)?1e-5f:float(double(dot/(ll*rr))+1e-5);
  int modes[2]={};float mass[2]={},spread[2]={};
  for(unsigned eye=0;eye<2;++eye){const float* h=out.normalizedHistogram[eye].data()+i*24;
   for(int b=0;b<22;++b){float sum=(h[b]+h[b+1])+h[b+2];if(double(sum-mass[eye])>1e-5){mass[eye]=sum;modes[eye]=b+1;}}
   for(int b=0;b<24;++b){int distance=std::abs(b-modes[eye]);if(distance<=1)continue;
    float weight=distance==2?0.5f:1.0f+std::clamp((float(distance-1)+-2.0f)/23.0f,0.0f,1.0f);
    spread[eye]=std::fma(weight,h[b],spread[eye]);
   }
  }
  float& similarity=out.similarity[i];const float mass_min=out.peakMass[i]=std::fmin(mass[0],mass[1]);
  const float spread_max=out.spread[i]=std::fmax(spread[0],spread[1]);
  if(spread_max<spreadThreshold&&similarity<0.8f){
   float m=std::fma(mass[0]+mass[1],0.5f,1e-5f),s=std::fma(spread[0]+spread[1],0.5f,1e-5f);
   float score=m/(m+s);score=((24.0f-float(std::fmin(double(std::abs(modes[0]-modes[1])),12.0)))*score)/24.0f;
   similarity=std::fmax(std::clamp(score,0.0f,1.0f),similarity);
  }
  // Preserve native branch order and float/double comparison boundaries.
  int usable=out.classes[i];float left=out.means[0][i],right=out.means[1][i];
  const float mismatch=areas.mismatch[i],coverage=areas.coverage[i];
  if(!usable&&i!=0&&i+1!=n&&mass_min>0.95f&&mismatch<0.8f){usable=1;out.classes[i]=1;goto overlap;}
  if(mass_min<0.5f||(mass_min<0.7f&&spread_max>0.25f&&similarity<0.75f)){usable=0;out.classes[i]=0;}
 overlap:
  if(areas.overlapValid[i]){
   if(!usable){
    if((mismatch<0.5f&&similarity>0.75f)||(similarity>0.8f&&mismatch<0.8f)||similarity>0.9f){out.classes[i]=2;continue;}
    if(mismatch>0.9f&&double(similarity)>0.76&&double(mass_min)>0.97){out.classes[i]=4;continue;}
   }
   if(std::fmax(left,right)/std::fmin(left,right)>2.0f&&mismatch<0.3f&&double(similarity)>0.9&&double(mass_min)>0.97){out.classes[i]=4;continue;}
  }
  if(!usable&&mismatch>0.9f&&double(coverage)>0.32&&double(similarity)>0.8&&double(mass_min)>0.9){out.classes[i]=3;continue;}
  if(double(coverage)>0.9&&std::abs(left-right)<0.3f&&mass_min>=0.99f&&similarity>0.75f)out.classes[i]=3;
 }
 auto classes=out.classes;
 for(std::size_t i=0;i<n;++i){
  if(classes[i]==4&&(classes[(i+n-1)%n]!=4||classes[(i+1)%n]!=4))out.classes[i]=3;
  out.metadata[i*2]=i?std::uint32_t(blocks.ends[i-1]):0;out.metadata[i*2+1]=std::uint32_t(blocks.ends[i]);
  auto put=[&](std::size_t offset,float f){std::memcpy(&out.metadata[offset+i],&f,sizeof(f));};
  put(128,out.similarity[i]);put(192,out.peakMass[i]);put(256,out.means[0][i]);put(320,out.means[1][i]);out.metadata[384+i]=std::uint32_t(out.classes[i]);
 }
 return out;
}

}  // namespace pano::recipes::studio1211
