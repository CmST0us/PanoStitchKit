#include "compensation_validation.hpp"
#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/edge_compensation.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace pano::recipes::studio1211 {

float edgeCompensationRandomTexel(std::uint32_t x,std::uint32_t y) noexcept {
 const auto round=[](std::uint32_t s) {
  const auto a=(((s<<13)^s)>>19)^((s<<12)&UINT32_C(0x99999000));
  const auto b=(((s<<2)^s)>>25)|((s<<4)&UINT32_C(0xffffff80));
  const auto c=(((s<<3)^s)>>11)^((s<<17)&UINT32_C(0x2fb00000));
  return a^b^c^(s*UINT32_C(1664525)+UINT32_C(1013904223));
 };
 auto seed=round(x*UINT32_C(1099087573))^(y*UINT32_C(1099087573));
 seed=round(seed)^((x*(y/10))*UINT32_C(1099087573));
 return float(round(seed))*0x1p-32f;
}

Result<EdgeCompensationColumns> extendEdgeGains(
 const EdgeCompensationBlocks& b,std::size_t dspWidth,std::size_t width,float extent){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.extendEdgeGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid edge compensation blocks or dimensions");};
 const std::size_t n=b.ends.size();
 if(!n||n>64||!dspWidth||dspWidth>16384||!width||width>16384||!std::isfinite(extent)||
    b.overlapValid.size()!=n||b.classes.size()!=n)return invalid();
 for(const auto& v:b.gains){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f))return invalid();}
 for(std::size_t i=0;i<n;++i)if(b.ends[i]<0||std::size_t(b.ends[i])>dspWidth||(i&&b.ends[i]<b.ends[i-1])||
    b.overlapValid[i]<0||b.overlapValid[i]>1||b.classes[i]<0||b.classes[i]>4)return invalid();
 const float scale=float(width)/float(dspWidth);
 std::vector<std::size_t> ends(n);for(std::size_t i=0;i<n;++i)ends[i]=i+1==n?width:std::size_t(float(b.ends[i])*scale);
 EdgeCompensationColumns out;for(auto& v:out.expanded)v.resize(width*3);
 for(std::size_t i=0;i<n;++i)for(std::size_t x=i?ends[i-1]:0;x<ends[i];++x)
  for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<3;++c)
   out.expanded[eye][x*3+c]=out.expanded[eye+2][x*3+c]=b.gains[c*2+eye][i];
 out.filtered=out.expanded;
 const float span=float(width)*0.013020833022892475f;
 const float same=std::exp(-2.5902671813964844f/std::fmax(span,20.0f));
 const float different=std::exp(-2.995732307434082f/std::fmax(span,25.0f));
 for(unsigned reverse=0;reverse<2;++reverse)for(std::size_t step=0;step<n;++step){
  std::size_t i=reverse?n-1-step:step,neighbor=reverse?(i+1)%n:(i+n-1)%n;
  float weight=b.overlapValid[i]==b.overlapValid[neighbor]&&b.classes[i]==b.classes[neighbor]?same:different;
  std::size_t begin=i?ends[i-1]:0,end=ends[i];
  for(std::size_t offset=0;offset<end-begin;++offset){
   std::size_t x=reverse?end-1-offset:begin+offset,previous=reverse?(x+1)%width:(x+width-1)%width;
   for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<3;++c){auto& v=out.filtered[eye+reverse*2];
    v[x*3+c]=std::fma(weight,v[previous*3+c]-v[x*3+c],v[x*3+c]);}
  }
 }
 for(auto& v:out.gains)v.resize(width);
 for(std::size_t x=0;x<width;++x)for(unsigned eye=0;eye<2;++eye)for(unsigned c=0;c<3;++c){
  auto& value=out.filtered[eye][x*3+c];value=(value+out.filtered[eye+2][x*3+c])*0.5f;
  out.gains[c*2+eye][x]=extent>1.0f?value:0.0f;
 }
 return out;
}
namespace {
bool validEdgeBlockGains(const std::array<std::vector<float>,6>& gains){
 for(const auto& v:gains){if(v.size()!=64)return false;for(float f:v)if(!std::isfinite(f))return false;}return true;
}
float edgeHistogramCosine(const float* a,const float* b){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 float dot=0,aa=1e-5f,bb=1e-5f;
 for(unsigned j=0;j<16;++j){dot=std::fma(a[j],b[j],dot);aa=std::fma(a[j],a[j],aa);bb=std::fma(b[j],b[j],bb);}
 float an=std::sqrt(aa),bn=std::sqrt(bb);return an<1e-4f||bn<1e-4f?0.0f:dot/(an*bn);
}
}
Result<std::array<std::vector<float>,6>> removeEdgeOutliers(const EdgeCompensationBlocks& b){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid 64-block edge outlier inputs");};
 if(!validEdgeBlockGains(b.gains)||b.overlapValid.size()!=64||b.classes.size()!=64)return invalid();
 for(unsigned i=0;i<64;++i)if(b.overlapValid[i]<0||b.overlapValid[i]>1||b.classes[i]<0||b.classes[i]>4)return invalid();
 auto out=b.gains;
 for(unsigned channel=0;channel<3;++channel)for(int i=0;i<64;++i){
  if(b.classes[i]==0)continue;
  int radius=b.overlapValid[i]?4:5;float width=b.overlapValid[i]?1.0f:0.75f,strength=b.overlapValid[i]?0.7f:0.85f;
  float denominator=std::fma(float(radius),2.0f,1e-4f);
  for(unsigned eye=0;eye<2;++eye){unsigned c=channel*2+eye;const auto& original=b.gains[c];float sum=0;
   for(int j=i-1;j>=i-radius;--j)sum+=original[(j+64)%64];
   for(int j=i+1;j<=i+radius;++j)sum+=original[j%64];
   float mean=sum/denominator,variance=0;
   for(int j=i-1;j>=i-radius;--j){float delta=original[(j+64)%64]-mean;variance+=delta*delta;}
   for(int j=i+1;j<=i+radius;++j){float delta=original[j%64]-mean;variance+=delta*delta;}
   float deviation=std::sqrt(variance/denominator)+0.02f,current=original[i];
   float bound=std::fma(width,deviation,mean);
   bool replace=current>bound&&std::fabs(current-1.0f)>std::fabs(bound-1.0f);
   if(!replace){bound=std::fma(-width,deviation,mean);replace=current<bound&&std::fabs(current-1.0f)>std::fabs(bound-1.0f);}
   if(replace)out[c][i]=std::fma(strength,bound-current,current);
  }
  auto& l=out[channel*2][i];auto& r=out[channel*2+1][i];
  // Native offsets still use a reference of 1 here; retain this exact behavior.
  if(std::fabs(std::fma(l+r,0.5f,-1.0f))<=0.01f||(l-1.0f)*(r-1.0f)<0){l=0;r=0;}
 }
 return out;
}
Result<std::array<std::vector<float>,6>> smoothEdgeBlocks(
 const std::array<std::vector<float>,6>& gains,const EdgeCompensationSpatialStatistics& stats,
 float yStrength,float chromaStrength){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.smoothEdgeBlocks"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid 64-block edge spatial inputs");};
 if(!validEdgeBlockGains(gains)||stats.groups.size()!=64||!std::isfinite(yStrength)||!std::isfinite(chromaStrength)||
    yStrength<0||yStrength>1||chromaStrength<0||chromaStrength>1)return invalid();
 for(const auto& h:stats.histogram){if(h.size()!=1024)return invalid();for(float v:h)if(!std::isfinite(v)||v<0||v>1)return invalid();}
 auto forward=gains,reverse=gains;
 for(unsigned i=0;i<64;++i){
  unsigned prev=(i+63)%64,j=63-i,next=(j+1)%64;
  for(unsigned direction=0;direction<2;++direction){
   unsigned a=direction?next:i,b=direction?j:prev;
   float similarity=std::fmin(edgeHistogramCosine(&stats.histogram[0][a*16],&stats.histogram[0][b*16]),
                             edgeHistogramCosine(&stats.histogram[1][a*16],&stats.histogram[1][b*16]));
   // Reverse pass compares the next block's group with forward index i (native w20).
   if(stats.groups[direction?next:prev]!=stats.groups[i])similarity=std::fmax(similarity,0.5f);
   double power=std::pow(double(similarity),1.2);
   unsigned x=direction?j:i,neighbor=direction?next:prev;
   auto& values=direction?reverse:forward;
   for(unsigned c=0;c<6;++c){float weight=float(power*double(c<2?yStrength:chromaStrength));
    values[c][x]=std::fma(weight,values[c][neighbor]-values[c][x],values[c][x]);}
  }
 }
 for(unsigned c=0;c<6;++c)for(unsigned i=0;i<64;++i)forward[c][i]=(forward[c][i]+reverse[c][i])*0.5f;
 return forward;
}

Status refreshEdgeHistory(EdgeCompensationBlocks& blocks,
 EdgeCompensationSpatialStatistics& statistics,EdgeCompensationScratch& scratch,
 EdgeCompensationHistory& history,bool firstFrame){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid edge history inputs");};
 if(!validEdgeBlockGains(blocks.gains)||blocks.classes.size()!=64||blocks.overlapValid.size()!=64||scratch.similarity.size()!=64)return invalid();
 for(unsigned i=0;i<64;++i)if(blocks.classes[i]<0||blocks.classes[i]>4||blocks.overlapValid[i]<0||blocks.overlapValid[i]>1||!std::isfinite(scratch.similarity[i]))return invalid();
 for(unsigned eye=0;eye<2;++eye){
  if(statistics.histogram[eye].size()!=1024||scratch.histogram[eye].size()<1024)return invalid();
  for(float v:statistics.histogram[eye])if(!std::isfinite(v)||v<0||v>1)return invalid();
  if(!firstFrame){if(history.histogram[eye].size()!=1024)return invalid();for(float v:history.histogram[eye])if(!std::isfinite(v)||v<0||v>1)return invalid();}
 }
 const auto width=scratch.columns[0].size();if(!width||width>16384)return invalid();
 for(const auto& v:scratch.columns)if(v.size()!=width)return invalid();
 auto next=history;
 for(unsigned eye=0;eye<2;++eye){
  next.histogram[eye]=statistics.histogram[eye];
  if(!firstFrame)for(unsigned j=0;j<1024;++j){float current=statistics.histogram[eye][j];
   next.histogram[eye][j]=float(std::fma(double(history.histogram[eye][j]-current),0.75,double(current)));}
  next.yGains[eye]=blocks.gains[eye];
 }
 next.similarity=scratch.similarity;next.classes=blocks.classes;
 history=std::move(next);
 for(auto& h:statistics.histogram)std::fill(h.begin(),h.end(),0.0f);
 for(auto& h:scratch.histogram)std::fill_n(h.begin(),1024,0u);
 for(auto& c:scratch.columns)std::fill(c.begin(),c.end(),0u);
 std::fill(scratch.similarity.begin(),scratch.similarity.end(),0.0f);
 std::fill(blocks.classes.begin(),blocks.classes.end(),1);
 std::fill(blocks.overlapValid.begin(),blocks.overlapValid.end(),0);
 return success();
}

namespace {
float edgeTemporalSimilarity(const float* a,const float* b){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 float dot=0,aa=1e-5f,bb=1e-5f;
 for(unsigned j=0;j<16;++j){dot=std::fma(a[j],b[j],dot);aa=std::fma(a[j],a[j],aa);bb=std::fma(b[j],b[j],bb);}
 float an=std::sqrt(aa),bn=std::sqrt(bb);
 float cosine=an<1e-4f||bn<1e-4f?1e-5f:float(double(dot/(an*bn))+1e-5);
 auto peak=[](const float* h){std::pair<int,float> p{0,0};
  for(int j=0;j<14;++j){float sum=(h[j+1]+h[j])+h[j+2];if(double(sum-p.second)>1e-5)p={j+1,sum};}return p;};
 if(cosine<0.9f){auto pa=peak(a),pb=peak(b);float distance=float(std::abs(pa.first-pb.first))-1.0f;
  float mass=(std::fmin(pa.second,pb.second)*(4.0f-std::clamp(distance,0.0f,4.0f)))*0.25f;
  cosine=std::fmax(cosine,std::clamp(mass,0.0f,1.0f));}
 return cosine;
}
}
Result<EdgeCompensationTemporalGains> smoothEdgeTemporalGains(
 const EdgeCompensationBlocks& b,const EdgeCompensationSpatialStatistics& stats,
 const EdgeCompensationHistory& history,const std::vector<float>& peak,
 EdgeCompensationTemporalOptions options){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.smoothEdgeTemporalGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid edge temporal inputs");};
 if(!validEdgeBlockGains(b.gains))return invalid();
 EdgeCompensationTemporalGains out{b.gains,history};if(options.firstFrame)return out;
 if(b.classes.size()!=64||b.overlapValid.size()!=64||history.classes.size()!=64||peak.size()!=64||
    options.precedingOverlap<0||options.precedingOverlap>1||!std::isfinite(options.strength)||options.strength<0||options.strength>1)return invalid();
 for(unsigned i=0;i<64;++i)if(b.classes[i]<0||b.classes[i]>4||b.overlapValid[i]<0||b.overlapValid[i]>1||history.classes[i]<0||history.classes[i]>4||!std::isfinite(peak[i])||peak[i]<0||peak[i]>2)return invalid();
 for(unsigned eye=0;eye<2;++eye){if(stats.histogram[eye].size()!=1024||history.histogram[eye].size()!=1024||history.yGains[eye].size()!=64)return invalid();
  for(const auto* v:{&stats.histogram[eye],&history.histogram[eye]})for(float f:*v)if(!std::isfinite(f)||f<0||f>1)return invalid();
  for(float f:history.yGains[eye])if(!std::isfinite(f))return invalid();}
 for(int i=0;i<64;++i){int selected=i;float left=.5f,right=.5f;
  if(b.overlapValid[i]&&b.classes[i])for(int raw=i-1;raw<i+1;++raw){int j=(raw+64)%64;
   if(!(raw<0?options.precedingOverlap:b.overlapValid[raw])||!b.classes[j])continue;
   float l=edgeTemporalSimilarity(&stats.histogram[0][i*16],&history.histogram[0][j*16]);
   float r=edgeTemporalSimilarity(&stats.histogram[1][i*16],&history.histogram[1][j*16]);
   if(left+right<l+r){selected=j;left=l;right=r;}
  }
  if(!history.classes[i]||!history.classes[selected]){for(auto& v:out.gains)v[i]*=.5f;continue;}
  if(left<.5f||right<.5f){for(auto& v:out.gains)v[i]*=.7f;continue;}
  float weight=std::fmax(std::fmax(left,right)*options.strength,b.overlapValid[i]?.35f:.7f);
  bool side=peak[selected]<.8f;
  if(side!=(peak[(selected+63)%64]<.8f)||side!=(peak[(selected+1)%64]<.8f))weight=std::fmin(weight,.7f);
  for(unsigned eye=0;eye<2;++eye){float current=out.gains[eye][i];
   out.gains[eye][i]=std::fma(weight,out.history.yGains[eye][selected]-current,current);
   out.history.yGains[eye][i]=out.gains[eye][i];}
 }
 return out;
}

Result<std::array<std::vector<float>,6>> interpolateEdgeGains(
 const EdgeCompensationBlocks& b,const EdgeCompensationSpatialStatistics& stats,
 const std::vector<std::int32_t>& previous,const std::vector<std::int32_t>& centers,std::size_t width){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.interpolateEdgeGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid edge interpolation inputs");};
 if(!validEdgeBlockGains(b.gains)||b.classes.size()!=64||previous.size()!=64||centers.size()!=64||!width||width>16384)return invalid();
 for(unsigned i=0;i<64;++i)if(b.classes[i]<0||b.classes[i]>4||previous[i]<0||previous[i]>4||centers[i]<0||std::size_t(centers[i])>=width)return invalid();
 for(const auto& h:stats.histogram){if(h.size()!=1024)return invalid();for(float f:h)if(!std::isfinite(f)||f<0||f>1)return invalid();}
 auto out=b.gains;
 for(unsigned i=0;i<64;++i){if(b.classes[i])continue;unsigned left=i,right=i;
  for(unsigned step=0;step<64;++step){if(!b.classes[left]||!previous[left])left=(left+63)%64;if(!b.classes[right]||!previous[right])right=(right+1)%64;}
  int dl=centers[i]-centers[left],dr=centers[right]-centers[i];if(dl<0)dl+=int(width);if(dr<0)dr+=int(width);++dl;++dr;
  float weight=float(dr)/(float(dl+dr)+1e-6f),sim[2][2];
  for(unsigned eye=0;eye<2;++eye){sim[eye][0]=edgeTemporalSimilarity(&stats.histogram[eye][i*16],&stats.histogram[eye][left*16]);sim[eye][1]=edgeTemporalSimilarity(&stats.histogram[eye][i*16],&stats.histogram[eye][right*16]);}
  bool chroma=std::max(dl,dr)<=5&&std::fmin(sim[1][0],sim[1][1])>.7f;
  for(unsigned eye=0;eye<2;++eye)for(unsigned channel=0;channel<3;++channel){unsigned c=channel*2+eye;
   if(channel&&!chroma){out[c][i]=0;continue;}
   float a=std::fmax(sim[eye][0],.5f)*out[c][left],z=std::fmax(sim[eye][1],.5f)*out[c][right];
   out[c][i]=std::fma(weight,a-z,z);if(!chroma)out[c][i]*=.5f;
  }
 }
 return out;
}

Result<EdgeCompensationPostprocessed> postprocessEdgeGains(
 const EdgeCompensationBlocks& b,const EdgeCompensationSpatialStatistics& stats,
 const EdgeCompensationHistory& history,const std::vector<std::int32_t>& centers,
 const std::vector<float>& peak,std::size_t dspWidth,std::size_t renderWidth,float extent,
 EdgeCompensationTemporalOptions options){
    ProfileScope profile{"cpu.postprocessEdgeGains"};
 EdgeCompensationPostprocessed out{b,history,{}};
 auto interpolate=interpolateEdgeGains(b,stats,history.classes,centers,dspWidth);if(!interpolate)return std::move(interpolate).error();out.blocks.gains=std::move(interpolate.value());
 auto outliers=removeEdgeOutliers(out.blocks);if(!outliers)return std::move(outliers).error();out.blocks.gains=std::move(outliers.value());
 auto temporal=smoothEdgeTemporalGains(out.blocks,stats,history,peak,options);if(!temporal)return std::move(temporal).error();out.blocks.gains=std::move(temporal.value().gains);out.history=std::move(temporal.value().history);
 auto spatial=smoothEdgeBlocks(out.blocks.gains,stats);if(!spatial)return std::move(spatial).error();out.blocks.gains=std::move(spatial.value());
 auto columns=extendEdgeGains(out.blocks,dspWidth,renderWidth,extent);if(!columns)return std::move(columns).error();out.columns=std::move(columns.value());return out;
}

Result<EdgeCompensationAreas> classifyEdgeAreas(
 const std::array<std::vector<std::int32_t>,3>& columns,
 const std::vector<std::int32_t>& ends,std::size_t height,float threshold){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid edge area inputs");};
 const auto width=columns[0].size();
 if(!width||width>16384||!height||height>16384||ends.size()!=64||!std::isfinite(threshold)||threshold<0||threshold>2)return invalid();
 for(const auto& c:columns){if(c.size()!=width)return invalid();for(auto v:c)if(v<0||std::size_t(v)>height)return invalid();}
 for(unsigned i=0;i<64;++i)if(ends[i]<0||std::size_t(ends[i])>width||(i&&ends[i]<ends[i-1]))return invalid();
 EdgeCompensationAreas out;out.overlapValid.resize(64);out.classes.assign(64,1);out.previousClasses.assign(64,1);out.mismatch.resize(64);
 int begin=0;
 for(unsigned i=0;i<64;++i){int end=ends[i];unsigned accepted=0;float mismatch=0;
  for(int x=begin;x<end;++x){
   float left=float(int(height)-columns[0][x])/float(height),right=float(int(height)-columns[1][x])/float(height);
   if(left+right<threshold)++accepted;
   mismatch+=1.0f-float(columns[2][x])/float(2*columns[0][x]-int(height));
  }
  float count=float(end-begin),mean=mismatch/count;
  float capped=mean>1.0f?1.0f:mean;capped=mean<0.0f?0.0f:capped;out.mismatch[i]=capped;
  bool valid=double(float(accepted)/count)>0.1;out.overlapValid[i]=valid;
  out.classes[i]=double(mean)>(valid?0.4:0.2)?0:1;begin=end;
 }
 out.classes[0]=out.classes[63]=0;return out;
}


Result<EdgeGrayStatistics> calculateEdgeGrayStatistics(
 const std::array<std::vector<std::int32_t>,2>& input){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 for(const auto& h:input){if(h.size()!=1024)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge histogram length");for(int v:h)if(v<0)return makeError(domain::contracts, ErrorCode::invalidArgument,"Negative edge histogram count");}
 EdgeGrayStatistics out;for(auto& h:out.histogram)h.resize(1024);out.similarity.resize(64);out.peakMass.resize(64);out.spread.resize(64);
 for(unsigned i=0;i<64;++i){float mass[2],spread[2];
  for(unsigned eye=0;eye<2;++eye){float total=0;for(unsigned j=0;j<16;++j)total+=float(input[eye][i*16+j]);auto* h=&out.histogram[eye][i*16];
   for(unsigned j=0;j<16;++j)h[j]=double(std::fabs(total))>0.0001?float(input[eye][i*16+j])/total:0.0f;
   int peak=0;mass[eye]=0;for(int j=0;j<14;++j){float sum=(h[j]+h[j+1])+h[j+2];if(double(sum-mass[eye])>1e-5){peak=j+1;mass[eye]=sum;}}
   float deviation=0;for(int j=0;j<16;++j){if(j>=peak-1&&j<=peak+1)continue;
    float distance=j<peak-1?float(peak)-1.0f-float(j):float(j-peak)-1.0f;
    float t=(distance-2.0f)/15.0f,weight=t<0?1.0f:std::fmin(t,1.0f)+1.0f;
    if(j==peak-2||j==peak+2)weight=.5f;deviation=std::fma(weight,h[j],deviation);
   }spread[eye]=deviation;
  }
  out.similarity[i]=edgeTemporalSimilarity(&out.histogram[0][i*16],&out.histogram[1][i*16]);out.peakMass[i]=std::fmin(mass[0],mass[1]);out.spread[i]=std::fmax(spread[0],spread[1]);
 }
 return out;
}

Result<EdgeBoundary> updateEdgeBoundary(
 const std::vector<std::int32_t>& peaks,const std::vector<std::int32_t>& centers,
 std::size_t width,std::size_t blockWidth){
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge boundary inputs");};
 if(!width||width>16384||!blockWidth||blockWidth>width/63||centers.size()!=64||peaks.size()>width)return invalid();
 for(auto c:centers)if(c<0||std::size_t(c)>=width)return invalid();
 for(std::size_t i=0;i<peaks.size();++i)if(peaks[i]<0||std::size_t(peaks[i])>=width||(i&&peaks[i]<peaks[i-1]))return invalid();
 EdgeBoundary out;out.centers=centers;out.ends.resize(64);out.groups.assign(64,0);
 int bw=int(blockWidth);for(int i=0;i<63;++i)out.ends[i]=(i+1)*bw;out.ends[63]=int(width);
 if(peaks.empty())return out;
 auto proposed=out.ends;std::array<int,64> distance;distance.fill(2147483647);
 for(int p:peaks){int i=(p-bw/2)/bw;if(i<0||i>=64)continue;int delta=std::abs(p-out.ends[i]);if(delta<distance[i]){distance[i]=delta;proposed[i]=p;}}
 for(int i=0;i<63;++i){out.ends[i]=std::clamp(proposed[i],bw*i+bw/2,bw*(i+2)-bw/2);out.centers[i]=(out.ends[(i+63)%64]%int(width)+out.ends[i])/2;}
 unsigned block=0;for(unsigned i=0;i<peaks.size()&&block<64;++i){
  do {out.groups[block]=i+1==peaks.size()?out.groups[0]:int(i);int end=out.ends[block++];if(end>=peaks[i])break;}while(block<64);
 }
 return out;
}

Result<EdgeSearchedBoundary> searchEdgeBoundary(
 const std::array<std::vector<float>,4>& curves,const std::array<std::vector<std::int32_t>,3>& columns,
 const std::vector<std::int32_t>& centers,std::size_t height,std::size_t bw,float alpha,float threshold){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.searchEdgeBoundary"};
 const std::size_t width=curves[0].size();
 if(!width||width>16384||!bw||bw>width/63||!std::isfinite(alpha)||alpha<0||alpha>1)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge boundary curves");
 for(const auto& c:curves){if(c.size()!=width)return makeError(domain::contracts, ErrorCode::invalidArgument,"Mismatched edge curves");for(float v:c)if(!std::isfinite(v))return makeError(domain::contracts, ErrorCode::invalidArgument,"Nonfinite edge curve");}
 for(const auto& c:columns)if(c.size()!=width)return makeError(domain::contracts, ErrorCode::invalidArgument,"Mismatched edge column counts");
 EdgeSearchedBoundary out;out.curves=curves;
 for(unsigned eye=0;eye<2;++eye){auto& a=out.curves[eye*2];auto& b=out.curves[eye*2+1];
  for(std::size_t i=0;i<width;++i){auto prev=i?i-1:width-1;a[i]=std::fma(alpha,a[prev]-a[i],a[i]);b[i]=std::fma(alpha,b[prev]-b[i],b[i]);}
  for(std::size_t i=0;i<width;++i)a[i]=(a[i]+b[width-1-i])*.5f;
 }
 std::vector<std::pair<int,float>> candidates;
 for(std::size_t i=0;i+1<width;++i){float delta=std::fabs(out.curves[0][i+1]-out.curves[0][i]);if(delta>.7f)candidates.emplace_back(int(i),delta);}
 std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.second>b.second;});
 std::vector<bool> masked(width,false);for(auto candidate:candidates){int i=candidate.first;if(masked[i])continue;out.peaks.push_back(i);
  for(std::size_t j=std::size_t(i)>bw?std::size_t(i)-bw:0;j<=std::min(width-1,std::size_t(i)+bw);++j)masked[j]=true;}
 std::sort(out.peaks.begin(),out.peaks.end());
 auto blocks=updateEdgeBoundary(out.peaks,centers,width,bw);if(!blocks)return blocks.error();out.boundary=std::move(blocks.value());
 auto areas=classifyEdgeAreas(columns,out.boundary.ends,height,threshold);if(!areas)return areas.error();out.areas=std::move(areas.value());return out;
}

Result<EdgeRegionStatistics> reduceEdgeLightStatistics(
 const std::array<std::vector<float>,2>& infos,const std::vector<std::int32_t>& ends,
 const std::vector<std::int32_t>& overlap,const std::vector<std::int32_t>& classes,
 std::size_t height,std::size_t blockWidth){
    ProfileScope profile{"cpu.reduceEdgeLightStatistics"};
    ProfileScope validateProfile{"cpu.reduceEdgeLightStatistics.validate"};
 if(ends.size()!=64||overlap.size()!=64||classes.size()!=64||height==0||height>16384||blockWidth==0||blockWidth>1920)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge region layout");
 int previous=0;for(unsigned i=0;i<64;++i){if(ends[i]<previous||ends[i]>1920||overlap[i]<0||overlap[i]>1||classes[i]<0||classes[i]>1)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge region blocks");previous=ends[i];}
 for(const auto& v:infos){if(v.size()!=32*1920)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge light plane size");for(unsigned plane=0;plane<4;++plane)for(unsigned region=0;region<8;++region)if(!detail::validLightValues(std::span<const float>(v.data()+(plane*8+region)*1920,std::size_t(ends.back())),float(height)))return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge light value");}
 validateProfile.finish();
 EdgeRegionStatistics out;for(auto& v:out.means)v.resize(512);for(auto& v:out.valid)v.resize(512);
 previous=0;for(unsigned block=0;block<64;++block){int end=ends[block];
  double threshold=std::min(double(end-previous)*4.0,double(overlap[block]?height*blockWidth/16:blockWidth*4));
  for(unsigned region=0;region<8;++region){float sums[2][4]{};
   for(int x=previous;x<end;++x)for(unsigned eye=0;eye<2;++eye)for(unsigned plane=0;plane<4;++plane)sums[eye][plane]+=infos[eye][(plane*8+region)*1920+x];
   unsigned index=block*8+region;bool populated=sums[0][3]!=0.0f&&sums[1][3]!=0.0f;
   for(unsigned eye=0;eye<2;++eye){for(unsigned color=0;color<3;++color)out.means[color*2+eye][index]=populated?(sums[eye][color]/(sums[eye][3]+1e-4f))*255.0f:1.0f;
    out.valid[eye][index]=double(sums[eye][3])>threshold&&classes[block]==1?1:0;}
  }previous=end;
 }return out;
}

Result<EdgeSolved> solveEdgeGains(
 const std::array<std::vector<float>,2>& infos,const EdgeCompensationBlocks& previous,
 const EdgeGrayStatistics& gray,const std::vector<float>& mismatch,
 std::size_t height,std::size_t bw,EdgeSolverOptions options){
    ProfileScope profile{"cpu.solveEdgeGains"};
 auto reduced=reduceEdgeLightStatistics(infos,previous.ends,previous.overlapValid,previous.classes,height,bw);if(!reduced)return reduced.error();
 for(const auto& v:previous.gains){if(v.size()!=64)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge carried gains");for(float f:v)if(!std::isfinite(f))return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge carried gain");}
 if(gray.peakMass.size()!=64||gray.similarity.size()!=64||mismatch.size()!=64||!std::isfinite(options.differenceThreshold)||options.differenceThreshold<0||!std::isfinite(options.interiorThreshold)||options.interiorThreshold<0)return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge solver statistics");
 for(unsigned i=0;i<64;++i)if(!std::isfinite(gray.peakMass[i])||gray.peakMass[i]<0||gray.peakMass[i]>2||!std::isfinite(gray.similarity[i])||gray.similarity[i]<0||gray.similarity[i]>2||(!std::isfinite(mismatch[i])&&!std::isnan(mismatch[i])))return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge solver statistic");
 EdgeSolved out;out.blocks=previous;out.regions=std::move(reduced.value());
 constexpr float position[8]={.05f,.15f,.2f,.4f,.6f,.8f,.85f,.95f};
 auto clamp=[](float v,float lo,float hi){return v<lo?lo:v>hi?hi:v;};
 for(unsigned block=0;block<64;++block){
  auto value=[&](unsigned eye,unsigned c,unsigned r){return out.regions.means[c*2+eye][block*8+r];};
  auto valid=[&](unsigned r){return out.regions.valid[0][block*8+r]&&out.regions.valid[1][block*8+r];};
  auto clear=[&]{for(auto& g:out.blocks.gains)g[block]=0;};
  if(!previous.classes[block]){clear();continue;}
  const float peak=gray.peakMass[block],sim=gray.similarity[block];bool overlap=previous.overlapValid[block];
  float score[2]={std::fabs(value(0,0,0)-value(1,0,0))-std::fabs(value(0,0,1)-value(1,0,1)),std::fabs(value(0,0,7)-value(1,0,7))-std::fabs(value(0,0,6)-value(1,0,6))};
  unsigned nearLeft=0,nearRight=7;if(!overlap&&peak<.92f){score[0]=std::fabs(value(0,0,1)-value(1,0,1))-std::fabs(value(0,0,3)-value(1,0,3));score[1]=std::fabs(value(0,0,6)-value(1,0,6))-std::fabs(value(0,0,4)-value(1,0,4));nearLeft=1;nearRight=6;}
  float left[3]={},right[3]={},leftY[2]={},rightY[2]={};
  if(score[0]<options.differenceThreshold){unsigned r=valid(nearLeft)&&valid(nearLeft+1)?nearLeft:1;for(unsigned c=0;c<3;++c)left[c]=value(0,c,r)-value(1,c,r);leftY[0]=value(0,0,r);leftY[1]=value(1,0,r);}
  if(peak<.85f&&left[0]<=1.0f){float best=100000;
   constexpr float coefficients[2]={.8999999761581421f,.8499999642372131f},weights[2]={.809999942779541f,.7224999666213989f};
   for(unsigned r=1;r<=2;++r)if(valid(r)){float delta=value(0,0,r)-value(1,0,r),slope=delta/(.95f-position[r]);float terms[2];for(unsigned k=0;k<2;++k)terms[k]=std::fabs(value(0,0,k+1)-std::fma(coefficients[k],slope,value(1,0,k+1)))*weights[k];float error=((terms[0]+0.0f)+terms[1])/2.0000009536743164f;
    if(error<best){best=error;for(unsigned c=0;c<3;++c)left[c]=(value(0,c,r)-value(1,c,r))/(1.0f-position[r]);leftY[0]=value(0,0,r);leftY[1]=value(1,0,r);}}
  }
  if(score[1]<options.differenceThreshold){unsigned r=valid(nearRight)&&valid(nearRight-1)?nearRight:6;for(unsigned c=0;c<3;++c)right[c]=value(1,c,r)-value(0,c,r);rightY[0]=value(0,0,r);rightY[1]=value(1,0,r);}
  if(peak<.85f&&right[0]<=1.0f){float best=100000;
   for(int r=6;r>=5;--r){float delta=value(1,0,r)-value(0,0,r),slope=delta/(position[r]+.05f),error=0;
    for(unsigned k=4;k<=6;++k){float t=position[k]+.05f;float predicted=std::fma(slope,t,value(0,0,k));error=std::fma(t*t,std::fabs(predicted-value(1,0,k)),error);}
    if(valid(r)){error=error/3.0000009536743164f;if(error<best){best=error;for(unsigned c=0;c<3;++c)right[c]=(value(1,c,r)-value(0,c,r))/position[r];rightY[0]=value(0,0,r);rightY[1]=value(1,0,r);}}}
  }
  if(right[0]>0||left[0]>0){int selected=-1;float best=1000;for(unsigned r=2;r<=5;++r)if(valid(r)){float d=std::fabs(value(0,0,r)-value(1,0,r));if(d<options.interiorThreshold&&d<best){best=d;selected=int(r);}}
   if(selected>=0){float p=position[selected],q=1.0f-p,l=value(0,0,selected),r=value(1,0,selected);
    float changeLeft=(std::fma(p,right[0],l)-r)/q-left[0];float changeRight=(std::fma(q,left[0],r)-l)/p-right[0];float newRight=right[0]+changeRight,newLeft=left[0]+changeLeft;
    float a=std::fabs(newLeft-right[0]),b=std::fabs(newRight-left[0]),old=std::fabs(left[0]-right[0]);
    if(a<b)left[0]=a<old?newLeft:std::fma(left[0]-newLeft,.3f,newLeft);else right[0]=b<old?newRight:std::fma(right[0]-newRight,.3f,newRight);
    if(right[0]<0&&newRight>0)right[0]=newRight;if(left[0]<0&&newLeft>0)left[0]=newLeft;
   }
  }
  bool special=!(std::fabs(right[0])<=1&&std::fabs(left[0])<=1)&&std::min(right[0],left[0])<0&&peak>.99f&&sim>.98f&&mismatch[block]<.05f&&valid(0)&&valid(7)&&(std::fabs(value(0,0,0)-value(0,0,7))<8||std::fabs(value(1,0,0)-value(1,0,7))<8);
  if(special){for(unsigned c=0;c<3;++c){float l=value(1,c,4)-value(0,c,4),r=value(0,c,5)-value(1,c,5);if(c==0){l=std::fma(previous.gains[0][block]-l,.65f,l);r=std::fma(previous.gains[1][block]-r,.65f,r);}out.blocks.gains[c*2][block]=clamp(l,-15,15);out.blocks.gains[c*2+1][block]=clamp(r,-15,15);}continue;}
  auto reject=[&]{clear();if(peak<.85f)out.blocks.classes[block]=0;};
  if(!(right[0]>1&&left[0]>1)){reject();continue;}
  float relativeRight=right[0]/value(0,0,4),relativeLeft=left[0]/value(1,0,4);
  if(relativeRight<.01f&&relativeLeft<.01f){reject();continue;}
  float extra[2]={};if(!options.disableBrightnessBoost&&relativeRight>.01f&&relativeLeft>.01f){float confidence=peak*sim;for(unsigned eye=0;eye<2;++eye)extra[eye]=((clamp((value(eye,0,4)+value(eye,0,5))*.5f-30.0f,0,150)*confidence)/150.0f)*4.0f;}
  bool accepted=false;
  if(overlap){if(std::fabs(right[0]-left[0])<=15&&valid(3)&&valid(6)){for(unsigned c=0;c<3;++c){out.blocks.gains[c*2][block]=right[c]+(c==0?extra[0]:0);out.blocks.gains[c*2+1][block]=left[c]+(c==0?extra[1]:0);}accepted=true;}else{clear();out.blocks.classes[block]=0;}}
  else {if(sim>=.75f&&std::fabs(right[0]-left[0])<=10&&block>=2&&block<=61&&valid(3)&&valid(6)){for(unsigned c=0;c<3;++c){out.blocks.gains[c*2][block]=peak>.9f?right[c]+(c==0?extra[0]:0):std::fma(left[c]-right[c],.2f,right[c]);out.blocks.gains[c*2+1][block]=peak>.9f?left[c]+(c==0?extra[1]:0):std::fma(right[c]-left[c],.2f,left[c]);}accepted=true;}else{clear();out.blocks.classes[block]=0;}
   float weight=sim*sim;for(unsigned c=0;c<3;++c)for(unsigned eye=0;eye<2;++eye)out.blocks.gains[c*2+eye][block]*=c==0?weight:weight*.5f;
  }
  auto limit=[&](float maximum){float shifted=maximum-30.0f,t=clamp(shifted/255.0f,0,1);double factor=std::fma(.12,double(t),double(std::sqrt(1.0f-t))*.2);float base=clamp(maximum/40.0f,0,1)*5.0f;return clamp(float(std::fma(factor,double(shifted),double(base))),0,20);};
  float limits[2]={limit(std::max(leftY[0],leftY[1])),limit(std::max(rightY[0],rightY[1]))};
  if(out.blocks.gains[0][block]-limits[0]>7.5f||out.blocks.gains[1][block]-limits[1]>7.5f){clear();out.blocks.classes[block]=0;}
  else if(accepted)for(unsigned eye=0;eye<2;++eye)if(limits[eye]<out.blocks.gains[eye][block]){float ratio=limits[eye]/out.blocks.gains[eye][block];for(unsigned c=0;c<3;++c)out.blocks.gains[c*2+eye][block]*=ratio;}
  for(unsigned c=2;c<6;++c)out.blocks.gains[c][block]=clamp(out.blocks.gains[c][block],-10,10);
 }
 for(auto& plane:out.blocks.gains)for(float& v:plane)v=v/255.0f;
 return out;
}

Result<EdgeInitialization> initializeEdgeCompensation(
 std::size_t width,std::size_t height){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 if(!width||!height||width>16384||height>16384)
  return makeError(domain::contracts, ErrorCode::invalidArgument,"Invalid edge render dimensions");
 EdgeInitialization out;
 const float dsp_height=std::ceil((float(height)*float(out.dspWidth))/float(width));
 if(dsp_height>16384)return makeError(domain::contracts, ErrorCode::invalidArgument,"Edge DSP height exceeds texture limit");
 out.options.height=std::size_t(dsp_height);out.options.renderWidth=width;
 out.options.blockWidth=out.dspWidth/64;
 out.options.extent=((float(width)*.038f)/float(height))*1.5f;
 const float span=(float(out.dspWidth)*50.0f)/7680.0f;
 out.options.curve_alpha=std::exp(-2.995732307434082f/float(std::fmax(double(span),5.0)));
 out.state.centers.resize(64);for(unsigned i=0;i<64;++i)
  out.state.centers[i]=std::int32_t(i*out.options.blockWidth+out.options.blockWidth/2);
 for(auto& v:out.state.gains)v.assign(64,0);
 for(auto& v:out.state.history.yGains)v.assign(64,0);
 for(auto& v:out.state.history.histogram)v.assign(1024,0);
 out.state.history.similarity.assign(64,0);out.state.history.classes.assign(64,1);
 return out;
}

Result<EdgeFrame> analyzeEdgeFrame(
 const EdgeFrameInput& input,const EdgeFrameState& state,
 EdgeFrameOptions options){
 auto searched=searchEdgeBoundary(input.curves,input.columns,state.centers,options.height,options.blockWidth,options.curve_alpha,options.maskedThreshold);if(!searched)return searched.error();
 auto gray=calculateEdgeGrayStatistics(input.histogram);if(!gray)return gray.error();
 EdgeCompensationBlocks blocks{state.gains,searched.value().boundary.ends,searched.value().areas.overlapValid,searched.value().areas.classes};
 auto solved=solveEdgeGains(input.lightInfos,blocks,gray.value(),searched.value().areas.mismatch,options.height,options.blockWidth,options.solver);if(!solved)return solved.error();
 auto history=state.history;history.classes=searched.value().areas.previousClasses;
 EdgeCompensationSpatialStatistics stats{gray.value().histogram,searched.value().boundary.groups};
 EdgeCompensationTemporalOptions temporal{state.firstFrame,options.temporal_strength,options.preceding_overlap};
 auto post=postprocessEdgeGains(solved.value().blocks,stats,history,searched.value().boundary.centers,gray.value().peakMass,input.columns[0].size(),options.renderWidth,options.extent,temporal);if(!post)return post.error();
 EdgeCompensationScratch scratch;scratch.similarity=gray.value().similarity;for(unsigned i=0;i<2;++i)scratch.histogram[i].assign(input.histogram[i].begin(),input.histogram[i].end());for(unsigned i=0;i<3;++i)scratch.columns[i].assign(input.columns[i].begin(),input.columns[i].end());
 auto refreshed=post.value().blocks;history=post.value().history;auto status=refreshEdgeHistory(refreshed,stats,scratch,history,state.firstFrame);if(!status)return std::move(status).error();
 EdgeFrame out;out.next={searched.value().boundary.centers,refreshed.gains,std::move(history),false};out.searched=std::move(searched.value());out.gray=std::move(gray.value());out.solved=std::move(solved.value());out.postprocessed=std::move(post.value());return out;
}


Result<EdgeFrame> analyzeEdgeImages(
    const pano::platforms::host::ImageSpan& first,
    const pano::platforms::host::ImageSpan& second, const EdgeFrameState& state,
    EdgeFrameOptions options, float differenceThreshold,
    EdgeAnalysisRoute route) {
    namespace host = pano::platforms::host;
    if (options.height != first.descriptor.height || first.descriptor.width > 1920) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         "边缘补偿的 DSP 几何不合法");
    }

    EdgeFrameInput input;
    if (route == EdgeAnalysisRoute::fused) {
        auto collected = host::collectEdgeFrameInput(first, second,
                                                     differenceThreshold);
        if (!collected) return std::move(collected).error();
        // provider 与配方各有一个同名的 EdgeFrameInput：形状相同，但它们分属
        // 两层，不能互相 include。这里逐字段搬——四个字段，漏一个会让某一路
        // 的统计整段为空，而空统计不会报错，只会让那些块被判成"不补偿"。
        input.curves = std::move(collected.value().curves);
        input.columns = std::move(collected.value().columns);
        input.histogram = std::move(collected.value().histogram);
        input.lightInfos = std::move(collected.value().lightInfos);
    } else {
        auto mask = host::collectEdgeMask(first, second, differenceThreshold);
        if (!mask) return std::move(mask).error();
        input.columns = mask.value().columns;
        const host::ImageSpan images[] = {first, second};
        for (unsigned eye = 0; eye < 2U; ++eye) {
            auto light = host::collectEdgeLight(images[eye], mask.value().mask.span(),
                                                input.columns[0], input.columns[1],
                                                eye);
            if (!light) return std::move(light).error();
            input.curves[eye * 2U] = std::move(light.value().curves[0]);
            input.curves[eye * 2U + 1U] = std::move(light.value().curves[1]);
            input.histogram[eye] = std::move(light.value().histogram);
            input.lightInfos[eye] = std::move(light.value().infos);
        }
    }
    return analyzeEdgeFrame(input, state, options);
}

}  // namespace pano::recipes::studio1211
