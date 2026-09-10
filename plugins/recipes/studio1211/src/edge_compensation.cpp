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


}  // namespace pano::recipes::studio1211
