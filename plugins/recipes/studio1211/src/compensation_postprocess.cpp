#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/compensation_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace pano::recipes::studio1211 {

namespace {
float histogramSimilarity(const float* a,const float* b){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 float dot=0,aa=1e-5f,bb=1e-5f;
 for(unsigned bin=0;bin<24;++bin){dot=std::fma(a[bin],b[bin],dot);aa=std::fma(a[bin],a[bin],aa);bb=std::fma(b[bin],b[bin],bb);}
 aa=std::sqrt(aa);bb=std::sqrt(bb);
 float similarity=aa<1e-4f||bb<1e-4f?1e-5f:float(double(dot/(aa*bb))+1e-5);
 if(similarity<0.9f){
  auto peak=[](const float* h){std::pair<int,float> result{0,0};
   for(int i=0;i<22;++i){float sum=(h[i+1]+h[i])+h[i+2];if(double(sum-result.second)>1e-5)result={i+1,sum};}return result;};
  auto pa=peak(a),pb=peak(b);
  float distance=float(std::abs(pa.first-pb.first))+-1.0f;
  float score=(std::fmin(pa.second,pb.second)*(6.0f-std::clamp(distance,0.0f,6.0f)))/6.0f;
  similarity=std::fmax(std::clamp(score,0.0f,1.0f),similarity);
 }
 return similarity;
}
float interpolationSimilarity(const float* a,const float* b){
 return std::fmax(float(double(histogramSimilarity(a,b))+1e-5),0.75f);
}
}
Result<CompensationGainInterpolation> interpolateInvalidGains(
 const CompensationBlockGains& gains,const CompensationGrayStatistics& gray,
 const CompensationBlocks& blocks,const CompensationAreas& areas,std::size_t width){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.interpolateInvalidGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation gain interpolation inputs");};
 const auto n=gains.classes.size();
 // Native endpoint repair reads blocks 1 and n-2, so a single block is unsupported.
 if(n<2||n>64||!width||width>16384||blocks.centers.size()!=n||areas.initialFlags.size()!=n||areas.mismatch.size()!=n)return invalid();
 for(const auto&v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 for(unsigned eye=0;eye<2;++eye){
  if(gray.means[eye].size()!=n||gray.normalizedHistogram[eye].size()!=n*24)return invalid();
  for(float f:gray.means[eye])if(!std::isfinite(f))return invalid();
  for(float f:gray.normalizedHistogram[eye])if(!std::isfinite(f)||f<0||f>1)return invalid();
 }
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||blocks.centers[i]<0||blocks.centers[i]>=int(width)||
  areas.initialFlags[i]<0||areas.initialFlags[i]>4||!std::isfinite(areas.mismatch[i])||areas.mismatch[i]<0||areas.mismatch[i]>1)return invalid();
 CompensationGainInterpolation out{gains,gray.means};
 for(std::size_t i=0;i<n;++i){
  const int classification=gains.classes[i];if(classification==1)continue;
  std::size_t left=i,right=i;
  for(std::size_t j=0;j<n;++j){if(gains.classes[left]!=1||!areas.initialFlags[left])left=(left+n-1)%n;if(gains.classes[right]!=1||!areas.initialFlags[right])right=(right+1)%n;}
  float weight=0.5f,similarity[2][2]={{1,1},{1,1}},target[2]={1,1};
  if(left!=i&&right!=i){
   int dl=blocks.centers[i]-blocks.centers[left],dr=blocks.centers[right]-blocks.centers[i];if(dl<0)dl+=int(width);if(dr<0)dr+=int(width);
   weight=float(dr+1)/(float(dl+dr+2)+1e-6f);
   for(unsigned eye=0;eye<2;++eye){
    const auto& hist=gray.normalizedHistogram[eye];similarity[eye][0]=interpolationSimilarity(hist.data()+i*24,hist.data()+left*24);similarity[eye][1]=interpolationSimilarity(hist.data()+i*24,hist.data()+right*24);
    const auto& y=out.gains.values[eye*3];float a=std::fma(similarity[eye][0],y[left]+-1.0f,1.0f),b=std::fma(similarity[eye][1],y[right]+-1.0f,1.0f);
    target[eye]=std::fma(weight,a-b,b);
   }
  }
  for(unsigned eye=0;eye<2;++eye){auto& value=out.gains.values[eye*3][i];
   if(classification==0)value=target[eye];else value=std::fma(value-target[eye],classification==2?0.45f:classification==3?0.85f:0.75f,target[eye]);
  }
  if(areas.mismatch[i]>0.8f){
   auto& l=out.means[0];auto& r=out.means[1];
   float a=std::fma(similarity[0][0],l[left]-l[i],l[i]),b=std::fma(similarity[0][1],l[right]-l[i],l[i]);
   l[i]=std::fma(weight,a-b,b);
   // Native reads LEFT neighbor means and the UPDATED left mean for this step.
   a=std::fma(similarity[1][0],l[left]-l[i],r[i]);b=std::fma(similarity[1][1],l[right]-l[i],r[i]);
   r[i]=std::fma(weight,a-b,b);
  }
 }
 for(unsigned eye=0;eye<2;++eye){auto& y=out.gains.values[eye*3];
  y[0]=std::fma(y[1],0.65f,y[n-2]*0.35f);
  y[n-1]=std::fma(y[1],0.35f,y[n-2]*0.65f);
 }
 return out;
}
Result<CompensationBlockGains> removeGainOutliers(
 const CompensationBlockGains& gains,const CompensationAreas& areas){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.removeGainOutliers"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation outlier inputs");};
 const auto n=gains.classes.size();if(n<4||n>64||areas.overlapValid.size()!=n)return invalid();
 for(const auto&v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||areas.overlapValid[i]<0||areas.overlapValid[i]>1||(!areas.overlapValid[i]&&n<6))return invalid();
 CompensationBlockGains out=gains;
 for(std::size_t i=0;i<n;++i){if(!gains.classes[i])continue;
  int radius=areas.overlapValid[i]?4:6;float strength=areas.overlapValid[i]?0.9f:0.98f;
  const float denominator=std::fma(float(radius),2.0f,1e-4f);
  float mean[6]={},deviation[6]={};
  for(unsigned c=0;c<6;++c){const auto& v=gains.values[c];
   for(int d=1;d<=radius;++d)mean[c]+=v[(int(i)-d+int(n))%int(n)];
   for(int d=1;d<=radius;++d)mean[c]+=v[(i+d)%n];
   mean[c]/=denominator;
   for(int d=1;d<=radius;++d){float delta=v[(int(i)-d+int(n))%int(n)]-mean[c];deviation[c]+=delta*delta;}
   for(int d=1;d<=radius;++d){float delta=v[(i+d)%n]-mean[c];deviation[c]+=delta*delta;}
   deviation[c]=std::sqrt(deviation[c]/denominator)+0.02f;
  }
  float scale=(std::fmax(std::fmax(deviation[0],deviation[3]),0.025f)+-0.05f)/0.10000000894069672f;
  float y_width=scale<0.5f?0.5f:1.0f-std::min(1.0f,scale);
  for(unsigned c=0;c<6;++c){const float value=gains.values[c][i],width=c%3==0?y_width:0.5f;
   float bound=std::fma(width,deviation[c],mean[c]);
   bool replace=value>bound&&std::abs(value+-1.0f)>std::abs(bound+-1.0f);
   if(!replace){bound=std::fma(-width,deviation[c],mean[c]);replace=value<bound&&std::abs(value+-1.0f)>std::abs(bound+-1.0f);}
   if(replace){if(c%3)bound=std::fma(1.0f-bound,0.65f,bound);out.values[c][i]=std::fma(strength,bound-value,value);}
  }
 }
 return out;
}

Result<CompensationBlockGains> smoothTemporalGains(
 const CompensationBlockGains& gains,const CompensationGrayStatistics& gray,
 const CompensationAreas& areas,const CompensationBlockGains& previous,
 const std::array<std::vector<float>,2>& previousHistogram,
 const CompensationTemporalOptions& options){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.smoothTemporalGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation temporal smoothing inputs");};
 const auto n=gains.classes.size();if(!n||n>64)return invalid();
 auto validGains=[&](const CompensationBlockGains& g){
  for(const auto& v:g.values){if(v.size()!=n)return false;for(float f:v)if(!std::isfinite(f)||f<0||f>4)return false;}return true;};
 if(!validGains(gains))return invalid();
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 // Native first-frame flag skips the entire stage and does not advance history.
 if(options.firstFrame)return gains;
 if(!validGains(previous)||areas.overlapValid.size()!=n||gray.peakMass.size()!=n||
  !std::isfinite(options.yScale)||options.yScale<0||options.yScale>1||
  !std::isfinite(options.chromaScale)||options.chromaScale<0||options.chromaScale>1)return invalid();
 for(unsigned eye=0;eye<2;++eye){
  for(const auto* h:{&gray.normalizedHistogram[eye],&previousHistogram[eye]}){
   if(h->size()!=n*24)return invalid();for(float f:*h)if(!std::isfinite(f)||f<0||f>1)return invalid();
  }
 }
 for(std::size_t i=0;i<n;++i)if(areas.overlapValid[i]<0||areas.overlapValid[i]>1||!std::isfinite(gray.peakMass[i])||gray.peakMass[i]<0||gray.peakMass[i]>2)return invalid();
 auto out=gains;
 for(std::size_t i=0;i<n;++i){
  std::size_t selected=i;float best[2]={0,0};
  // Native scans i-1 and i only, and keeps the first candidate on a tie.
  for(auto candidate:{(i+n-1)%n,i}){
   float score[2];for(unsigned eye=0;eye<2;++eye)score[eye]=histogramSimilarity(gray.normalizedHistogram[eye].data()+i*24,previousHistogram[eye].data()+candidate*24);
   if(best[1]+best[0]<score[0]+score[1]){selected=candidate;best[0]=score[0];best[1]=score[1];}
  }
  if(best[0]<0.5f||best[1]<0.5f){
   for(unsigned c:{0u,3u})out.values[c][i]=std::fma(previous.values[c][i]-gains.values[c][i],0.5f,gains.values[c][i]);
   continue;
  }
  float similarity=std::fmax(best[0],best[1]);
  float y_weight=std::fmax(similarity*options.yScale,areas.overlapValid[i]?0.2f:0.5f),chroma_weight;
  const auto& peak=gray.peakMass;bool low=peak[selected]<0.8f;
  if(low!=(peak[(selected+n-1)%n]<0.8f)||low!=(peak[(selected+1)%n]<0.8f)){
   y_weight=std::fmin(y_weight,0.7f);chroma_weight=0;
  }else chroma_weight=std::fmin(similarity*options.chromaScale,0.35f);
  for(unsigned c=0;c<6;++c)out.values[c][i]=std::fma(c%3?chroma_weight:y_weight,previous.values[c][selected]-gains.values[c][i],gains.values[c][i]);
 }
 return out;
}

Status refreshHistory(
 const CompensationBlockGains& gains,CompensationGrayStatistics& gray,
 CompensationHistogramSummary& summary,CompensationHistory& history,bool firstFrame){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation history refresh inputs");};
 const auto n=gains.classes.size();if(!n||n>64)return invalid();
 auto valid=[](const std::vector<float>& v,std::size_t size,float maximum){
  if(v.size()!=size)return false;for(float f:v)if(!std::isfinite(f)||f<0||f>maximum)return false;return true;};
 for(const auto& v:gains.values)if(!valid(v,n,4))return invalid();
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 auto validMeans=[&](const std::vector<float>& v){if(v.size()!=n)return false;for(float f:v)if(!std::isfinite(f))return false;return true;};
 if(!valid(gray.similarity,n,2))return invalid();
 for(unsigned eye=0;eye<2;++eye){
  if(!validMeans(gray.means[eye])||!valid(gray.normalizedHistogram[eye],n*24,1)||summary.histogram[eye].size()!=64*24)return invalid();
  if(!firstFrame&&(!validMeans(history.means[eye])||!valid(history.normalizedHistogram[eye],n*24,1)))return invalid();
 }
 // Build state before modifying caller buffers, also allowing gains to refer to
 // history.gains. Historical gains/classes/similarity are overwritten directly.
 auto next=history;next.gains=gains;next.similarity=gray.similarity;
 for(unsigned eye=0;eye<2;++eye){
  if(firstFrame){next.means[eye]=gray.means[eye];next.normalizedHistogram[eye]=gray.normalizedHistogram[eye];}
  else for(std::size_t i=0;i<n;++i)for(unsigned bin=0;bin<24;++bin){
   auto offset=i*24+bin;float current=gray.normalizedHistogram[eye][offset];
   next.normalizedHistogram[eye][offset]=float(std::fma(double(next.normalizedHistogram[eye][offset]-current),0.75,double(current)));
   // This update is INSIDE the native 24-bin loop; do not collapse it to one step.
   current=gray.means[eye][i];next.means[eye][i]=float(std::fma(double(next.means[eye][i]-current),0.8,double(current)));
  }
 }
 history=std::move(next);
 for(unsigned eye=0;eye<2;++eye){std::fill(gray.normalizedHistogram[eye].begin(),gray.normalizedHistogram[eye].end(),0);std::fill_n(summary.histogram[eye].begin(),n*24,0);}
 return success();
}

Result<CompensationSpatialGains> smoothSpatialGains(
 const CompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
 const CompensationBlocks& blocks){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.smoothSpatialGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation spatial smoothing inputs");};
 const auto n=gains.classes.size();if(n<2||n>64||blocks.peakGroups.size()!=n)return invalid();
 for(const auto& v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 // Native invalid-block interpolation can produce signed intermediate means.
 for(const auto& v:means){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f))return invalid();}
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 CompensationSpatialGains out{gains,means};
 for(unsigned eye=0;eye<2;++eye){
  auto forward=gains.values[eye*3],reverse=forward,forward_mean=means[eye],reverse_mean=forward_mean;
  auto step=[&](std::vector<float>& y,std::vector<float>& m,std::size_t i,std::size_t neighbor){
   // Weight reads the original means, while filtered values are recursive.
   float ratio=std::fmin(means[eye][i],means[eye][neighbor])/(std::fmax(means[eye][i],means[eye][neighbor])+1e-4f);
   float weight=(blocks.peakGroups[i]==blocks.peakGroups[neighbor]?0.75f:0.85f)*std::clamp(std::fma(ratio,0.2f,(1.0f-ratio)*0.9f),0.5f,1.0f);
   y[i]=std::fma(weight,y[neighbor]-y[i],y[i]);m[i]=std::fma(weight,m[neighbor]-m[i],m[i]);
  };
  // Native forward sweep has n+1 steps; reverse has n+2, with different origins.
  for(int raw=-1;raw<int(n);++raw){auto i=std::size_t(raw+int(n))%n;step(forward,forward_mean,i,(i+n-1)%n);}
  for(int raw=int(2*n+1);raw>=int(n);--raw){auto i=std::size_t(raw)%n;step(reverse,reverse_mean,i,(i+1)%n);}
  auto& y=out.gains.values[eye*3];auto& m=out.means[eye];
  for(std::size_t i=0;i<n;++i){y[i]=(forward[i]+reverse[i])*0.5f;m[i]=(forward_mean[i]+reverse_mean[i])*0.5f;}
  y[0]=std::fma(y[1],0.65f,y[n-2]*0.35f);
  y[n-1]=std::fma(y[1],0.35f,y[n-2]*0.65f);
  m[0]=(std::fma(m[1],0.65f,m[n-2]*0.35f)+m[0])*0.5f;
  m[n-1]=(std::fma(m[1],0.35f,m[n-2]*0.65f)+m[n-1])*0.5f;
  for(unsigned c=1;c<3;++c){out.gains.values[eye*3+c][0]=1;out.gains.values[eye*3+c][n-1]=1;}
 }
 return out;
}

Result<CompensationColumnGains> extendGains(
 const CompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
 const CompensationBlocks& blocks,const std::array<std::vector<float>,2>& columnGray,
 std::size_t renderWidth,bool includeDsp){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.extendGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation column gain inputs");};
 const auto n=gains.classes.size(),width=columnGray[0].size();
 if(!n||n>64||!width||width>16384||!renderWidth||renderWidth>16384||blocks.ends.size()!=n)return invalid();
 for(const auto& v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 // Native invalid-block interpolation can produce signed intermediate means.
 for(const auto& v:means){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f))return invalid();}
 for(const auto& v:columnGray){if(v.size()!=width)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>255)return invalid();}
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||blocks.ends[i]<0||blocks.ends[i]>int(width)||(i&&blocks.ends[i]<blocks.ends[i-1]))return invalid();
 CompensationColumnGains out;for(auto& v:out.render)v.resize(renderWidth*4);if(includeDsp)for(auto& v:out.dsp)v.resize(width*4);
 const float scale=float(renderWidth)/float(width),inverse=float(width)/float(renderWidth);
 auto store=[&](std::array<std::vector<float>,4>& buffers,std::size_t x,std::size_t block,unsigned eye,float gray,float weight){
  float mixed=std::fma(weight,gray/255.0f-means[eye][block],means[eye][block]);
  for(unsigned copy=0;copy<2;++copy){auto* p=buffers[eye+copy*2].data()+x*4;for(unsigned c=0;c<3;++c)p[c]=gains.values[eye*3+c][block];p[3]=mixed;}
 };
 for(std::size_t block=0;block<n;++block){
  int begin=block?int(scale*float(blocks.ends[block-1])):0,end=block+1==n?int(renderWidth):int(scale*float(blocks.ends[block]));
  float weight=block<2||block+2>=n?0.1f:0.75f;
  for(int x=begin;x<std::min(end,int(renderWidth));++x){
   float position=std::clamp(std::fma(inverse,float(x)+0.5f,-0.5f),0.0f,float(width));
   auto index=std::size_t(std::floor(position)),next=(index+1)%width;float fraction=position-float(index);
   for(unsigned eye=0;eye<2;++eye){const auto& g=columnGray[eye];float gray=std::fma(1.0f-fraction,g[index],fraction*g[next]);store(out.render,x,block,eye,gray,weight);}
  }
  if(includeDsp){
   begin=block?blocks.ends[block-1]:0;end=block+1==n?int(width):blocks.ends[block];weight=block==0||block+1==n?0.1f:0.6f;
   for(int x=begin;x<std::min(end,int(width));++x)for(unsigned eye=0;eye<2;++eye)store(out.dsp,x,block,eye,columnGray[eye][x],weight);
  }
 }
 return out;
}

Result<CompensationSmoothedColumns> smoothColumnGains(
 const CompensationColumnGains& columns,const CompensationBlocks& blocks,
 const CompensationAreas& areas,const std::vector<std::int32_t>& classes,
 std::size_t dspWidth,float extent){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.smoothColumnGains"};
    ProfileScope validateProfile{"cpu.smoothColumnGains.validate"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation column smoothing inputs");};
 const auto n=classes.size(),width=columns.render[0].size()/4;
 if(!n||n>64||!width||width>16384||!dspWidth||dspWidth>16384||!std::isfinite(extent)||extent<0||
  blocks.ends.size()!=n||blocks.peakGroups.size()!=n||areas.overlapValid.size()!=n||areas.coverage.size()!=n)return invalid();
 bool has_dsp=false;for(const auto& v:columns.dsp)has_dsp=has_dsp||!v.empty();
 for(unsigned kind=0;kind<2;++kind){const auto& buffers=kind?columns.dsp:columns.render;const auto size=kind?(has_dsp?dspWidth*4:0):width*4;
  for(const auto& v:buffers){if(v.size()!=size)return invalid();for(std::size_t i=0;i<v.size();++i)if(!std::isfinite(v[i])||(i%4!=3&&(v[i]<0||v[i]>4)))return invalid();}
 }
 for(std::size_t i=0;i<n;++i)if(classes[i]<0||classes[i]>4||areas.overlapValid[i]<0||areas.overlapValid[i]>1||!std::isfinite(areas.coverage[i])||areas.coverage[i]<0||areas.coverage[i]>1||blocks.ends[i]<0||blocks.ends[i]>int(dspWidth)||(i&&blocks.ends[i]<blocks.ends[i-1]))return invalid();
 validateProfile.finish();
 ProfileScope filterProfile{"cpu.smoothColumnGains.filterAndCopy"};
 CompensationSmoothedColumns out;out.columns=columns;
 auto filter=[&](std::array<std::vector<float>,4>& buffers,std::size_t output_width,bool render){
  const float scaled=float(output_width)*0.0078125f;
  const float same_weight=std::exp(-1.8971199989318848f/std::fmax(scaled,20.0f));
  const float different_weight=std::exp(-1.6094379425048828f/std::fmax(scaled,25.0f));
  const float scale=float(output_width)/float(dspWidth);
  auto end=[&](std::size_t b){return b+1==n?int(output_width):render?int(scale*float(blocks.ends[b])):blocks.ends[b];};
  auto sweep=[&](std::size_t b,bool reverse){
   auto neighbor=reverse?(b+1)%n:(b+n-1)%n;
   if(areas.coverage[b]<0.01f||areas.coverage[neighbor]<0.01f)return;
   float weight=areas.overlapValid[b]==areas.overlapValid[neighbor]&&classes[b]==classes[neighbor]&&blocks.peakGroups[b]==blocks.peakGroups[neighbor]?same_weight:different_weight;
   int begin=b?end(b-1):0,finish=end(b);
   for(int x=reverse?finish-1:begin;reverse?x>=begin:x<finish;reverse?--x:++x){
    auto adjacent=reverse?(std::size_t(x)+1)%output_width:(std::size_t(x)+output_width-1)%output_width;
    for(unsigned eye=0;eye<2;++eye){auto& v=buffers[eye+(reverse?2:0)];for(unsigned c=0;c<4;++c){auto i=std::size_t(x)*4+c;v[i]=std::fma(weight,v[adjacent*4+c]-v[i],v[i]);}}
   }
  };
  for(std::size_t b=0;b<n;++b)sweep(b,false);
  for(std::size_t b=n;b-->0;)sweep(b,true);
  for(unsigned eye=0;eye<2;++eye)for(std::size_t i=0;i<output_width*4;++i)buffers[eye][i]=(buffers[eye][i]+buffers[eye+2][i])*0.5f;
 };
 filter(out.columns.render,width,true);if(has_dsp)filter(out.columns.dsp,dspWidth,false);
 for(auto& v:out.gains)v.resize(width);for(auto& v:out.gray)v.resize(width);
 for(unsigned eye=0;eye<2;++eye)for(std::size_t x=0;x<width;++x){const auto* p=out.columns.render[eye].data()+x*4;
  for(unsigned c=0;c<3;++c)out.gains[eye*3+c][x]=extent>1?p[c]:1;out.gray[eye][x]=p[3];
 }
 return out;
}

Result<CompensationPostprocessedGains> postprocessGains(
 const CompensationBlockGains& gains,const CompensationGrayStatistics& gray,
 const CompensationBlocks& blocks,const CompensationAreas& areas,
 const CompensationHistory& history,const std::array<std::vector<float>,2>& columnGray,
 std::size_t renderWidth,bool includeDsp,float extent,const CompensationTemporalOptions& temporal){
    ProfileScope profile{"cpu.postprocessGains"};
 auto interpolated=interpolateInvalidGains(gains,gray,blocks,areas,columnGray[0].size());if(!interpolated)return std::move(interpolated).error();
 auto filtered=removeGainOutliers(interpolated.value().gains,areas);if(!filtered)return std::move(filtered).error();
 auto time=smoothTemporalGains(filtered.value(),gray,areas,history.gains,history.normalizedHistogram,temporal);if(!time)return std::move(time).error();
 auto spatial=smoothSpatialGains(time.value(),interpolated.value().means,blocks);if(!spatial)return std::move(spatial).error();
 auto extended=extendGains(spatial.value().gains,spatial.value().means,blocks,columnGray,renderWidth,includeDsp);if(!extended)return std::move(extended).error();
 auto columns=smoothColumnGains(extended.value(),blocks,areas,spatial.value().gains.classes,columnGray[0].size(),extent);if(!columns)return std::move(columns).error();
 return CompensationPostprocessedGains{std::move(spatial.value().gains),std::move(spatial.value().means),std::move(columns.value())};
}
}  // namespace pano::recipes::studio1211
