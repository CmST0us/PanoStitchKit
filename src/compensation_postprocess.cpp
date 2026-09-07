#include "panostitchkit/pis_flow_ai_warp.hpp"
#include <algorithm>
#include <cmath>
namespace panostitchkit {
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
Result<DjiCompensationGainInterpolation> interpolateDjiCompensationInvalidGains(
 const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
 const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,std::size_t width){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation gain interpolation inputs");};
 const auto n=gains.classes.size();
 // Native endpoint repair reads blocks 1 and n-2, so a single block is unsupported.
 if(n<2||n>64||!width||width>16384||blocks.centers.size()!=n||areas.initial_flags.size()!=n||areas.mismatch.size()!=n)return invalid();
 for(const auto&v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 for(unsigned eye=0;eye<2;++eye){
  if(gray.means[eye].size()!=n||gray.normalized_histogram[eye].size()!=n*24)return invalid();
  for(float f:gray.means[eye])if(!std::isfinite(f))return invalid();
  for(float f:gray.normalized_histogram[eye])if(!std::isfinite(f)||f<0||f>1)return invalid();
 }
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||blocks.centers[i]<0||blocks.centers[i]>=int(width)||
  areas.initial_flags[i]<0||areas.initial_flags[i]>4||!std::isfinite(areas.mismatch[i])||areas.mismatch[i]<0||areas.mismatch[i]>1)return invalid();
 DjiCompensationGainInterpolation out{gains,gray.means};
 for(std::size_t i=0;i<n;++i){
  const int classification=gains.classes[i];if(classification==1)continue;
  std::size_t left=i,right=i;
  for(std::size_t j=0;j<n;++j){if(gains.classes[left]!=1||!areas.initial_flags[left])left=(left+n-1)%n;if(gains.classes[right]!=1||!areas.initial_flags[right])right=(right+1)%n;}
  float weight=0.5f,similarity[2][2]={{1,1},{1,1}},target[2]={1,1};
  if(left!=i&&right!=i){
   int dl=blocks.centers[i]-blocks.centers[left],dr=blocks.centers[right]-blocks.centers[i];if(dl<0)dl+=int(width);if(dr<0)dr+=int(width);
   weight=float(dr+1)/(float(dl+dr+2)+1e-6f);
   for(unsigned eye=0;eye<2;++eye){
    const auto& hist=gray.normalized_histogram[eye];similarity[eye][0]=interpolationSimilarity(hist.data()+i*24,hist.data()+left*24);similarity[eye][1]=interpolationSimilarity(hist.data()+i*24,hist.data()+right*24);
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
Result<DjiCompensationBlockGains> removeDjiCompensationGainOutliers(
 const DjiCompensationBlockGains& gains,const DjiCompensationAreas& areas){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation outlier inputs");};
 const auto n=gains.classes.size();if(n<4||n>64||areas.overlap_valid.size()!=n)return invalid();
 for(const auto&v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||areas.overlap_valid[i]<0||areas.overlap_valid[i]>1||(!areas.overlap_valid[i]&&n<6))return invalid();
 DjiCompensationBlockGains out=gains;
 for(std::size_t i=0;i<n;++i){if(!gains.classes[i])continue;
  int radius=areas.overlap_valid[i]?4:6;float strength=areas.overlap_valid[i]?0.9f:0.98f;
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

Result<DjiCompensationBlockGains> smoothDjiCompensationTemporalGains(
 const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
 const DjiCompensationAreas& areas,const DjiCompensationBlockGains& previous,
 const std::array<std::vector<float>,2>& previous_histogram,
 const DjiCompensationTemporalOptions& options){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation temporal smoothing inputs");};
 const auto n=gains.classes.size();if(!n||n>64)return invalid();
 auto validGains=[&](const DjiCompensationBlockGains& g){
  for(const auto& v:g.values){if(v.size()!=n)return false;for(float f:v)if(!std::isfinite(f)||f<0||f>4)return false;}return true;};
 if(!validGains(gains))return invalid();
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 // Native first-frame flag skips the entire stage and does not advance history.
 if(options.first_frame)return gains;
 if(!validGains(previous)||areas.overlap_valid.size()!=n||gray.peak_mass.size()!=n||
  !std::isfinite(options.y_scale)||options.y_scale<0||options.y_scale>1||
  !std::isfinite(options.chroma_scale)||options.chroma_scale<0||options.chroma_scale>1)return invalid();
 for(unsigned eye=0;eye<2;++eye){
  for(const auto* h:{&gray.normalized_histogram[eye],&previous_histogram[eye]}){
   if(h->size()!=n*24)return invalid();for(float f:*h)if(!std::isfinite(f)||f<0||f>1)return invalid();
  }
 }
 for(std::size_t i=0;i<n;++i)if(areas.overlap_valid[i]<0||areas.overlap_valid[i]>1||!std::isfinite(gray.peak_mass[i])||gray.peak_mass[i]<0||gray.peak_mass[i]>2)return invalid();
 auto out=gains;
 for(std::size_t i=0;i<n;++i){
  std::size_t selected=i;float best[2]={0,0};
  // Native scans i-1 and i only, and keeps the first candidate on a tie.
  for(auto candidate:{(i+n-1)%n,i}){
   float score[2];for(unsigned eye=0;eye<2;++eye)score[eye]=histogramSimilarity(gray.normalized_histogram[eye].data()+i*24,previous_histogram[eye].data()+candidate*24);
   if(best[1]+best[0]<score[0]+score[1]){selected=candidate;best[0]=score[0];best[1]=score[1];}
  }
  if(best[0]<0.5f||best[1]<0.5f){
   for(unsigned c:{0u,3u})out.values[c][i]=std::fma(previous.values[c][i]-gains.values[c][i],0.5f,gains.values[c][i]);
   continue;
  }
  float similarity=std::fmax(best[0],best[1]);
  float y_weight=std::fmax(similarity*options.y_scale,areas.overlap_valid[i]?0.2f:0.5f),chroma_weight;
  const auto& peak=gray.peak_mass;bool low=peak[selected]<0.8f;
  if(low!=(peak[(selected+n-1)%n]<0.8f)||low!=(peak[(selected+1)%n]<0.8f)){
   y_weight=std::fmin(y_weight,0.7f);chroma_weight=0;
  }else chroma_weight=std::fmin(similarity*options.chroma_scale,0.35f);
  for(unsigned c=0;c<6;++c)out.values[c][i]=std::fma(c%3?chroma_weight:y_weight,previous.values[c][selected]-gains.values[c][i],gains.values[c][i]);
 }
 return out;
}

Status refreshDjiCompensationHistory(
 const DjiCompensationBlockGains& gains,DjiCompensationGrayStatistics& gray,
 DjiCompensationHistogramSummary& summary,DjiCompensationHistory& history,bool first_frame){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation history refresh inputs");};
 const auto n=gains.classes.size();if(!n||n>64)return invalid();
 auto valid=[](const std::vector<float>& v,std::size_t size,float maximum){
  if(v.size()!=size)return false;for(float f:v)if(!std::isfinite(f)||f<0||f>maximum)return false;return true;};
 for(const auto& v:gains.values)if(!valid(v,n,4))return invalid();
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 auto validMeans=[&](const std::vector<float>& v){if(v.size()!=n)return false;for(float f:v)if(!std::isfinite(f))return false;return true;};
 if(!valid(gray.similarity,n,2))return invalid();
 for(unsigned eye=0;eye<2;++eye){
  if(!validMeans(gray.means[eye])||!valid(gray.normalized_histogram[eye],n*24,1)||summary.histogram[eye].size()!=64*24)return invalid();
  if(!first_frame&&(!validMeans(history.means[eye])||!valid(history.normalized_histogram[eye],n*24,1)))return invalid();
 }
 // Build state before modifying caller buffers, also allowing gains to refer to
 // history.gains. Historical gains/classes/similarity are overwritten directly.
 auto next=history;next.gains=gains;next.similarity=gray.similarity;
 for(unsigned eye=0;eye<2;++eye){
  if(first_frame){next.means[eye]=gray.means[eye];next.normalized_histogram[eye]=gray.normalized_histogram[eye];}
  else for(std::size_t i=0;i<n;++i)for(unsigned bin=0;bin<24;++bin){
   auto offset=i*24+bin;float current=gray.normalized_histogram[eye][offset];
   next.normalized_histogram[eye][offset]=float(std::fma(double(next.normalized_histogram[eye][offset]-current),0.75,double(current)));
   // This update is INSIDE the native 24-bin loop; do not collapse it to one step.
   current=gray.means[eye][i];next.means[eye][i]=float(std::fma(double(next.means[eye][i]-current),0.8,double(current)));
  }
 }
 history=std::move(next);
 for(unsigned eye=0;eye<2;++eye){std::fill(gray.normalized_histogram[eye].begin(),gray.normalized_histogram[eye].end(),0);std::fill_n(summary.histogram[eye].begin(),n*24,0);}
 return Status::success();
}

Result<DjiCompensationSpatialGains> smoothDjiCompensationSpatialGains(
 const DjiCompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
 const DjiCompensationBlocks& blocks){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation spatial smoothing inputs");};
 const auto n=gains.classes.size();if(n<2||n>64||blocks.peak_groups.size()!=n)return invalid();
 for(const auto& v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 // Native invalid-block interpolation can produce signed intermediate means.
 for(const auto& v:means){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f))return invalid();}
 for(auto c:gains.classes)if(c<0||c>4)return invalid();
 DjiCompensationSpatialGains out{gains,means};
 for(unsigned eye=0;eye<2;++eye){
  auto forward=gains.values[eye*3],reverse=forward,forward_mean=means[eye],reverse_mean=forward_mean;
  auto step=[&](std::vector<float>& y,std::vector<float>& m,std::size_t i,std::size_t neighbor){
   // Weight reads the original means, while filtered values are recursive.
   float ratio=std::fmin(means[eye][i],means[eye][neighbor])/(std::fmax(means[eye][i],means[eye][neighbor])+1e-4f);
   float weight=(blocks.peak_groups[i]==blocks.peak_groups[neighbor]?0.75f:0.85f)*std::clamp(std::fma(ratio,0.2f,(1.0f-ratio)*0.9f),0.5f,1.0f);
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

Result<DjiCompensationColumnGains> extendDjiCompensationGains(
 const DjiCompensationBlockGains& gains,const std::array<std::vector<float>,2>& means,
 const DjiCompensationBlocks& blocks,const std::array<std::vector<float>,2>& column_gray,
 std::size_t render_width,bool include_dsp){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation column gain inputs");};
 const auto n=gains.classes.size(),width=column_gray[0].size();
 if(!n||n>64||!width||width>16384||!render_width||render_width>16384||blocks.ends.size()!=n)return invalid();
 for(const auto& v:gains.values){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>4)return invalid();}
 // Native invalid-block interpolation can produce signed intermediate means.
 for(const auto& v:means){if(v.size()!=n)return invalid();for(float f:v)if(!std::isfinite(f))return invalid();}
 for(const auto& v:column_gray){if(v.size()!=width)return invalid();for(float f:v)if(!std::isfinite(f)||f<0||f>255)return invalid();}
 for(std::size_t i=0;i<n;++i)if(gains.classes[i]<0||gains.classes[i]>4||blocks.ends[i]<0||blocks.ends[i]>int(width)||(i&&blocks.ends[i]<blocks.ends[i-1]))return invalid();
 DjiCompensationColumnGains out;for(auto& v:out.render)v.resize(render_width*4);if(include_dsp)for(auto& v:out.dsp)v.resize(width*4);
 const float scale=float(render_width)/float(width),inverse=float(width)/float(render_width);
 auto store=[&](std::array<std::vector<float>,4>& buffers,std::size_t x,std::size_t block,unsigned eye,float gray,float weight){
  float mixed=std::fma(weight,gray/255.0f-means[eye][block],means[eye][block]);
  for(unsigned copy=0;copy<2;++copy){auto* p=buffers[eye+copy*2].data()+x*4;for(unsigned c=0;c<3;++c)p[c]=gains.values[eye*3+c][block];p[3]=mixed;}
 };
 for(std::size_t block=0;block<n;++block){
  int begin=block?int(scale*float(blocks.ends[block-1])):0,end=block+1==n?int(render_width):int(scale*float(blocks.ends[block]));
  float weight=block<2||block+2>=n?0.1f:0.75f;
  for(int x=begin;x<std::min(end,int(render_width));++x){
   float position=std::clamp(std::fma(inverse,float(x)+0.5f,-0.5f),0.0f,float(width));
   auto index=std::size_t(std::floor(position)),next=(index+1)%width;float fraction=position-float(index);
   for(unsigned eye=0;eye<2;++eye){const auto& g=column_gray[eye];float gray=std::fma(1.0f-fraction,g[index],fraction*g[next]);store(out.render,x,block,eye,gray,weight);}
  }
  if(include_dsp){
   begin=block?blocks.ends[block-1]:0;end=block+1==n?int(width):blocks.ends[block];weight=block==0||block+1==n?0.1f:0.6f;
   for(int x=begin;x<std::min(end,int(width));++x)for(unsigned eye=0;eye<2;++eye)store(out.dsp,x,block,eye,column_gray[eye][x],weight);
  }
 }
 return out;
}

Result<DjiCompensationSmoothedColumns> smoothDjiCompensationColumnGains(
 const DjiCompensationColumnGains& columns,const DjiCompensationBlocks& blocks,
 const DjiCompensationAreas& areas,const std::vector<std::int32_t>& classes,
 std::size_t dsp_width,float extent){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
 auto invalid=[](){return Status::error(ErrorCode::invalid_argument,"Invalid compensation column smoothing inputs");};
 const auto n=classes.size(),width=columns.render[0].size()/4;
 if(!n||n>64||!width||width>16384||!dsp_width||dsp_width>16384||!std::isfinite(extent)||extent<0||
  blocks.ends.size()!=n||blocks.peak_groups.size()!=n||areas.overlap_valid.size()!=n||areas.coverage.size()!=n)return invalid();
 bool has_dsp=false;for(const auto& v:columns.dsp)has_dsp=has_dsp||!v.empty();
 for(unsigned kind=0;kind<2;++kind){const auto& buffers=kind?columns.dsp:columns.render;const auto size=kind?(has_dsp?dsp_width*4:0):width*4;
  for(const auto& v:buffers){if(v.size()!=size)return invalid();for(std::size_t i=0;i<v.size();++i)if(!std::isfinite(v[i])||(i%4!=3&&(v[i]<0||v[i]>4)))return invalid();}
 }
 for(std::size_t i=0;i<n;++i)if(classes[i]<0||classes[i]>4||areas.overlap_valid[i]<0||areas.overlap_valid[i]>1||!std::isfinite(areas.coverage[i])||areas.coverage[i]<0||areas.coverage[i]>1||blocks.ends[i]<0||blocks.ends[i]>int(dsp_width)||(i&&blocks.ends[i]<blocks.ends[i-1]))return invalid();
 DjiCompensationSmoothedColumns out;out.columns=columns;
 auto filter=[&](std::array<std::vector<float>,4>& buffers,std::size_t output_width,bool render){
  const float scaled=float(output_width)*0.0078125f;
  const float same_weight=std::exp(-1.8971199989318848f/std::fmax(scaled,20.0f));
  const float different_weight=std::exp(-1.6094379425048828f/std::fmax(scaled,25.0f));
  const float scale=float(output_width)/float(dsp_width);
  auto end=[&](std::size_t b){return b+1==n?int(output_width):render?int(scale*float(blocks.ends[b])):blocks.ends[b];};
  auto sweep=[&](std::size_t b,bool reverse){
   auto neighbor=reverse?(b+1)%n:(b+n-1)%n;
   if(areas.coverage[b]<0.01f||areas.coverage[neighbor]<0.01f)return;
   float weight=areas.overlap_valid[b]==areas.overlap_valid[neighbor]&&classes[b]==classes[neighbor]&&blocks.peak_groups[b]==blocks.peak_groups[neighbor]?same_weight:different_weight;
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
 filter(out.columns.render,width,true);if(has_dsp)filter(out.columns.dsp,dsp_width,false);
 for(auto& v:out.gains)v.resize(width);for(auto& v:out.gray)v.resize(width);
 for(unsigned eye=0;eye<2;++eye)for(std::size_t x=0;x<width;++x){const auto* p=out.columns.render[eye].data()+x*4;
  for(unsigned c=0;c<3;++c)out.gains[eye*3+c][x]=extent>1?p[c]:1;out.gray[eye][x]=p[3];
 }
 return out;
}

Result<DjiCompensationPostprocessedGains> postprocessDjiCompensationGains(
 const DjiCompensationBlockGains& gains,const DjiCompensationGrayStatistics& gray,
 const DjiCompensationBlocks& blocks,const DjiCompensationAreas& areas,
 const DjiCompensationHistory& history,const std::array<std::vector<float>,2>& column_gray,
 std::size_t render_width,bool include_dsp,float extent,const DjiCompensationTemporalOptions& temporal){
 auto interpolated=interpolateDjiCompensationInvalidGains(gains,gray,blocks,areas,column_gray[0].size());if(!interpolated)return interpolated.status();
 auto filtered=removeDjiCompensationGainOutliers(interpolated.value().gains,areas);if(!filtered)return filtered.status();
 auto time=smoothDjiCompensationTemporalGains(filtered.value(),gray,areas,history.gains,history.normalized_histogram,temporal);if(!time)return time.status();
 auto spatial=smoothDjiCompensationSpatialGains(time.value(),interpolated.value().means,blocks);if(!spatial)return spatial.status();
 auto extended=extendDjiCompensationGains(spatial.value().gains,spatial.value().means,blocks,column_gray,render_width,include_dsp);if(!extended)return extended.status();
 auto columns=smoothDjiCompensationColumnGains(extended.value(),blocks,areas,spatial.value().gains.classes,column_gray[0].size(),extent);if(!columns)return columns.status();
 return DjiCompensationPostprocessedGains{std::move(spatial.value().gains),std::move(spatial.value().means),std::move(columns.value())};
}

}
