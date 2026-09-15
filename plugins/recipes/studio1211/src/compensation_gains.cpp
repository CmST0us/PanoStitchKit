#include "pano/core/profile.hpp"
#include "pano/recipes/studio1211/compensation_gains.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pano::recipes::studio1211 {

Result<CompensationGainFactors> adjustGainFactors(
 const CompensationGrayStatistics& gray,const CompensationAreas& areas,
 const CompensationGainFactorOptions& options){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.adjustGainFactors"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation gain factor inputs");};
 const auto n=gray.similarity.size();
 if(!n||n>64||gray.peakMass.size()!=n||gray.spread.size()!=n||areas.overlapValid.size()!=n||
    !std::isfinite(options.peakThreshold)||options.peakThreshold<0||options.peakThreshold>=1||
    !std::isfinite(options.spreadThreshold)||options.spreadThreshold<=0||options.spreadThreshold>2)return invalid();
 for(const auto& c:options.channels)for(const auto* p:{&c.baseline,&c.peak,&c.spread})for(float v:*p)
  if(!std::isfinite(v)||std::abs(v)>1e10f)return invalid();
 for(std::size_t i=0;i<n;++i){
  if(gray.metadata[384+i]>4||areas.overlapValid[i]<0||areas.overlapValid[i]>1)return invalid();
  for(float v:{gray.similarity[i],gray.peakMass[i],gray.spread[i]})if(!std::isfinite(v)||v<0||v>2)return invalid();
 }
 CompensationGainFactors out;out.classes.resize(n);for(auto&v:out.values)v.resize(n);
 for(std::size_t i=0;i<n;++i){
  const auto classification=out.classes[i]=std::int32_t(gray.metadata[384+i]);
  const bool overlap=areas.overlapValid[i]!=0;
  const float delta_peak=gray.peakMass[i]-options.peakThreshold;
  const float spread=gray.spread[i];
  if(classification==2||double(delta_peak)<1e-5||
     (overlap?double(spread-options.spreadThreshold)>1e-5:double(spread+-0.25f)>1e-5)){
   for(unsigned channel=0;channel<3;++channel)for(unsigned side=0;side<2;++side)out.values[channel*2+side][i]=options.channels[channel].baseline[side];
   continue;
  }
  const float clamped_spread=std::clamp(spread,0.0f,options.spreadThreshold);
  const float similarity_scale=(gray.similarity[i]+-0.45f)/0.45f;
  const float similarity_weight=similarity_scale<0?0.3f:(1.0f-std::min(1.0f,similarity_scale))*0.3f;
  const float peak_weight=std::clamp(delta_peak/(1.0f-options.peakThreshold),0.0f,1.0f);
  float spread_weight=std::fma(std::pow(clamped_spread/options.spreadThreshold,0.8f),0.7f,similarity_weight);
  if(!overlap)spread_weight=std::clamp(spread_weight+0.3f,0.0f,1.0f);
  const float scale=overlap?1.0f:0.8f;
  for(unsigned channel=0;channel<3;++channel)for(unsigned side=0;side<2;++side){
   const auto& c=options.channels[channel];
   const float value=std::fma(peak_weight,c.peak[side]-c.baseline[side],c.baseline[side]);
   out.values[channel*2+side][i]=std::fma(spread_weight,c.spread[side]-value,value)*scale;
  }
 }
 return out;
}
Result<CompensationBlockGains> calculateGains(
 const CompensationColorStatistics& color,const CompensationGrayStatistics& gray,
 const CompensationBlocks& blocks,const CompensationAreas& areas,
 const CompensationGainFactors& factors,const CompensationBlockGains& previous,
 const CompensationGainOptions& options){
#if defined(__clang__)
 #pragma clang fp contract(off)
#endif
    ProfileScope profile{"cpu.calculateGains"};
 auto invalid=[](){return makeError(domain::contracts, ErrorCode::invalidArgument, "Invalid compensation gain solver inputs");};
 const auto n=blocks.ends.size(),w=color.counts.size()/4;
 if(!n||n>64||!w||w>16384||color.counts.size()!=w*4||color.y.size()!=w*4||color.cr.size()!=w*4||color.cb.size()!=w*4||
    gray.means[0].size()!=n||gray.means[1].size()!=n||gray.similarity.size()!=n||gray.peakMass.size()!=n||gray.spread.size()!=n||
    areas.overlapValid.size()!=n||areas.mismatch.size()!=n||areas.coverage.size()!=n||factors.classes.size()!=n)return invalid();
 int begin=0;for(int end:blocks.ends){if(end<begin||end>int(w))return invalid();begin=end;}if(begin!=int(w))return invalid();
 for(unsigned k=0;k<6;++k){if(previous.values[k].size()!=n||factors.values[k].size()!=n)return invalid();
  for(float v:previous.values[k])if(!std::isfinite(v)||v<0||v>4)return invalid();
  for(float v:factors.values[k])if(!std::isfinite(v)||v<0||v>1e10f)return invalid();
 }
 for(const auto* r:{&options.invalidY,&options.weakValidY,&options.invalidChroma,&options.weakValidChroma})
  if(!std::isfinite((*r)[0])||!std::isfinite((*r)[1])||(*r)[0]<0||(*r)[0]>(*r)[1]||(*r)[1]>4)return invalid();
 if(!std::isfinite(options.peakThreshold)||!std::isfinite(options.spreadThreshold)||options.peakThreshold<0||options.peakThreshold>1||options.spreadThreshold<0||options.spreadThreshold>2)return invalid();
 for(auto v:color.counts)if(v<0||v>16384)return invalid();
 for(const auto* p:{&color.y,&color.cr,&color.cb})for(float v:*p)if(!std::isfinite(v)||v<0||v>16384)return invalid();
 for(std::size_t i=0;i<n;++i){
  if(factors.classes[i]<0||factors.classes[i]>4||areas.overlapValid[i]<0||areas.overlapValid[i]>1)return invalid();
  for(float v:{gray.means[0][i],gray.means[1][i],gray.peakMass[i],gray.spread[i],gray.similarity[i],areas.mismatch[i],areas.coverage[i]})if(!std::isfinite(v)||v<0||v>2)return invalid();
 }
 CompensationBlockGains out=previous;out.classes=factors.classes;
 // Native v17 survives between blocks; class 4 skips recomputing these bounds.
 std::array<float,4> bounds{0.94f,0.94f,1.05f,1.05f};
 for(std::size_t i=0;i<n;++i){
  const int classification=factors.classes[i];float g[6];for(unsigned k=0;k<6;++k)g[k]=out.values[k][i];
  if(!classification){for(auto& v:out.values)v[i]=1.0f;continue;}
  float averages[3][4]={},all[3][2]={};
  auto clamp_y=[&](float value,unsigned eye){return std::clamp(value,bounds[eye?0:1],bounds[eye?2:3]);};
  if(classification!=4){
   float counts[4]={},sums[3][4]={};int first=i?blocks.ends[i-1]:0;
   for(int x=first;x<blocks.ends[i];++x)for(unsigned plane=0;plane<4;++plane){auto ix=x+plane*w;counts[plane]+=float(color.counts[ix]);sums[0][plane]+=color.y[ix];sums[1][plane]+=color.cr[ix];sums[2][plane]+=color.cb[ix];}
   for(unsigned c=0;c<3;++c)for(unsigned plane=0;plane<4;++plane)averages[c][plane]=counts[plane]?(sums[c][plane]*100.0f)/counts[plane]:0.0f;
   for(unsigned eye=0;eye<2;++eye){float mean=std::clamp(gray.means[eye][i],0.01f,1.0f);
    float light=std::fma(std::cbrt(mean),116.0f,-16.0f);
    float distance=std::fma(0.1f,1.0f-light/100.0f,0.05f)*light;
    float low=light-distance,high=light+distance;
    low=low<0?0.13793103396892548f:(low+16.0f)/116.0f;
    high=high>100?1.0f:(high+16.0f)/116.0f;
    low=low*(low*low);high=high*(high*high);
    bounds[eye?0:1]=std::clamp(std::clamp(low,0.0f,100.0f)/(mean+1e-4f),0.5f,1.0f);
    bounds[eye?2:3]=std::clamp(std::clamp(high,0.0f,100.0f)/(mean+1e-4f),1.0f,2.0f);
   }
   for(unsigned c=0;c<3;++c){
    float a=factors.values[c*2][i],b=factors.values[c*2+1][i],ml=averages[c][1],mr=averages[c][2];
    float bl=std::fma(b,counts[1],std::fma(b,counts[0],0.0f));
    float br0=std::fma(b,counts[2],0.0f),twice=a+a;
    float tl=(twice*counts[1])*ml,tr=(twice*counts[2])*mr;
    float dl=std::fma(tl,ml,bl),dr=std::fma(b,counts[3],std::fma(tr,mr,br0));
    float lr=std::fma(-tl,mr,0.0f),rl=std::fma(-tr,ml,0.0f);
    float determinant=std::fma(dl,dr,-(rl*lr));
    if(determinant!=0){float br=std::fma(b,counts[3],br0);
     float left=std::fma(dr,bl,-(br*lr))/determinant;
     float right=std::fma(-rl,bl,br*dl)/determinant;
     g[c]=c?std::clamp(left,0.92f,1.08f):clamp_y(left,0);
     g[c+3]=c?std::clamp(right,0.92f,1.08f):clamp_y(right,1);
    }else g[c]=g[c+3]=1.0f;
    all[c][0]=averages[c][0]/100.0f;all[c][1]=averages[c][3]/100.0f;
   }
   if(classification<=2&&gray.similarity[i]>0.7f){
    float weight=std::fmin(gray.similarity[i]*std::clamp(1.0f-areas.mismatch[i],0.25f,1.0f),0.75f);
    for(unsigned c=0;c<3;++c){float average=(all[c][0]+all[c][1])*0.5f+1e-5f;
     for(unsigned eye=0;eye<2;++eye){float target=average/(all[c][eye]+1e-5f);
      // The native mean-refinement branch uses left bounds for both Y targets.
      target=c?std::clamp(target,0.965f,1.036f):clamp_y(target,0);
      auto& value=g[c+eye*3];value=std::fma(weight,target-value,value);
     }
    }
   }
  }
  float peak=gray.peakMass[i],spread=gray.spread[i],similarity=gray.similarity[i];
  float ml=gray.means[0][i],mr=gray.means[1][i];
  float ratio=std::fmax(ml/mr,mr/ml);
  if(peak>0.9f||(spread<0.15f&&similarity>0.7f&&peak>0.85f)){
   float weight=std::clamp((peak+-0.8f)/0.19999998807907104f,0.0f,1.0f);float targets[2];
   if(classification==4){
    float value=std::fma(std::fmin(ml,mr),0.6f,std::fmax(ml,mr)*0.4f)+1e-4f;
    targets[0]=std::clamp(value/(ml+1e-4f),0.75f,1.5f);targets[1]=std::clamp(value/(mr+1e-4f),0.75f,1.5f);
    g[1]=g[2]=g[4]=g[5]=1.0f;
   }else{
    float ll=std::fma(std::cbrt(all[0][0]),116.0f,-16.0f),lr=std::fma(std::cbrt(all[0][1]),116.0f,-16.0f);
    float value=std::fma(std::fmin(ll,lr),0.6f,std::fmax(ll,lr)*0.4f);
    value=(value+16.0f)/116.0f;value=value*(value*value);value=std::clamp(value,0.0f,100.0f)+1e-4f;
    for(unsigned eye=0;eye<2;++eye)targets[eye]=std::clamp(value/(all[0][eye]+1e-4f),0.5f,2.0f);
    if(classification==1&&peak>0.92f&&similarity>0.8f&&ratio<1.02f){
     for(unsigned c=1;c<3;++c){float average=(std::fmin(all[c][0],all[c][1])+std::fmax(all[c][0],all[c][1]))*0.5f+1e-5f;
      for(unsigned eye=0;eye<2;++eye)g[c+eye*3]=std::clamp(average/(all[c][eye]+1e-5f),0.965f,1.036f);
     }
    }
   }
   for(unsigned eye=0;eye<2;++eye)g[eye*3]=clamp_y(std::fma(weight,targets[eye]-g[eye*3],g[eye*3]),eye);
  }
  if(ratio>1.5f){float base=(ratio+-3.5f)*-0.5f;
   float weight=std::pow(std::min(1.0f,base),1.5f);if(base<0)weight=0;
   for(float& value:g)value=std::fma(weight,value+-1.0f,1.0f);
   out.classes[i]=ratio>1.85f?4:3;
  }
  auto clamp_pair=[&](unsigned c,const std::array<float,2>& range){g[c]=std::clamp(g[c],range[0],range[1]);g[c+3]=std::clamp(g[c+3],range[0],range[1]);};
  if(!areas.overlapValid[i]){
   clamp_pair(0,options.invalidY);clamp_pair(1,options.invalidChroma);clamp_pair(2,options.invalidChroma);
   if(peak>0.999f&&similarity>0.85f&&areas.mismatch[i]<0.01f&&areas.coverage[i]<0.7f&&
      (std::abs(g[0]+-1.0f)<0.01f||std::abs(g[3]+-1.0f)<0.01f)){
    const float min_y=std::fmin(all[0][0],all[0][1]),max_y=std::fmax(all[0][0],all[0][1]);
    if(max_y-min_y<0.02f&&(min_y+max_y)*0.5f>0.5f)for(unsigned eye=0;eye<2;++eye)g[eye*3]=std::fma(g[eye*3],0.35f,0.65f);
    for(unsigned c=1;c<3;++c){float low=std::fmin(all[c][0],all[c][1]),high=std::fmax(all[c][0],all[c][1]);
     if((low+high)*0.5f>(c==1?0.3f:0.6f)&&high-low<0.015f)for(unsigned eye=0;eye<2;++eye)g[c+eye*3]=std::fma(g[c+eye*3],0.35f,0.65f);
    }
   }else if(peak<0.7f&&spread>0.25f&&(double(std::abs(g[0]+-1.0f))>0.01||double(std::abs(g[3]+-1.0f))>0.01)){
    for(float& value:g)value=1.0f;out.classes[i]=0;
   }else if(out.classes[i]==3||out.classes[i]==4)g[1]=g[2]=g[4]=g[5]=1.0f;
  }
  // Native invalid-overlap handling rejoins here, before this final constraint.
  if((peak<options.peakThreshold||spread>options.spreadThreshold)&&double(similarity)<0.7){
   clamp_pair(0,options.weakValidY);clamp_pair(1,options.weakValidChroma);clamp_pair(2,options.weakValidChroma);
  }
  if(out.classes[i]==4)g[1]=g[2]=g[4]=g[5]=1.0f;
  for(unsigned k=0;k<6;++k)out.values[k][i]=g[k];
 }
 return out;
}

}  // namespace pano::recipes::studio1211

namespace pano::recipes::studio1211 {

Result<std::array<bool, 64>> trustedColorBlocks(
    const CompensationGrayStatistics& gray, const CompensationBlocks& blocks) {
    ProfileScope profile{"cpu.trustedColorBlocks"};
    // metadata 是 uint32 缓冲，前 384 项按平面存 float 位型，之后是分类。
    const auto plane = [&](unsigned index, std::int32_t block) {
        float value = 0.0F;
        std::memcpy(&value, &gray.metadata[128 + index * 64 + block],
                    sizeof(value));
        return value;
    };

    std::array<bool, 64> trusted{};
    std::array<bool, 64> checked{};
    for (std::int32_t block : blocks.columnBlocks) {
        if (block < 0 || block >= 64) {
            return makeError(domain::runtime, ErrorCode::outOfBounds,
                             "列所属的块号越界");
        }
        if (checked[static_cast<std::size_t>(block)]) continue;
        if (gray.metadata[384 + block] > 4) {
            return makeError(domain::runtime, ErrorCode::invalidFormat,
                             "块分类超出 0..4");
        }
        for (unsigned index = 0; index < 4; ++index) {
            const float value = plane(index, block);
            if (!std::isfinite(value) || value < 0.0F) {
                return makeError(domain::runtime, ErrorCode::invalidFormat,
                                 "块统计不是有限的非负值");
            }
        }
        checked[static_cast<std::size_t>(block)] = true;
        trusted[static_cast<std::size_t>(block)] =
            plane(1, block) >= 0.99F && plane(0, block) >= 0.75F &&
            std::abs(plane(2, block) - plane(3, block)) < 0.3F &&
            gray.metadata[384 + block] != 4;
    }
    return trusted;
}

}  // namespace pano::recipes::studio1211
