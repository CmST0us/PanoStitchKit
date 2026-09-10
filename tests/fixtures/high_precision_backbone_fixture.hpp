#pragma once
#include <cmath>
#include <stdexcept>
#include "high_precision_prepare_fixture.hpp"
namespace hp_backbone_fixture {
inline std::array<std::vector<float>,2> inputs(unsigned trial){
 std::array<std::vector<float>,2> result;
 for(unsigned eye=0;eye<2;++eye){
  if(trial==2){auto image=hp_area_fixture::input(3840,384,true,eye);auto prepared=panostitchkit::prepareDjiHighPrecisionImage(image.view());if(!prepared)throw std::runtime_error(prepared.status().message);result[eye]=std::move(prepared).value().color;}
  else {result[eye].resize(3*96*768);for(std::size_t i=0;i<result[eye].size();++i)result[eye][i]=trial==0?0.f:std::fma(float((i*13+eye*73)%256),float(2.0/255.0),-1.f);}
 }
 return result;
}
}
