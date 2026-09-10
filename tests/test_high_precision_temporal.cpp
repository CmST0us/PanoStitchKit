#include "fixtures/high_precision_temporal_fixture.hpp"
#include "fixtures/high_precision_temporal_golden.hpp"
#include <iostream>
#include <stdexcept>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main()try{
 using namespace panostitchkit;
 DjiHighPrecisionFlowInputs previous;DjiHighPrecisionFlows previousFlow;
 for(unsigned frame=0;frame<6;++frame){bool first=frame==0||frame==4;auto current=hp_temporal_fixture::features(frame);
  auto result=prepareDjiHighPrecisionFlowInputs(current,first?nullptr:&previous,first?nullptr:&previousFlow);
  require(result.ok()&&hp_temporal_fixture::hash(result.value())==hp_temporal_fixture::golden[frame],"Native history golden mismatch");
  previous=std::move(result).value();previousFlow=hp_temporal_fixture::flows(frame);
 }
 auto valid=hp_temporal_fixture::features(7);auto before=hp_temporal_fixture::hash(previous);
 require(!prepareDjiHighPrecisionFlowInputs(valid,&previous,nullptr),"Missing result history accepted");
 require(!prepareDjiHighPrecisionFlowInputs(valid,nullptr,&previousFlow),"Missing input history accepted");
 auto invalid=valid;invalid[2].pop_back();require(!prepareDjiHighPrecisionFlowInputs(invalid,&previous,&previousFlow),"Malformed current features accepted");
 auto badState=previous;badState.features[1][1].pop_back();require(!prepareDjiHighPrecisionFlowInputs(valid,&badState,&previousFlow),"Malformed historical features accepted");
 auto badFlow=previousFlow;badFlow[0].pop_back();require(!prepareDjiHighPrecisionFlowInputs(valid,&previous,&badFlow),"Malformed flow result accepted");
 require(hp_temporal_fixture::hash(previous)==before,"Failed validation changed history");
#if defined(__APPLE__)
 for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","ml_fis","libdInfer","openmcv2","DualStitcher","libMNN"})require(p.find(name)==std::string::npos,"Private runtime loaded");}
#endif
 std::cout<<"HighPrecision native temporal history, restart and validation passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
