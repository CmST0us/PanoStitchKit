#include "panostitchkit/high_precision_coreml.hpp"
#include "fixtures/high_precision_backbone_fixture.hpp"
#include "fixtures/high_precision_temporal_fixture.hpp"
#include "fixtures/high_precision_flow_golden.hpp"
#include <mach-o/dyld.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void noPrivate(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto n:{"DJI Studio.app","ml_fis","libdInfer","openmcv2","DualStitcher","libMNN"})require(p.find(n)==std::string::npos,"Private runtime loaded");}}
int main()try{
 using namespace panostitchkit;namespace fs=std::filesystem;noPrivate();
 auto root=fs::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)/"ml_fis.framework/Resources/model";
 DjiHighPrecisionFlowModel model;DjiHighPrecisionBackboneModel backbone;DjiHighPrecisionFlowInputs previous;DjiHighPrecisionFlows previousFlow;
 require(!model.ready()&&!model.predict({}, {}, previous),"Uninitialized model predicts");
 auto status=backbone.initialize((root/"NNBackbone.mlmodelc").string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);
 status=model.initialize((root/"NNFlow.mlmodelc").string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);
 for(unsigned frame=0;frame<4;++frame){auto in=hp_backbone_fixture::inputs(frame%3);auto saved=in;auto features=backbone.predict(in[0],in[1]);require(features.ok(),"Backbone failed");bool first=frame==0||frame==3;
  auto state=prepareDjiHighPrecisionFlowInputs(features.value(),first?nullptr:&previous,first?nullptr:&previousFlow);require(state.ok(),"State preparation failed");auto hash=hp_temporal_fixture::hash(state.value());
  auto out=model.predict(in[0],in[1],state.value());if(!out)throw std::runtime_error(out.status().message);
  for(unsigned i=0;i<2;++i)require(hp_tensor_fixture::hash(out.value()[i])==hp_flow_fixture::golden[frame][i],"Native flow golden mismatch");require(in==saved&&hash==hp_temporal_fixture::hash(state.value()),"Prediction modified input/history");
  previous=std::move(state).value();previousFlow=std::move(out).value();noPrivate();std::cout<<"NNFlow source frame="<<frame<<" passed\n"<<std::flush;
 }
 auto in=hp_backbone_fixture::inputs(0);auto before=hp_temporal_fixture::hash(previous);
 auto bad=previous;bad.features[2][1].pop_back();require(!model.predict(in[0],in[1],bad),"Malformed features accepted");
 bad=previous;bad.previous_flow[0].pop_back();require(!model.predict(in[0],in[1],bad),"Malformed previous flow accepted");
 bad=previous;bad.iteration_context[1].pop_back();require(!model.predict(in[0],in[1],bad),"Malformed context accepted");
 bad=previous;bad.is_first_frame=0.5f;require(!model.predict(in[0],in[1],bad),"Invalid first-frame flag accepted");
 bad=previous;bad.features[0][0][0]=std::numeric_limits<float>::quiet_NaN();require(!model.predict(in[0],in[1],bad),"Nonfinite feature accepted");
 auto badImage=in[0];badImage[0]=2.f;require(!model.predict(badImage,in[1],previous),"Out-of-range image accepted");
 require(model.ready()&&hp_temporal_fixture::hash(previous)==before,"Invalid prediction altered valid state");
 model.reset();require(!model.ready()&&!model.predict(in[0],in[1],previous),"Reset model still predicts");
 require(!model.initialize("relative",DjiCoreMlComputeUnits::all),"Relative path accepted");
 require(!model.initialize((root/"NNFlow.mlmodelc").string(),static_cast<DjiCoreMlComputeUnits>(99)),"Invalid policy accepted");
 status=model.initialize((root/"NNBackbone.mlmodelc").string(),DjiCoreMlComputeUnits::all);require(!status&&status.message.find("fingerprint")!=std::string::npos,"Wrong model package accepted");
 noPrivate();std::cout<<"HighPrecision NNFlow source inference, history and validation passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
