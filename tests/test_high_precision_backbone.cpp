#include "panostitchkit/high_precision_coreml.hpp"
#include "fixtures/high_precision_backbone_fixture.hpp"
#include "fixtures/high_precision_backbone_golden.hpp"
#include <mach-o/dyld.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cstdlib>
#include <unistd.h>
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void noPrivate(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto n:{"DJI Studio.app","ml_fis","libdInfer","openmcv2","DualStitcher","libMNN"})require(p.find(n)==std::string::npos,"Private runtime loaded");}}
int main()try{
 using namespace panostitchkit;namespace fs=std::filesystem;noPrivate();
 auto root=fs::path(PANOSTITCHKIT_DJI_1211_RESOURCE_ROOT)/"ml_fis.framework/Resources/model/NNBackbone.mlmodelc";
 DjiHighPrecisionBackboneModel model;require(!model.ready()&&!model.predict({},{}),"Uninitialized model accepted input");
 auto status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);
 for(unsigned trial=0;trial<3;++trial){auto in=hp_backbone_fixture::inputs(trial);auto saved=in;auto out=model.predict(in[0],in[1]);if(!out)throw std::runtime_error(out.status().message);
  for(unsigned i=0;i<4;++i)require(hp_tensor_fixture::hash(out.value()[i])==hp_backbone_fixture::golden[trial][i],"Native Backbone golden mismatch");require(in==saved,"Model modified inputs");noPrivate();}
 auto input=hp_backbone_fixture::inputs(0);auto invalid=input[0];invalid[0]=std::numeric_limits<float>::quiet_NaN();require(!model.predict(invalid,input[1]),"NaN accepted");invalid[0]=2.f;require(!model.predict(invalid,input[1]),"Excessive normalized value accepted");invalid[0]=-2.f;require(!model.predict(invalid,input[1]),"Negative out-of-range value accepted");invalid.pop_back();require(!model.predict(invalid,input[1]),"Wrong shape accepted");
 require(!model.initialize(root.string(),static_cast<DjiCoreMlComputeUnits>(99))&&!model.ready(),"Invalid reinit retained model");
 require(!model.initialize("relative",DjiCoreMlComputeUnits::all),"Relative resources accepted");
 status=model.initialize(root.string(),DjiCoreMlComputeUnits::all);if(!status)throw std::runtime_error(status.message);auto again=model.predict(input[0],input[1]);require(again.ok()&&hp_tensor_fixture::hash(again.value()[0])==hp_backbone_fixture::golden[0][0],"Reset/reinit changed prediction");model.reset();require(!model.ready()&&!model.predict(input[0],input[1]),"Reset retained model");
 std::string pattern=(fs::temp_directory_path()/"hp-backbone-corrupt-XXXXXX").string();std::vector<char> temp(pattern.begin(),pattern.end());temp.push_back(0);require(mkdtemp(temp.data()),"Cannot create corruption fixture");
 struct Scratch{fs::path p;~Scratch(){std::error_code ec;fs::remove_all(p,ec);}} scratch{temp.data()};fs::create_directories(scratch.p/"analytics");std::ofstream f(scratch.p/"analytics/coremldata.bin.eng.enc",std::ios::binary);f.put('x');f.close();status=model.initialize(scratch.p.string(),DjiCoreMlComputeUnits::all);require(!status&&status.message.find("fingerprint")!=std::string::npos,"Corrupt data was not rejected by hash check");
 noPrivate();std::cout<<"HighPrecision Backbone native goldens, preprocessing, reset and resource validation passed\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
