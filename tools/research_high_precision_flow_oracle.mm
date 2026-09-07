// Explicit research oracle for DJI Studio 1.2.11 build 28782; not SDK code.
// Args: libdInfer.dylib encrypted_model_directory golden_output.hpp
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "panostitchkit/dji_model_resource.hpp"
#include "panostitchkit/high_precision_coreml.hpp"
#include "../tests/high_precision_backbone_fixture.hpp"

using Pairs = std::vector<std::pair<const void*, std::string>>;
@interface NSObject(CoreMlOracle)
- (BOOL)LoadModel:(const std::string&)path ip:(int)ip input_name:(std::vector<std::string>&)ins input_shape:(std::vector<std::vector<int>>&)ish input_dtype:(std::vector<int>&)idt output_name:(std::vector<std::string>&)outs output_shape:(std::vector<std::vector<int>>&)osh output_dtype:(std::vector<int>&)odt compiled_file:(BOOL)compiled;
- (BOOL)Invoke:(const Pairs&)inputs outputs:(Pairs&)outputs;
- (id<MLFeatureProvider>)outputFeature;
@end
namespace {
namespace fs=std::filesystem;
void require(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
std::vector<std::uint8_t> read(const fs::path&path){std::ifstream f(path,std::ios::binary);require(bool(f),"read failed");return {std::istreambuf_iterator<char>(f),{}};}
void verify(const fs::path&path){auto b=read(path);unsigned char d[32];CC_SHA256(b.data(),CC_LONG(b.size()),d);std::ostringstream h;for(auto v:d)h<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(v);require(h.str()=="41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3","Unknown dInfer fingerprint; expected 1.2.11 build 28782");}
struct Scratch{fs::path path;~Scratch(){std::error_code e;if(!path.empty())fs::remove_all(path,e);}};
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer encrypted_model_directory golden.hpp");verify(argv[1]);
 void*lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 using Decode=std::string(*)(unsigned char*,std::size_t,const std::string&);
 auto decode=reinterpret_cast<Decode>(dlsym(lib,"_ZN6dInfer13DecryptBufferEPhmRKNSt3__112basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEE"));require(decode,"Missing DecryptBuffer");
 const std::string key="c$2B!6D?VJp6Hacu";std::size_t decoded_bytes=0;
 std::string pattern=(fs::temp_directory_path()/"pano-coreml-oracle-XXXXXX").string();std::vector<char> p(pattern.begin(),pattern.end());p.push_back(0);require(mkdtemp(p.data()),"mkdtemp failed");Scratch scratch{p.data()};const auto root=scratch.path/"native.mlmodelc";
 for(const auto*name:{"analytics/coremldata.bin","coremldata.bin","metadata.json","model.mil","weights/weight.bin"}){
  auto b=read(fs::path(argv[2])/(std::string(name)+".eng.enc"));auto n=decode(b.data(),b.size(),key);auto local=panostitchkit::decodeDjiDInferModelResource(b.data(),b.size());require(local.ok(),"local decode failed");require(n.size()==local.value().size()&&memcmp(n.data(),local.value().data(),n.size())==0,"resource byte mismatch");decoded_bytes+=n.size();auto dst=root/name;fs::create_directories(dst.parent_path());std::ofstream f(dst,std::ios::binary);f.write(n.data(),n.size());require(bool(f),"oracle model write failed");
 }
 std::vector<std::string>ins,outs;std::vector<std::vector<int>>ish,osh;std::vector<int>idt,odt;
 id native=[[NSClassFromString(@"dInferCoreMLExecutor") alloc]init];const auto model_path=root.string();
 require([native LoadModel:model_path ip:2 input_name:ins input_shape:ish input_dtype:idt output_name:outs output_shape:osh output_dtype:odt compiled_file:YES],"Native model load failed");
 using namespace panostitchkit;
 DjiHighPrecisionFlowModel local;auto initialized=local.initialize(argv[2],DjiCoreMlComputeUnits::all);if(!initialized)throw std::runtime_error(initialized.message);
 DjiHighPrecisionBackboneModel backbone;initialized=backbone.initialize((fs::path(argv[2]).parent_path()/"NNBackbone.mlmodelc").string(),DjiCoreMlComputeUnits::all);if(!initialized)throw std::runtime_error(initialized.message);
 std::uint64_t hashes[4][2]{};std::size_t compared=0;DjiHighPrecisionFlowInputs previous;DjiHighPrecisionFlows previousFlow;
 for(unsigned trial=0;trial<4;++trial){auto data=hp_backbone_fixture::inputs(trial%3);auto features=backbone.predict(data[0],data[1]);require(features.ok(),"Backbone fixture prediction failed");bool first=trial==0||trial==3;
  auto state=prepareDjiHighPrecisionFlowInputs(features.value(),first?nullptr:&previous,first?nullptr:&previousFlow);require(state.ok(),"History preparation failed");
  struct Tensor{const std::vector<float>* data;std::string name;std::vector<int> shape;};std::vector<Tensor> tensors{{&data[0],"image_00",{1,3,96,768}},{&data[1],"image_01",{1,3,96,768}}};
  const char* groups[]={"features_s16_00_","features_s16_01_","features_s8_00_","features_s8_01_"};
  for(unsigned f=0;f<4;++f)for(unsigned t=0;t<3;++t)tensors.push_back({&state.value().features[f][t],groups[f]+std::to_string(t),{2,192,f<2?6:12,f<2?48:96}});
  for(unsigned i=0;i<2;++i)tensors.push_back({&state.value().previous_flow[i],"p_flow_0"+std::to_string(i),{1,2,96,768}});
  tensors.push_back({&state.value().iteration_context[0],"iter_context_s16",{1,64,6,48}});tensors.push_back({&state.value().iteration_context[1],"iter_context_s8",{1,64,12,96}});std::vector<float> flag{state.value().is_first_frame};tensors.push_back({&flag,"is_first_frame",{1}});
  alignas(16) std::array<std::array<unsigned char,0x140>,19>abi{};Pairs inputs,outputs;
  for(unsigned i=0;i<19;++i){int dims=int(tensors[i].shape.size()),type=7;void*ptr=const_cast<float*>(tensors[i].data->data());memcpy(abi[i].data()+0x100,&dims,4);memcpy(abi[i].data()+0x104,tensors[i].shape.data(),dims*4);memcpy(abi[i].data()+0x12c,&type,4);memcpy(abi[i].data()+0x130,&ptr,8);inputs.emplace_back(abi[i].data(),tensors[i].name);}
  require([native Invoke:inputs outputs:outputs],"Native NNFlow Invoke failed");auto actual=local.predict(data[0],data[1],state.value());if(!actual)throw std::runtime_error(actual.status().message);
  DjiHighPrecisionFlows expected;
  for(unsigned i=0;i<2;++i){auto array=[[native outputFeature]featureValueForName:i==0?@"flow_00":@"flow_01"].multiArrayValue;require(array&&array.dataType==MLMultiArrayDataTypeFloat32&&[array.shape isEqualToArray:@[@1,@2,@96,@768]],"Native NNFlow output contract changed");
   for(std::size_t c=0;c<2;++c)for(std::size_t y=0;y<96;++y)for(std::size_t x=0;x<768;++x){auto index=c*array.strides[1].unsignedLongValue+y*array.strides[2].unsignedLongValue+x*array.strides[3].unsignedLongValue;expected[i].push_back(static_cast<const float*>(array.dataPointer)[index]);}
   require(expected[i].size()==actual.value()[i].size()&&memcmp(expected[i].data(),actual.value()[i].data(),expected[i].size()*4)==0,"NNFlow native/source float mismatch");compared+=expected[i].size();hashes[trial][i]=hp_tensor_fixture::hash(expected[i]);
  }
  previous=std::move(state).value();previousFlow=std::move(expected);
  std::cerr<<"NNFlow frame="<<trial<<" first="<<first<<" bit_exact=1\n"<<std::flush;
 }
 [native release]; // Do not call private Cleanup, which deletes model files itself.
 std::ofstream fixture(argv[3]);require(bool(fixture),"Cannot write golden output");
 fixture<<"// 1.2.11 dInfer NNFlow direct oracle, MLComputeUnitsAll.\n#pragma once\n#include <cstdint>\nnamespace hp_flow_fixture {\ninline constexpr std::uint64_t golden[4][2]={\n";
 for(auto& row:hashes){fixture<<"{";for(auto h:row)fixture<<"UINT64_C(0x"<<std::hex<<h<<"),";fixture<<"},\n";}fixture<<"};\n}\n";fixture.close();require(bool(fixture),"Golden write failed");
 std::cerr<<"NNFlow native/source float words="<<std::dec<<compared<<" mismatches=0\n";return 0;
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
