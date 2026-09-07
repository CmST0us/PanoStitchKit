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
#include "panostitchkit/pis_flow_ai_coreml.hpp"
#include "../tests/pis_flow_ai_coreml_fixture.hpp"
#include "../tests/pis_flow_ai_pack_fixture.hpp"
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
 // Tail and SIMD boundaries on arbitrary binary data, including wrapped subtraction.
 std::array<std::uint8_t,65> encoded{},golden{};for(std::size_t i=0;i<encoded.size();++i)encoded[i]=std::uint8_t(i*19+7);
 for(std::size_t size=1;size<=encoded.size();++size){auto n=decode(encoded.data(),size,key);auto l=panostitchkit::decodeDjiDInferModelResource(encoded.data(),size);require(l.ok()&&n.size()==size&&memcmp(n.data(),l.value().data(),size)==0,"decode tail mismatch");if(size==65)memcpy(golden.data(),n.data(),size);decoded_bytes+=size;}
 std::vector<std::string>ins,outs;std::vector<std::vector<int>>ish,osh;std::vector<int>idt,odt;
 id native=[[NSClassFromString(@"dInferCoreMLExecutor") alloc]init];const auto model_path=root.string();
 require([native LoadModel:model_path ip:2 input_name:ins input_shape:ish input_dtype:idt output_name:outs output_shape:osh output_dtype:odt compiled_file:YES],"Native model load failed");
 panostitchkit::DjiPisFlowAiCoreMlModel local;auto initialized=local.initialize(argv[2],panostitchkit::DjiCoreMlComputeUnits::all);if(!initialized)throw std::runtime_error(initialized.message);
 std::uint64_t hashes[5][2]{};std::size_t compared=0;
 for(unsigned trial=0;trial<5;++trial){
  std::array<std::vector<float>,2>data;
  auto pf=trial==4?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  auto firstImage=ai_pack_fixture::input(0,pf),secondImage=ai_pack_fixture::input(1,pf);
  if(trial<3)data={{ordinary_coreml_fixture::input(0,trial),ordinary_coreml_fixture::input(1,trial)}};
  else {auto a=panostitchkit::packDjiAiCoreMlInput(firstImage.view()),b=panostitchkit::packDjiAiCoreMlInput(secondImage.view());require(a.ok()&&b.ok(),"Packing failed");data={{std::move(a).value(),std::move(b).value()}};}

  alignas(16) std::array<std::array<unsigned char,0x140>,2>abi{};Pairs inputs,outputs;
  // Audited CoremlTensorParam fields: ndim 0x100, dims 0x104, dtype 0x12c,
  // pointer 0x130. The provider accesses only these fields for fp32 arrays.
  for(int i=0;i<2;++i){int dims=4,type=7,shape[]={1,3,96,960};void*ptr=data[i].data();memcpy(abi[i].data()+0x100,&dims,4);memcpy(abi[i].data()+0x104,shape,16);memcpy(abi[i].data()+0x12c,&type,4);memcpy(abi[i].data()+0x130,&ptr,8);inputs.emplace_back(abi[i].data(),"in"+std::to_string(i));}
  require([native Invoke:inputs outputs:outputs],"Native Invoke failed");auto actual=trial<3?local.predict(data[0],data[1]):local.predictImages(firstImage.view(),secondImage.view());if(!actual)throw std::runtime_error(actual.status().message);
  for(int i=0;i<2;++i){MLMultiArray*a=[[native outputFeature]featureValueForName:i==0?@"out0":@"out1"].multiArrayValue;require(a&&a.dataType==MLMultiArrayDataTypeFloat16&&[a.shape isEqualToArray:@[@1,@2,@48,@480]],"Native output contract changed");std::vector<std::uint16_t> expected;expected.reserve(46080);
   for(int c=0;c<2;++c)for(int y=0;y<48;++y)for(int x=0;x<480;++x){auto index=c*a.strides[1].unsignedLongValue+y*a.strides[2].unsignedLongValue+x*a.strides[3].unsignedLongValue;expected.push_back(static_cast<const std::uint16_t*>(a.dataPointer)[index]);}
   require(expected==actual.value().half_bits[i],"Native/Core ML half output mismatch");compared+=expected.size();hashes[trial][i]=ordinary_coreml_fixture::hash(expected);
  }
 }
 [native release]; // Do not call private Cleanup, which deletes model files itself.
 std::ofstream fixture(argv[3]);require(bool(fixture),"Cannot write golden output");
 fixture<<"// DJI Studio 1.2.11 build 28782 dInfer direct oracle; MLComputeUnitsAll.\n#pragma once\n#include <cstdint>\nnamespace ordinary_coreml_fixture {\ninline constexpr std::uint64_t output_hashes[5][2]={\n";
 for(auto&row:hashes)fixture<<"{UINT64_C(0x"<<std::hex<<row[0]<<"),UINT64_C(0x"<<row[1]<<")},\n";
 fixture<<"};\ninline constexpr std::uint8_t decoded_bytes[65]={\n";for(auto b:golden)fixture<<std::dec<<unsigned(b)<<',';fixture<<"\n};\n}\n";fixture.close();require(bool(fixture),"Golden write incomplete");
 std::cerr<<"version=1.2.11 build=28782 decoded_bytes="<<std::dec<<decoded_bytes<<" half_values="<<compared<<" mismatches=0\n";
 return 0;
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
