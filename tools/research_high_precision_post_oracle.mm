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
#include "../tests/high_precision_post_fixture.hpp"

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

struct Tensor {const std::vector<float>* values;const char* name;int c,h,w;};
std::vector<std::vector<float>> nativePredict(id model,const std::vector<Tensor>& tensors,const std::vector<Tensor>& outputs){
 std::vector<std::array<unsigned char,0x140>> abi(tensors.size());Pairs in,out;
 for(std::size_t i=0;i<tensors.size();++i){int dims=4,type=7,shape[]={1,tensors[i].c,tensors[i].h,tensors[i].w};void* ptr=const_cast<float*>(tensors[i].values->data());memcpy(abi[i].data()+0x100,&dims,4);memcpy(abi[i].data()+0x104,shape,16);memcpy(abi[i].data()+0x12c,&type,4);memcpy(abi[i].data()+0x130,&ptr,8);in.emplace_back(abi[i].data(),tensors[i].name);}
 require([model Invoke:in outputs:out],"Native post Invoke failed");std::vector<std::vector<float>> result;
 for(const auto& spec:outputs){auto a=[[model outputFeature]featureValueForName:@(spec.name)].multiArrayValue;require(a&&a.dataType==MLMultiArrayDataTypeFloat32&&[a.shape isEqualToArray:@[@1,@(spec.c),@(spec.h),@(spec.w)]],"Native post output contract changed");result.emplace_back(std::size_t(spec.c)*spec.h*spec.w);auto& values=result.back();for(int c=0;c<spec.c;++c)for(int y=0;y<spec.h;++y)for(int x=0;x<spec.w;++x)values[(std::size_t(c)*spec.h+y)*spec.w+x]=static_cast<const float*>(a.dataPointer)[c*a.strides[1].unsignedLongValue+y*a.strides[2].unsignedLongValue+x*a.strides[3].unsignedLongValue];}
 return result;
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer model_root golden.hpp");verify(argv[1]);void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 using Decode=std::string(*)(unsigned char*,std::size_t,const std::string&);auto decode=reinterpret_cast<Decode>(dlsym(lib,"_ZN6dInfer13DecryptBufferEPhmRKNSt3__112basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEE"));require(decode,"Missing decoder");
 std::string pattern=(fs::temp_directory_path()/"hp-post-oracle-XXXXXX").string();std::vector<char> temp(pattern.begin(),pattern.end());temp.push_back(0);require(mkdtemp(temp.data()),"Scratch allocation failed");Scratch scratch{temp.data()};std::vector<std::uint64_t> hashes;std::size_t compared=0;
 for(auto& size:hp_post_fixture::sizes){@autoreleasepool{const int w=int(size[0]),h=int(size[1]);id native[2]={nil,nil};
 for(unsigned stage=0;stage<2;++stage){std::string name=std::string("PostProcesser+")+(stage?"OnlyBlending_":"WithoutBlending_")+std::to_string(h)+"x"+std::to_string(w)+".mlmodelc";auto target=scratch.path/name;
  for(const auto* file:{"analytics/coremldata.bin","coremldata.bin","metadata.json","model.mil","weights/weight.bin"}){auto encoded=read(fs::path(argv[2])/name/(std::string(file)+".eng.enc"));auto expected=decode(encoded.data(),encoded.size(),"c$2B!6D?VJp6Hacu");auto local=panostitchkit::decodeDjiDInferModelResource(encoded.data(),encoded.size());require(local.ok()&&expected.size()==local.value().size()&&!memcmp(expected.data(),local.value().data(),expected.size()),"Post resource mismatch");auto path=target/file;fs::create_directories(path.parent_path());std::ofstream f(path,std::ios::binary);f.write(expected.data(),expected.size());require(bool(f),"Model write failed");}
  std::vector<std::string> ins,outs;std::vector<std::vector<int>> ish,osh;std::vector<int> idt,odt;native[stage]=[[NSClassFromString(@"dInferCoreMLExecutor")alloc]init];auto path=target.string();require([native[stage] LoadModel:path ip:1 input_name:ins input_shape:ish input_dtype:idt output_name:outs output_shape:osh output_dtype:odt compiled_file:YES],"Native post model load failed");
 }
 panostitchkit::DjiHighPrecisionPostModels local;auto status=local.initialize(argv[2],w,h,panostitchkit::DjiCoreMlComputeUnits::cpu_and_gpu);if(!status)throw std::runtime_error(status.message);
 for(unsigned trial=0;trial<2;++trial){@autoreleasepool{auto in=hp_post_fixture::input(w,h,trial);
  auto expected=nativePredict(native[0],{{&in.images[0],"image_hr_00",3,h,w},{&in.images[1],"image_hr_01",3,h,w},{&in.flows[0],"flow_lr_00",2,96,768},{&in.flows[1],"flow_lr_01",2,96,768},{&in.masks[0],"mask_lr_00",3,96,768},{&in.masks[1],"mask_lr_01",3,96,768}},{{nullptr,"warped_image_00",3,h,w},{nullptr,"warped_image_01",3,h,w},{nullptr,"warped_mask_00",3,96,768},{nullptr,"warped_mask_01",3,96,768}});
  auto actual=local.warp(in.images,in.flows,in.masks);if(!actual)throw std::runtime_error(actual.status().message);
  const std::vector<float>* values[]={&actual.value().images[0],&actual.value().images[1],&actual.value().masks[0],&actual.value().masks[1]};
  for(unsigned i=0;i<4;++i){require(expected[i].size()==values[i]->size()&&!memcmp(expected[i].data(),values[i]->data(),expected[i].size()*4),"Native/source Warp mismatch");compared+=expected[i].size();hashes.push_back(hp_post_fixture::hash(expected[i]));}
  // Preserve the product's byte quantization boundary before StepB. Its
  // numerical conversion has a separate original ml_fis function oracle.
  auto quantized=hp_post_fixture::quantized(actual.value().images,w,h);
  auto blendExpected=nativePredict(native[1],{{&quantized[0],"warped_image_00",3,h,w},{&quantized[1],"warped_image_01",3,h,w},{&expected[2],"warped_mask_00",3,96,768},{&expected[3],"warped_mask_01",3,96,768}},{{nullptr,"stitched",3,h,w}});
  auto blended=local.blend(quantized,actual.value().masks);if(!blended)throw std::runtime_error(blended.status().message);require(blended.value().size()==blendExpected[0].size()&&!memcmp(blended.value().data(),blendExpected[0].data(),blendExpected[0].size()*4),"Native/source Blend mismatch");compared+=blendExpected[0].size();hashes.push_back(hp_post_fixture::hash(blendExpected[0]));
  std::cerr<<"Post w="<<w<<" trial="<<trial<<" bit_exact=1\n"<<std::flush;
 }}
 for(id model:native)[model release];
 }}
 std::ofstream f(argv[3]);f<<"// 1.2.11 dInfer Warp/Blend, CPUAndGPU, source byte boundary.\n#pragma once\n#include <cstdint>\nnamespace hp_post_fixture {inline constexpr std::uint64_t golden[]={\n";for(auto hash:hashes)f<<"UINT64_C(0x"<<std::hex<<hash<<"),\n";f<<"};}\n";f.close();require(bool(f),"Golden write failed");std::cerr<<"Post native/source float words="<<std::dec<<compared<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
