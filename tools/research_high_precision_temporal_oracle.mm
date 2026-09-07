// Direct 1.2.11 ml_fis ExecInfer state (inference callbacks substituted) oracle. No full ImageStitcher initialization.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "../tests/high_precision_temporal_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
struct Tensor { std::array<unsigned char,0x58> pad{}; float* data=nullptr; };
struct Infer { void** table; unsigned char pad[24]{}; void** begin; void** end; Tensor tensors[4]; const char** names; unsigned count; };
void invoke(Infer*) {}
Tensor* lookup(Infer* self,const char* name){for(unsigned i=0;i<self->count;++i)if(std::strcmp(name,self->names[i])==0)return &self->tensors[i];throw std::runtime_error("Unknown tensor lookup");}
panostitchkit::DjiHighPrecisionFlowInputs* observed;
const panostitchkit::DjiHighPrecisionFlowInputs* reference;
std::vector<std::uint64_t> snapshots;
void flowInvoke(Infer*) {
 auto same=[](const std::vector<float>& a,const std::vector<float>& b){require(a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size()*4)==0,"Native NNFlow input state differs");};
 for(unsigned f=0;f<4;++f)for(unsigned t=0;t<3;++t)same(observed->features[f][t],reference->features[f][t]);
 for(unsigned i=0;i<2;++i){same(observed->previous_flow[i],reference->previous_flow[i]);same(observed->iteration_context[i],reference->iteration_context[i]);}
 require(std::memcmp(&observed->is_first_frame,&reference->is_first_frame,4)==0,"Native first-frame flag differs");
 snapshots.push_back(hp_temporal_fixture::hash(*observed));
}

int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer ml_fis golden.hpp");
 std::ifstream f(argv[2],std::ios::binary);std::vector<unsigned char>b{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(b.data(),CC_LONG(b.size()),digest);std::ostringstream sha;for(auto c:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
 require(sha.str()=="1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b","Wrong ml_fis version");
 require(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"Cannot load dInfer");void* lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"ML_ImageStitcherProcessStepA");require(anchor,"Missing StepA");auto base=reinterpret_cast<std::uintptr_t>(anchor)-0x2391c;
 using namespace panostitchkit;
 auto exec=reinterpret_cast<bool(*)(void*,bool,float**,float**)>(base+0x21dd8);
 void* backboneTable[5]={nullptr,nullptr,reinterpret_cast<void*>(&invoke),nullptr,reinterpret_cast<void*>(&lookup)};
 void* flowTable[5]={nullptr,nullptr,reinterpret_cast<void*>(&flowInvoke),nullptr,reinterpret_cast<void*>(&lookup)};
 const char* featureNames[]={"features_s16_00","features_s16_01","features_s8_00","features_s8_01"};const char* flowNames[]={"flow_00","flow_01"};
 void* outputs[4]{};Infer backbone{},flow{};backbone.table=backboneTable;backbone.begin=outputs;backbone.end=outputs+4;backbone.names=featureNames;backbone.count=4;flow.table=flowTable;flow.begin=outputs;flow.end=outputs+2;flow.names=flowNames;flow.count=2;
 alignas(16) std::array<unsigned char,0x400> host{};
 auto put=[&](std::size_t off,auto value){std::memcpy(host.data()+off,&value,sizeof(value));};
 put(0x108,&backbone);put(0x110,&flow);put(0x2f0,std::size_t(3));
 DjiHighPrecisionFlowInputs native;auto initial=hp_temporal_fixture::features(19);
 std::array<std::vector<float*>,4> pointers;
 unsigned offsets[]={0x178,0x198,0x1b8,0x1d8};
 for(unsigned f=0;f<4;++f){for(auto& slot:native.features[f]){slot=initial[f];pointers[f].push_back(slot.data());}put(offsets[f],pointers[f].data());put(offsets[f]+8,pointers[f].data()+3);put(offsets[f]+16,pointers[f].data()+3);put(offsets[f]+24,initial[f].size()*4);}
 native.previous_flow=hp_temporal_fixture::flows(19);native.iteration_context[0].resize(64*6*48);native.iteration_context[1].resize(64*12*96);
 for(unsigned i=0;i<2;++i){put(0x1f8+8*i,native.previous_flow[i].data());put(0x250+8*i,native.previous_flow[i].size()*4);put(0x208+8*i,native.iteration_context[i].data());}
 put(0x260,native.iteration_context[0].size()*4);put(0x288,native.iteration_context[1].size()*4);put(0x218,&native.is_first_frame);
 std::array<std::vector<float>,4> images;for(unsigned i=0;i<4;++i)images[i]=hp_temporal_fixture::data(3*96*768,70+i);
 put(0x128,images[0].data());put(0x130,images[1].data());put(0x138,images[2].data());put(0x140,images[3].data());put(0x240,images[0].size()*4);put(0x248,images[1].size()*4);
 DjiHighPrecisionFlowInputs previous;DjiHighPrecisionFlows previousFlow;observed=&native;
 std::size_t count=0;
 for(unsigned frame=0;frame<6;++frame){bool first=frame==0||frame==4;auto current=hp_temporal_fixture::features(frame);auto outputFlow=hp_temporal_fixture::flows(frame);
  auto local=prepareDjiHighPrecisionFlowInputs(current,first?nullptr:&previous,first?nullptr:&previousFlow);require(local.ok(),"Source history preparation failed");reference=&local.value();
  for(auto& context:native.iteration_context)std::fill(context.begin(),context.end(),17.f);
  for(unsigned i=0;i<4;++i)backbone.tensors[i].data=current[i].data();for(unsigned i=0;i<2;++i)flow.tensors[i].data=outputFlow[i].data();
  float* out0=nullptr;float* out1=nullptr;require(exec(host.data(),first,&out0,&out1),"Native ExecInfer failed");require(out0==outputFlow[0].data()&&out1==outputFlow[1].data(),"Output getter mismatch");
  for(unsigned i=0;i<2;++i){require(std::memcmp(native.previous_flow[i].data(),outputFlow[i].data(),outputFlow[i].size()*4)==0,"Native flow commit mismatch");require(std::memcmp(images[i].data(),images[i+2].data(),images[i].size()*4)==0,"Native current image copy mismatch");}
  count+=3*(2*2*192*6*48+2*2*192*12*96)+2*2*96*768+64*6*48+64*12*96+1;
  previous=std::move(local).value();previousFlow=outputFlow;
 }
 auto& hashes=snapshots;
 std::ofstream out(argv[3]);out<<"// DJI Studio 1.2.11 build 28782 ml_fis direct ExecInfer state (inference callbacks substituted) oracle.\n#pragma once\n#include <cstdint>\nnamespace hp_temporal_fixture {\ninline constexpr std::uint64_t golden[]={\n";
 for(auto h:hashes)out<<"UINT64_C(0x"<<std::hex<<h<<"),\n";out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"HighPrecision native temporal state words="<<std::dec<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
