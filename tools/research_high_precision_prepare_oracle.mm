// Direct 1.2.11 ml_fis PreProcess oracle. No full ImageStitcher initialization.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "../tests/high_precision_prepare_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer ml_fis golden.hpp");
 std::ifstream f(argv[2],std::ios::binary);std::vector<unsigned char>b{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(b.data(),CC_LONG(b.size()),digest);std::ostringstream sha;for(auto c:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
 require(sha.str()=="1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b","Wrong ml_fis version");
 require(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"Cannot load dInfer");void* lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"ML_ImageStitcherProcessStepA");require(anchor,"Missing StepA");auto base=reinterpret_cast<std::uintptr_t>(anchor)-0x2391c;
 auto ctor=reinterpret_cast<void(*)(void*,int,int,int,void*,std::size_t)>(base+0xfbad4);
 auto dtor=reinterpret_cast<void(*)(void*)>(base+0xf9530);
 auto empty=reinterpret_cast<void(*)(void*)>(base+0xfa7c8);
 auto prepare=reinterpret_cast<bool(*)(void*,const void*,const void*)>(base+0x21b78);
 std::vector<std::uint64_t> hashes;std::size_t count=0;
 for(auto& shape:hp_prepare_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto a=hp_area_fixture::input(shape[0],shape[1],bgra,trial),b=hp_area_fixture::input(shape[0],shape[1],bgra,(trial+1)%3);
  alignas(16) std::array<unsigned char,0x400> host{};
  auto put=[&](std::size_t off,auto value){std::memcpy(host.data()+off,&value,sizeof(value));};
  put(0xa8,bgra);put(0xb0,std::uint64_t(3));put(0xb8,24);put(0xc4,768);put(0xc8,96);
  std::array<std::vector<float>,4> expected;for(auto& v:expected)v.resize(3*768*96);
  put(0x128,expected[0].data());put(0x130,expected[1].data());put(0x148,expected[2].data());put(0x150,expected[3].data());
  alignas(16) std::array<unsigned char,96> matA{},matB{};
  ctor(matA.data(),int(a.height),int(a.width),24,a.bytes.data(),a.stride);ctor(matB.data(),int(b.height),int(b.width),24,b.bytes.data(),b.stride);
  empty(host.data()+0x2f8);empty(host.data()+0x358);
  bool ok=prepare(host.data(),matA.data(),matB.data());dtor(host.data()+0x358);dtor(host.data()+0x2f8);dtor(matB.data());dtor(matA.data());require(ok,"Native PreProcess failed");
  auto localA=panostitchkit::prepareDjiHighPrecisionImage(a.view()),localB=panostitchkit::prepareDjiHighPrecisionImage(b.view());require(localA.ok()&&localB.ok(),"Source PreProcess failed");
  const std::vector<float>* actual[]={&localA.value().color,&localB.value().color,&localA.value().mask,&localB.value().mask};
  for(unsigned i=0;i<4;++i){if(expected[i].size()!=actual[i]->size()||std::memcmp(expected[i].data(),actual[i]->data(),expected[i].size()*4))throw std::runtime_error("Combined PreProcess tensor mismatch");count+=expected[i].size();hashes.push_back(hp_tensor_fixture::hash(expected[i]));}
 }
 std::ofstream out(argv[3]);out<<"// DJI Studio 1.2.11 build 28782 ml_fis direct PreProcess oracle.\n#pragma once\n#include <cstdint>\nnamespace hp_prepare_fixture {\ninline constexpr std::uint64_t golden[]={\n";
 for(auto h:hashes)out<<"UINT64_C(0x"<<std::hex<<h<<"),\n";out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"HighPrecision PreProcess native float words="<<std::dec<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
