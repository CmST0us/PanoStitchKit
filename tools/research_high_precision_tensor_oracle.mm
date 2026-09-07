// Direct 1.2.11 ml_fis ConvertMatToTensor oracle. No full ImageStitcher initialization.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "../tests/high_precision_tensor_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer ml_fis golden.hpp");
 std::ifstream f(argv[2],std::ios::binary);std::vector<unsigned char>b{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(b.data(),CC_LONG(b.size()),digest);std::ostringstream sha;for(auto c:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
 require(sha.str()=="1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b","Wrong ml_fis version");
 require(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"Cannot load dInfer");void* lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"ML_ImageStitcherProcessStepA");require(anchor,"Missing StepA");auto base=reinterpret_cast<std::uintptr_t>(anchor)-0x2391c;
 auto ctor=reinterpret_cast<void(*)(void*,int,int,int,void*,std::size_t)>(base+0xfbad4);
 auto dtor=reinterpret_cast<void(*)(void*)>(base+0xf9530);
 auto convert=reinterpret_cast<bool(*)(void*,const void*,float*,bool)>(base+0x21804);
 std::vector<std::uint64_t> hashes;std::size_t count=0;
 for(auto& shape:hp_tensor_fixture::shapes)for(bool bgra:{false,true})for(bool alpha:{false,true}){
  auto in=hp_tensor_fixture::input(shape[0],shape[1],bgra);
  alignas(16) std::array<unsigned char,0x100> host{};host[0xa8]=bgra;std::uint64_t channels=3;int type=24;std::memcpy(host.data()+0xb0,&channels,8);std::memcpy(host.data()+0xb8,&type,4);
  alignas(16) std::array<unsigned char,96> mat{};ctor(mat.data(),int(in.height),int(in.width),24,in.bytes.data(),in.stride);
  std::vector<float> expected(in.width*in.height*3);bool ok=convert(host.data(),mat.data(),expected.data(),alpha);dtor(mat.data());require(ok,"Native conversion failed");
  auto actual=panostitchkit::packDjiHighPrecisionTensor(in.view(),alpha);require(actual.ok(),"Source conversion failed");
  if(memcmp(actual.value().data(),expected.data(),expected.size()*4)){for(std::size_t i=0;i<expected.size();++i)if(memcmp(&expected[i],&actual.value()[i],4)){std::cerr<<"w="<<in.width<<" h="<<in.height<<" bgra="<<bgra<<" alpha="<<alpha<<" index="<<i<<" expected="<<std::hexfloat<<expected[i]<<" actual="<<actual.value()[i]<<'\n';break;}throw std::runtime_error("Tensor mismatch");}
  count+=expected.size();hashes.push_back(hp_tensor_fixture::hash(expected));
 }
 std::ofstream out(argv[3]);out<<"// DJI Studio 1.2.11 build 28782 ml_fis direct ConvertMatToTensor oracle.\n#pragma once\n#include <cstdint>\nnamespace hp_tensor_fixture {\ninline constexpr std::uint64_t golden[]={\n";
 for(auto h:hashes)out<<"UINT64_C(0x"<<std::hex<<h<<"),\n";out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"HighPrecision pack native float words="<<std::dec<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
