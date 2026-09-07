// Direct 1.2.11 ml_fis ConvertTensorToBuffer oracle. No full ImageStitcher initialization.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "../tests/high_precision_output_fixture.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"Usage: libdInfer ml_fis golden.hpp");
 std::ifstream f(argv[2],std::ios::binary);std::vector<unsigned char>b{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(b.data(),CC_LONG(b.size()),digest);std::ostringstream sha;for(auto c:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
 require(sha.str()=="1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b","Wrong ml_fis version");
 require(dlopen(argv[1],RTLD_NOW|RTLD_LOCAL),"Cannot load dInfer");void* lib=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 auto anchor=dlsym(lib,"ML_ImageStitcherProcessStepA");require(anchor,"Missing StepA");auto base=reinterpret_cast<std::uintptr_t>(anchor)-0x2391c;
 auto convert=reinterpret_cast<bool(*)(void*,float*,std::size_t,void*)>(base+0x224c8);
 std::vector<std::uint64_t> hashes;std::size_t count=0;
 for(auto& shape:hp_output_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto values=hp_output_fixture::input(shape[0]*shape[1],trial);
  require((reinterpret_cast<std::uintptr_t>(values.data())&15)==0,"Oracle input must be aligned");
  alignas(16) std::array<unsigned char,0x100> host{};host[0xa8]=bgra;std::uint64_t channels=3;int type=24;std::memcpy(host.data()+0xb0,&channels,8);std::memcpy(host.data()+0xbc,&type,4);
  std::uintptr_t vtable=base+0x3f9a48;void* backend=&vtable;std::memcpy(host.data()+0xf0,&backend,8);
  std::vector<std::uint8_t> expected(shape[0]*shape[1]*4);require(convert(host.data(),values.data(),shape[0]*shape[1],expected.data()),"Native output conversion failed");
  auto actual=panostitchkit::unpackDjiHighPrecisionTensor(values,shape[0],shape[1],bgra?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8);require(actual.ok(),"Source conversion failed");
  if(actual.value().pixels!=expected){for(std::size_t i=0;i<expected.size();++i)if(expected[i]!=actual.value().pixels[i]){std::cerr<<"w="<<shape[0]<<" trial="<<trial<<" byte="<<i<<" expected="<<unsigned(expected[i])<<" actual="<<unsigned(actual.value().pixels[i])<<'\n';break;}throw std::runtime_error("Output mismatch");}
  count+=expected.size();hashes.push_back(hp_output_fixture::hash(expected));
 }
 std::ofstream out(argv[3]);out<<"// DJI Studio 1.2.11 build 28782 ml_fis direct ConvertTensorToBuffer oracle.\n#pragma once\n#include <cstdint>\nnamespace hp_output_fixture {\ninline constexpr std::uint64_t golden[]={\n";
 for(auto h:hashes)out<<"UINT64_C(0x"<<std::hex<<h<<"),\n";out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"HighPrecision unpack native bytes="<<std::dec<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
