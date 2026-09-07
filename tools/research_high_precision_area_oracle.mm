// Direct 1.2.11 ml_fis INTER_AREA oracle. No full ImageStitcher initialization.
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include "../tests/high_precision_area_fixture.hpp"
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
 struct Array { int flags; int padding=0; void* mat; std::uint64_t unused=0; };
 struct Size { int width,height; };
 auto down=reinterpret_cast<void(*)(const Array*,const Array*,Size,double,double,int)>(base+0x1f2524);
 std::vector<std::uint64_t> hashes;std::size_t count=0;
 for(auto& shape:hp_area_fixture::shapes)for(bool bgra:{false,true})for(unsigned trial=0;trial<3;++trial){
  auto in=hp_area_fixture::input(shape[0],shape[1],bgra,trial);
  alignas(16) std::array<unsigned char,96> mat{},dst{};ctor(mat.data(),int(in.height),int(in.width),24,in.bytes.data(),in.stride);empty(dst.data());
  Array ia{0x1010000,0,mat.data(),0},oa{0x2010000,0,dst.data(),0};Size size{int(shape[2]),int(shape[3])};down(&ia,&oa,size,0.,0.,3);
  std::uint8_t* pixels;std::size_t* strides;int h,w;std::memcpy(&pixels,dst.data()+16,8);std::memcpy(&strides,dst.data()+72,8);std::memcpy(&h,dst.data()+8,4);std::memcpy(&w,dst.data()+12,4);require(w==size.width&&h==size.height,"Native size mismatch");
  std::vector<std::uint8_t> expected(std::size_t(w)*h*4);for(int y=0;y<h;++y)std::memcpy(expected.data()+y*w*4,pixels+y*strides[0],w*4);dtor(dst.data());dtor(mat.data());
  auto actual=panostitchkit::resizeDjiHighPrecisionArea(in.view(),shape[2],shape[3]);require(actual.ok(),"Source area failed");
  if(actual.value().pixels!=expected){for(std::size_t i=0;i<expected.size();++i)if(actual.value().pixels[i]!=expected[i]){std::cerr<<"w="<<in.width<<" h="<<in.height<<" byte="<<i<<" expected="<<unsigned(expected[i])<<" actual="<<unsigned(actual.value().pixels[i])<<'\n';break;}throw std::runtime_error("Area mismatch");}
  count+=expected.size();hashes.push_back(hp_area_fixture::hash(expected));
 }
 std::ofstream out(argv[3]);out<<"// DJI Studio 1.2.11 build 28782 ml_fis direct INTER_AREA oracle.\n#pragma once\n#include <cstdint>\nnamespace hp_area_fixture {\ninline constexpr std::uint64_t golden[]={\n";
 for(auto h:hashes)out<<"UINT64_C(0x"<<std::hex<<h<<"),\n";out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"HighPrecision area native bytes="<<std::dec<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
