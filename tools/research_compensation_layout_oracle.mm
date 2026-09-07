// Research only: run the original 1.2.11 initMask on explicit fixture fields.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <map>
#include <new>
// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_alpha_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}

namespace {
struct NativeMaskFixture {
 alignas(16) std::array<unsigned char,0x6800> host{};
 alignas(16) std::array<unsigned char,0x100> context{};
 using Map=std::map<std::string,void*>;
 Map* public_buffers;
 NativeMaskFixture(const panostitchkit::DjiCompensationAlphaOptions&o,id<MTLDevice> device){
  public_buffers=new(host.data()+0x6788)Map;
  std::memcpy(context.data(),&device,8);void* ptr=context.data();std::memcpy(host.data()+0x1e8,&ptr,8);
  int h=int(o.height);std::memcpy(host.data()+0x1d4,&h,4);std::memcpy(host.data()+0x1dc,&h,4);std::memcpy(host.data()+4,&o.extent_scale,4);
 }
 std::vector<float> read(std::size_t offset,std::size_t length){id<MTLBuffer> buffer;std::memcpy(&buffer,host.data()+offset,8);if(!length){require(!buffer||buffer.length==0,"Native empty buffer differs");return {};}require(buffer&&buffer.length==length*4,"Native buffer length differs");const auto*p=(const float*)buffer.contents;return {p,p+length};}
 ~NativeMaskFixture(){for(auto& entry:*public_buffers)[(id)entry.second release];public_buffers->~Map();for(auto offset:{0x66c8,0x66d0,0x66d8,0x66e0,0x66e8,0x6708}){id buffer;std::memcpy(&buffer,host.data()+offset,8);[buffer release];}}
};
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");

 auto native=reinterpret_cast<void(*)(void*,float,float,float)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x2f754);
 auto device=[MTLCreateSystemDefaultDevice()autorelease];require(device,"Metal unavailable");
 std::ostringstream golden;golden<<"// Native 1.2.11 initMask render-height buffers.\n#pragma once\n#include <cstdint>\nnamespace compensation_alpha_fixture {\ninline constexpr std::uint64_t layoutHashes[9][4][6]={\n";
 std::size_t compared=0;
 for(unsigned shape=0;shape<9;++shape){golden<<"{";for(unsigned trial=0;trial<4;++trial){golden<<"{";
  auto o=compensation_alpha_fixture::layoutOptions(shape,trial);auto actual=panostitchkit::createDjiCompensationAlphaLayout(o);require(actual.ok(),"Local layout failed");
  NativeMaskFixture fixture(o,device);native(fixture.host.data(),o.shape,o.exponent_start,o.exponent_end);
  const std::vector<float>* arrays[]={&actual.value().main[0],&actual.value().main[1],&actual.value().caps[0],&actual.value().caps[1],&actual.value().secondary[0],&actual.value().secondary[1]};
  const unsigned offsets[]={0x66c8,0x66d0,0x66e8,0x6708,0x66d8,0x66e0};
  for(unsigned i=0;i<6;++i){auto expected=fixture.read(offsets[i],arrays[i]->size());if(expected.size()&&std::memcmp(expected.data(),arrays[i]->data(),expected.size()*4)){std::cerr<<"shape="<<shape<<" trial="<<trial<<" buffer="<<i<<'\n';throw std::runtime_error("Native layout float bits differ");}compared+=expected.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_alpha_fixture::hash(expected)<<"),";}
  golden<<"},";
 }golden<<"},\n";}golden<<"};\n}\n";
 std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"layout_float_values="<<compared<<" bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
