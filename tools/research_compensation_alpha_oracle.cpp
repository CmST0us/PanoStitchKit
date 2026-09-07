// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_alpha_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}
int main(int argc,char**argv)try{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");
 auto native=reinterpret_cast<std::vector<float>(*)(float,float,float,int,float)>(reinterpret_cast<std::uintptr_t>(info.dli_fbase)+0x2fb88);
 std::ostringstream golden;golden<<"// DJI Studio 1.2.11 init_alpha_vector native float bits.\n#pragma once\n#include <cstdint>\nnamespace compensation_alpha_fixture {\ninline constexpr std::uint64_t hashes[9][8]={\n";
 std::size_t compared=0;
 for(unsigned shape=0;shape<9;++shape){golden<<"{";for(unsigned trial=0;trial<8;++trial){
  auto o=compensation_alpha_fixture::options(shape,trial);auto expected=native(o.shape,o.exponent_start,o.exponent_end,int(o.height),o.extent_scale);auto actual=panostitchkit::createDjiCompensationAlpha(o);
  require(actual.ok(),"Local alpha failed");require(actual.value().size()==expected.size(),"Alpha length mismatch");
  if(std::memcmp(expected.data(),actual.value().data(),expected.size()*4)){for(unsigned i=0;i<expected.size();++i)if(std::memcmp(&expected[i],&actual.value()[i],4)){std::cerr<<"shape="<<shape<<" trial="<<trial<<" index="<<i<<" native="<<std::hexfloat<<expected[i]<<" local="<<actual.value()[i]<<'\n';break;}return 1;}
  compared+=expected.size();golden<<"UINT64_C(0x"<<std::hex<<compensation_alpha_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";
 std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"alpha_float_values="<<compared<<" bit_mismatches=0\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
