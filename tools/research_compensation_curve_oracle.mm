#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_curve_fixture.hpp"
namespace {void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}}

@interface CompensationCurveBuffer : NSObject
@property(nonatomic,assign) void* storage;
- (void*)contents;
@end
@implementation CompensationCurveBuffer
- (void*)contents {return self.storage;}
@end
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==3,"DualStitcher output.hpp required");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 require(sha.str()=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Reference fingerprint mismatch");
 void* library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());
 void* anchor=dlsym(library,"_ZN17stitching_modules11Compensator11filterCurveEPU19objcproto9MTLBuffer11objc_objectS2_f");Dl_info info{};
 require(anchor&&dladdr(anchor,&info)&&reinterpret_cast<std::uintptr_t>(anchor)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2fe80,"Native anchor changed");

 auto run=reinterpret_cast<void(*)(void*,void*,void*,float)>(anchor);
 std::ostringstream golden;golden<<"// Native 1.2.11 Compensator::filterCurve.\n#pragma once\n#include <cstdint>\nnamespace compensation_curve_fixture {\ninline constexpr std::uint64_t hashes[8][6]={\n";std::size_t count=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<6;++trial){
  auto expected=compensation_curve_fixture::input(shape,trial),actual=expected;int w=int(compensation_curve_fixture::widths[shape]);float alpha=compensation_curve_fixture::alphas[trial];
  alignas(16) std::array<unsigned char,0x200> host{};std::memcpy(host.data()+0x1cc,&w,4);
  for(unsigned eye=0;eye<2;++eye){auto a=[[[CompensationCurveBuffer alloc]init]autorelease],b=[[[CompensationCurveBuffer alloc]init]autorelease];a.storage=expected.gray[eye].data();b.storage=expected.reversed_gray[eye].data();run(host.data(),a,b,alpha);}
  require(panostitchkit::filterDjiCompensationGrayCurves(actual,alpha).ok(),"Local filter failed");
  for(unsigned eye=0;eye<2;++eye)require(!std::memcmp(expected.gray[eye].data(),actual.gray[eye].data(),w*4)&&!std::memcmp(expected.reversed_gray[eye].data(),actual.reversed_gray[eye].data(),w*4),"Native curve bits differ");
  count+=w*4;golden<<"UINT64_C(0x"<<std::hex<<compensation_histogram_fixture::summaryHash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"curve_float_values="<<count<<" bit_mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
