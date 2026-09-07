#import <Foundation/Foundation.h>
#include <array>
// Research-only call to the pinned native 1.2.11 init_alpha_vector routine.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/compensation_blocks_fixture.hpp"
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


 auto run=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules11Compensator15updateIdxEndBufEv"));require(run&&reinterpret_cast<std::uintptr_t>(run)-reinterpret_cast<std::uintptr_t>(info.dli_fbase)==0x2ff74,"Native block routine changed");
 std::ostringstream golden;golden<<"// Native 1.2.11 updateIdxEndBuf.\n#pragma once\n#include <cstdint>\nnamespace compensation_blocks_fixture {\ninline constexpr std::uint64_t hashes[8][6]={\n";std::size_t count=0;
 for(unsigned shape=0;shape<8;++shape){golden<<"{";for(unsigned trial=0;trial<6;++trial){
  int w=compensation_blocks_fixture::widths[shape],bw=compensation_blocks_fixture::blockWidths[shape],n=compensation_blocks_fixture::counts[shape];auto initial=compensation_blocks_fixture::centers(shape),peaks=compensation_blocks_fixture::peaks(shape,trial);
  panostitchkit::DjiCompensationBlocks expected;expected.ends.resize(n,-999);expected.centers=initial;expected.column_blocks.resize(w,-999);
  alignas(16) std::array<unsigned char,0x600> host{};auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto vec=[&](std::size_t offset,std::vector<std::int32_t>&v){auto start=v.data();auto end=start?start+v.size():start;put(offset,start);put(offset+8,end);put(offset+16,end);};
  put(0x1cc,w);put(0x1c8,n);put(0x1e0,bw);vec(0x348,expected.ends);vec(0x360,expected.centers);vec(0x378,peaks);
  using Vector=std::vector<std::int32_t>;auto groups=new(host.data()+0x460)Vector;
  auto buffer=[[[CompensationCurveBuffer alloc]init]autorelease];buffer.storage=expected.column_blocks.data();put(0x5c8,buffer);
  run(host.data());expected.peak_groups=*groups;groups->~Vector();
  auto actual=panostitchkit::adjustDjiCompensationBlocks(w,bw,initial,peaks);require(actual.ok(),"Local block adjustment failed");
  require(expected.ends==actual.value().ends&&expected.centers==actual.value().centers&&expected.peak_groups==actual.value().peak_groups&&expected.column_blocks==actual.value().column_blocks,"Native block output differs");
  count+=n*3+w;golden<<"UINT64_C(0x"<<std::hex<<compensation_blocks_fixture::hash(expected)<<"),";
 }golden<<"},\n";}golden<<"};\n}\n";std::ofstream out(argv[2]);out<<golden.str();out.close();require(bool(out),"Golden write failed");std::cout<<"block_integer_values="<<count<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
