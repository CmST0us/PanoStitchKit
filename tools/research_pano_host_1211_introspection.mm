// Research-only native host ABI inventory. Does not instantiate renderers.
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>
int main(int argc,char**argv) { @autoreleasepool {
 if(argc!=2)return 2;
 std::ifstream input(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(input),{}};
 unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);
 std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
 if(sha.str()!="c3a24aa35487aba875e55a1d6a2dece27ee5b537d64f709c0e38ec6880f4708f")return 3;
 for(const auto* f:{"/System/Library/Frameworks/GLKit.framework/GLKit","/System/Library/Frameworks/Accelerate.framework/Accelerate","/System/Library/Frameworks/AppKit.framework/AppKit"})dlopen(f,RTLD_NOW|RTLD_GLOBAL);
 if(!dlopen(argv[1],RTLD_NOW|RTLD_LOCAL)){std::cerr<<dlerror()<<'\n';return 4;}
 for(const auto* name:{"PanoRendererImpl","PanoPipeline","PanoRectPass","VideoMetadataInformationExtractor","FisheyeToCylinderEisPipeline","FisheyeToPlaneCpuEisPipeline","CylinderToPlanePipeline","EisWrapper"}) {
  Class cls=objc_getClass(name);if(!cls)continue;
  std::cout<<"CLASS "<<name<<" instance_size="<<class_getInstanceSize(cls)<<'\n';
  unsigned count=0;Ivar* ivars=class_copyIvarList(cls,&count);
  for(unsigned i=0;i<count;++i)std::cout<<"IVAR "<<ivar_getName(ivars[i])<<" offset="<<ivar_getOffset(ivars[i])<<" type="<<ivar_getTypeEncoding(ivars[i])<<'\n';free(ivars);
  for(Class c:{cls,object_getClass(cls)}){
   Method* methods=class_copyMethodList(c,&count);
   for(unsigned i=0;i<count;++i){
    auto imp=method_getImplementation(methods[i]);Dl_info info{};
    std::cout<<"METHOD "<<(c==cls?"-":"+")<<sel_getName(method_getName(methods[i]))<<" type="<<method_getTypeEncoding(methods[i]);
    if(dladdr(reinterpret_cast<void*>(imp),&info)&&info.dli_fbase)
     std::cout<<" image_offset=0x"<<std::hex<<(reinterpret_cast<std::uintptr_t>(imp)-reinterpret_cast<std::uintptr_t>(info.dli_fbase))<<std::dec;
    std::cout<<'\n';
   }free(methods);
  }
 }
 return 0;
}}
