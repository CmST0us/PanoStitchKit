// Original 1.2.11 non-Sep Stitcher initialization and compensated HP selector.
// Research only, excluded SDK; explicit 10.1.0 BGRA setup.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include "panostitchkit/edge_compensation.hpp"
#include "panostitchkit/high_precision_pipeline.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include "../tests/high_precision_area_fixture.hpp"
namespace fs = std::filesystem;
void require(bool b, const char* message) { if (!b) throw std::runtime_error(message); }
void verify(const char* path, const char* expected) {
    std::ifstream f(path, std::ios::binary); require(bool(f), "Cannot read library");
    std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(f), {}};
    unsigned char digest[32]; CC_SHA256(bytes.data(), CC_LONG(bytes.size()), digest);
    std::ostringstream hash; for (auto b : digest) hash << std::hex << std::setw(2) << std::setfill('0') << unsigned(b);
    require(hash.str() == expected, "Wrong library version");
}
struct Param { std::int32_t type = 2, reserved = 0; std::uint64_t width = 3840, height = 1920, stride = 15360; };
struct Config { const char* cfg; const char* model; const char* log; };
struct NativeSize { std::uint64_t width = 0, height = 0; };
std::uint64_t hash(const std::vector<std::uint8_t>& v) {
    std::uint64_t h = 14695981039346656037ULL;
    for (auto b : v) h = (h ^ b) * 1099511628211ULL;
    return h;
}
struct Setup {
 id device,queue;std::uint64_t format;std::int64_t method;
 id mask0,mask1,model,cfg,log;std::int32_t h,w,singleSize,doubleSize,h2,w2;
 float top,bottom;std::int32_t field68,pad;id product;
 bool field78,field79,field7a,allow;std::int32_t backend;
};
static_assert(sizeof(Setup)==128);
@interface NSObject(HpProductOracle)
- (id)initWithStitcherInfo:(void*)setup;
- (unsigned long long)getStitchStatus;
- (int)highPrecisionStitchSeams:(id)a seam1:(id)b isCompensate:(BOOL)enabled useLSC:(BOOL)lsc outTex:(id*)texture;
- (id)getCpstFactorsResult;
@end
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc>=6&&argc<=9,"Usage: DualStitcher dInfer ml_fis Resources golden.hpp [capture-directory [input-directory [source-model-root]]]");
 unsigned width=3840;
 if(argc>=8){
  const auto bytes=fs::file_size(fs::path(argv[7])/"0-eye0.bgra");width=0;
  for(unsigned candidate:{3840U,6000U,7680U})if(bytes==std::size_t(candidate)*(candidate/10)*4)width=candidate;
  require(width!=0,"Unsupported real input strip dimensions");
 }
 const unsigned height=width/10;
 std::cerr<<"Native HP input width="<<width<<" height="<<height<<'\n';
 if(argc>=8)for(unsigned frame=0;frame<2;++frame)for(unsigned eye=0;eye<2;++eye)
  require(fs::file_size(fs::path(argv[7])/(std::to_string(frame)+"-eye"+std::to_string(eye)+".bgra"))==width*height*4U,"Real input preflight size mismatch");
 if(argc>=7)fs::create_directories(argv[6]);
 auto capture=[&](unsigned frame,const std::string& name,const void* data,std::size_t size){if(argc<7)return;std::ofstream f(fs::path(argv[6])/(std::to_string(frame)+"-"+name),std::ios::binary);f.write(static_cast<const char*>(data),size);require(bool(f),"Capture write failed");};
 verify(argv[1],"b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037");
 verify(argv[2],"41803ee482109bd3c11f4aabc31ce939607a9edf66cc50387331885d455381d3");
 verify(argv[3],"1c45dfa2c0f6a1edfa416ceaf96ae2ea346577a4bd62466e35e8cd946f9a8d6b");
 require(dlopen(argv[2],RTLD_NOW|RTLD_LOCAL),"Cannot load dInfer");require(dlopen(argv[3],RTLD_NOW|RTLD_LOCAL),"Cannot load ml_fis");
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error(dlerror());
 std::string pattern=(fs::temp_directory_path()/"hp-product-native-XXXXXX").string();std::vector<char> temp(pattern.begin(),pattern.end());temp.push_back(0);require(mkdtemp(temp.data()),"Scratch failed");
 struct Scratch{fs::path p;~Scratch(){std::error_code e;fs::remove_all(p,e);}}scratch{temp.data()};
 fs::copy(fs::path(argv[4])/"cfg",scratch.p/"cfg",fs::copy_options::recursive);fs::copy(fs::path(argv[4])/"model",scratch.p/"model",fs::copy_options::recursive);fs::create_directories(scratch.p/"log");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];auto queue=[[device newCommandQueue]autorelease];require(device&&queue,"Metal unavailable");
 Setup setup{};setup.device=device;setup.queue=queue;setup.format=MTLPixelFormatBGRA8Unorm;setup.method=3;
 setup.model=@((scratch.p/"model").c_str());setup.cfg=@((scratch.p/"cfg").c_str());setup.log=@((scratch.p/"log").c_str());setup.h=setup.h2=height;setup.w=setup.w2=width;setup.singleSize=(width/2);setup.doubleSize=width;setup.top=setup.bottom=1;setup.product=@"10.1.0";
 Class cls=NSClassFromString(@"Stitcher");require(cls,"Missing Stitcher");
 std::cerr<<"Original non-Sep 10.1.0 product initialization starting\n"<<std::flush;
 id stitcher=[[cls alloc]initWithStitcherInfo:&setup];require(stitcher,"Product Init failed");
 auto state=[stitcher getStitchStatus];std::cerr<<"Product status=0x"<<std::hex<<state<<std::dec<<'\n'<<std::flush;require((state&0x100)&&!(state&0x200),"HP product initialization status failed");
 auto raw=reinterpret_cast<unsigned char*>(stitcher);int roi;std::memcpy(&roi,raw+0x2dc,4);std::cerr<<"Product compensation ROI="<<roi<<'\n';
 panostitchkit::DjiAiCompensationAnalyzer source;
 require(bool(source.initialize(width,height,0)),"Source analyzer init failed");
 require(source.roiHeight()==unsigned(roi),"Product/source ROI mismatch");
 panostitchkit::DjiHighPrecisionPipeline sourcePipeline;
 panostitchkit::DjiAiCompensationAnalyzer sourcePipelineAnalyzer;
 if (argc == 9) {
  panostitchkit::DjiHighPrecisionPipelineOptions options;
  options.model_root=argv[8];options.width=width;options.height=height;
  std::cerr<<"Source HP pipeline initialization starting\n"<<std::flush;
  auto status=sourcePipeline.initialize(options);if(!status)throw std::runtime_error(status.message);
  require(bool(sourcePipelineAnalyzer.initialize(width,height,0)),"Source pipeline analyzer failed");
 }
 std::size_t sourceImageBytes=0,sourcePipelineCpstWords=0;
 std::vector<std::uint64_t> cpstHashes;std::size_t cpstWords=0;
 auto readTexture=[&](id<MTLTexture> texture){
  require(texture&&texture.width==width&&texture.height==height&&texture.pixelFormat==MTLPixelFormatBGRA8Unorm,"Warp texture contract changed");
  auto image=panostitchkit::Image::allocate(width,height,panostitchkit::PixelFormat::bgra8);require(image.ok(),"Image allocation failed");
  auto buffer=[[device newBufferWithLength:image.value().pixels.size() options:MTLResourceStorageModeShared]autorelease];auto command=[queue commandBuffer];auto blit=[command blitCommandEncoder];[blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(width,height,1) toBuffer:buffer destinationOffset:0 destinationBytesPerRow:(width*4) destinationBytesPerImage:width*height*4];[blit endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Warp readback failed");std::memcpy(image.value().pixels.data(),buffer.contents,buffer.length);return std::move(image).value();
 };
 std::ofstream golden(argv[5]);golden<<"#pragma once\n#include <cstdint>\nnamespace hp_product_fixture {inline constexpr std::uint64_t hashes[]={\n";
 for(unsigned frame=0;frame<2;++frame){@autoreleasepool{
  std::array<panostitchkit::Image,2> sourceInputs;
  id<MTLTexture> inputs[2];for(unsigned eye=0;eye<2;++eye){auto fixture=hp_area_fixture::input(width,height,true,frame+eye);
  if(argc>=8){
   std::ifstream file(fs::path(argv[7])/(std::to_string(frame)+"-eye"+std::to_string(eye)+".bgra"),std::ios::binary);
   std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(file),{}};
   require(bytes.size()==width*height*4U,"Real input file size mismatch");fixture.stride=width*4U;fixture.bytes=std::move(bytes);
   auto allocated=panostitchkit::Image::allocate(width,height,panostitchkit::PixelFormat::bgra8);require(allocated.ok(),"Source input allocation failed");
   sourceInputs[eye]=std::move(allocated).value();sourceInputs[eye].pixels=fixture.bytes;
  }
  auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:width height:height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;inputs[eye]=[[device newTextureWithDescriptor:desc]autorelease];[inputs[eye]replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 withBytes:fixture.bytes.data() bytesPerRow:fixture.stride];}
  id output=nil;int code=[stitcher highPrecisionStitchSeams:inputs[0] seam1:inputs[1] isCompensate:YES useLSC:NO outTex:&output];require(code==0&&output,"Product frame failed");
  id<MTLTexture> texture=output;require(texture.width==width&&texture.height==height,"Product image geometry changed");
  auto buffer=[[device newBufferWithLength:width*height*4 options:MTLResourceStorageModeShared]autorelease];auto command=[queue commandBuffer];auto blit=[command blitCommandEncoder];[blit copyFromTexture:texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(width,height,1) toBuffer:buffer destinationOffset:0 destinationBytesPerRow:(width*4) destinationBytesPerImage:width*height*4];[blit endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Readback failed");
  std::vector<std::uint8_t> bytes(buffer.length);std::memcpy(bytes.data(),buffer.contents,bytes.size());auto imageHash=hash(bytes);golden<<"UINT64_C(0x"<<std::hex<<imageHash<<"),\n";
  capture(frame,"seam.bgra",bytes.data(),bytes.size());
  NSDictionary* cpst=[stitcher getCpstFactorsResult];
  std::int32_t extents[]={[cpst[@"ext_alpha_h"] intValue],[cpst[@"edge_ext_alpha_h"] intValue]};capture(frame,"extents.i32",extents,sizeof(extents));std::cerr<<"Product frame="<<frame<<" image="<<std::hex<<imageHash<<std::dec<<" ext="<<[cpst[@"ext_alpha_h"] intValue]<<" edge_ext="<<[cpst[@"edge_ext_alpha_h"] intValue]<<" keys="<<cpst.count<<'\n'<<std::flush;
  id<MTLTexture> warp0=nil,warp1=nil;std::memcpy(&warp0,raw+0x188,8);std::memcpy(&warp1,raw+0x190,8);
  auto a=readTexture(warp0),b=readTexture(warp1);
  auto analyzed=source.processForRender(a.view(),b.view(),false);if(!analyzed)throw std::runtime_error(analyzed.status().message);
  const auto& c=analyzed.value().cylinder_cpst;
  require(c.ext_alpha_h==[cpst[@"ext_alpha_h"] intValue]&&c.edge_ext_alpha_h==[cpst[@"edge_ext_alpha_h"] intValue],"Product CPST extent mismatch");
  const char* keys[]={"y00","cr00","cb00","y01","cr01","cb01","alpha00","alpha01","mean_gray00","mean_gray01"};
  const std::vector<float>* values[]={&c.y00,&c.cr00,&c.cb00,&c.y01,&c.cr01,&c.cb01,&c.alpha00,&c.alpha01,&c.mean_gray00,&c.mean_gray01};
  for(unsigned k=0;k<10;++k){id<MTLBuffer> data=cpst[@(keys[k])];require(data&&data.length==values[k]->size()*4,"Product CPST buffer length mismatch");if(std::memcmp(data.contents,values[k]->data(),data.length))throw std::runtime_error(std::string("Product/source CPST mismatch: ")+keys[k]);cpstWords+=values[k]->size();std::vector<std::uint8_t> copy(data.length);std::memcpy(copy.data(),data.contents,copy.size());cpstHashes.push_back(hash(copy));capture(frame,std::string(keys[k])+".f32",copy.data(),copy.size());}
  std::cerr<<"Product/source CPST frame="<<frame<<" exact=1\n"<<std::flush;
  if(argc==9){
   auto actual=sourcePipeline.stitchWithCompensationParameters(sourceInputs[0].view(),sourceInputs[1].view(),sourcePipelineAnalyzer);
   if(!actual)throw std::runtime_error(actual.status().message);
   require(actual.value().image.pixels==bytes,"Real input source/native HP image mismatch");
   sourceImageBytes+=bytes.size();const auto& payload=actual.value().compensation.cylinder_cpst;
   require(payload.ext_alpha_h==extents[0]&&payload.edge_ext_alpha_h==extents[1],"Real input source/native CPST extent mismatch");
   const std::vector<float>* pipelineValues[]={&payload.y00,&payload.cr00,&payload.cb00,&payload.y01,&payload.cr01,&payload.cb01,&payload.alpha00,&payload.alpha01,&payload.mean_gray00,&payload.mean_gray01};
   for(unsigned k=0;k<10;++k){id<MTLBuffer> data=cpst[@(keys[k])];require(data.length==pipelineValues[k]->size()*4,"Pipeline CPST size mismatch");if(std::memcmp(data.contents,pipelineValues[k]->data(),data.length))throw std::runtime_error(std::string("Pipeline CPST mismatch: ")+keys[k]);sourcePipelineCpstWords+=pipelineValues[k]->size();}
   std::cerr<<"Real input frame="<<frame<<" source/native full HP image and CPST exact=1\n"<<std::flush;
  }
  [output release];
 }}
 golden<<"}; inline constexpr std::uint64_t cpst_hashes[]={\n";for(auto hash:cpstHashes)golden<<"UINT64_C(0x"<<std::hex<<hash<<"),\n";golden<<"};}\n";std::cerr<<"Product CPST exact float words="<<cpstWords<<'\n';if(argc==9)std::cerr<<"Real input full HP exact bytes="<<sourceImageBytes<<" cpst_float_words="<<sourcePipelineCpstWords<<'\n';golden.close();require(bool(golden),"Golden write failed");[stitcher release];
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
