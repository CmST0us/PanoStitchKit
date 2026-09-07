// Independent native kernels plus original host edgeProcess, in audited calcFlow order.
#include "research_ai_temporal_reference.hpp"
#include "research_ai_edge_reference.hpp"
#include "panostitchkit/pis_flow_ai_pipeline.hpp"
#include "../tests/pis_flow_ai_temporal_fixture.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
namespace {
void require(bool ok,const char*m){if(!ok)throw std::runtime_error(m);}
std::string sha(const char*path){std::ifstream f(path,std::ios::binary);std::vector<char>bytes{std::istreambuf_iterator<char>(f),{}};unsigned char d[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),d);std::ostringstream out;for(auto b:d)out<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);return out.str();}
panostitchkit::FlowField resize(const char*path,const panostitchkit::FlowField&input,unsigned w,unsigned h){
 auto device=[MTLCreateSystemDefaultDevice()autorelease];auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]] error:&error]autorelease];require(lib,"Native library missing");auto f=[[lib newFunctionWithName:@"ResizeRescaleSeparateShader"]autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:f error:&error]autorelease];require(pipeline&&queue,"Native resize pipeline failed");
 std::vector<float>rgba(480*48*4,0),out(w*h*4);for(unsigned y=0;y<48;++y)for(unsigned x=0;x<480;++x)for(unsigned c=0;c<2;++c)rgba[(y*480+x)*4+c]=input.values[y*input.row_stride+x*2+c];
 id<MTLTexture>t[2];for(unsigned i=0;i<2;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:i?w:480 height:i?h:48 mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[device newTextureWithDescriptor:desc]autorelease];require(t[i],"Native texture missing");}
 [t[0] replaceRegion:MTLRegionMake2D(0,0,480,48) mipmapLevel:0 withBytes:rgba.data() bytesPerRow:480*16];auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:pipeline];[enc setTexture:t[0] atIndex:0];[enc setTexture:t[1] atIndex:1];float sx=float(w)/480.0f,sy=float(h)/48.0f;[enc setBytes:&sx length:4 atIndex:0];[enc setBytes:&sy length:4 atIndex:1];[enc dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];require(cmd.status==MTLCommandBufferStatusCompleted,"Native resize failed");[t[1] getBytes:out.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
 panostitchkit::FlowField result;result.width=w;result.height=h;result.row_stride=w*2;result.values.resize(w*h*2);for(unsigned i=0;i<w*h;++i){result.values[i*2]=out[i*4];result.values[i*2+1]=out[i*4+1];}return result;
}
}
int main(int argc,char**argv)try{@autoreleasepool{
 require(argc==4,"DualStitcher metallib output.hpp required");
 require(sha(argv[1])=="b8efe6f694ff20107c16f6b4b091e98b9f49e9418eab69e7a92919c1a9a05037","Unknown host");require(sha(argv[2])=="5adeac3b53018c1dfd09f6d8ad49c9a1fbaca258b9b418fa8e3318614e600087","Unknown kernels");
 auto library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!library)throw std::runtime_error(dlerror());auto edge=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules13PISFlowAi_Sep11edgeProcessEv"));auto init=reinterpret_cast<void(*)(void*)>(dlsym(library,"_ZN17stitching_modules13PISFlowAi_Sep7initMpsEv"));require(edge&&init,"Missing native host methods");
 unsigned widths[]={480,601,960},heights[]={48,60,96};std::uint64_t hashes[3][2][4]{};std::size_t compared=0;
 for(unsigned shape=0;shape<3;++shape)for(unsigned fmt=0;fmt<2;++fmt){
  auto w=widths[shape],h=heights[shape];auto pf=fmt?panostitchkit::PixelFormat::bgra8:panostitchkit::PixelFormat::rgba8;
  ai_temporal_reference::Native native(argv[2],w,h,pf);panostitchkit::DjiAiFlowPostprocessor local;
  for(unsigned frame=0;frame<4;++frame){@autoreleasepool{
   panostitchkit::DjiAiPreparedImages images;for(unsigned eye=0;eye<2;++eye){images.motion[eye]=ai_temporal_fixture::image(w,h,eye,frame,pf);images.seam[eye]=ai_temporal_fixture::image(480,48,eye,frame,pf);}
   panostitchkit::DjiPisFlowAiModelOutput model{ai_temporal_fixture::bidirectional(480,48,frame,0),ai_temporal_fixture::bidirectional(480,48,frame,1)};
   auto a=h==48?model.first_to_second:resize(argv[2],model.first_to_second,w,h),b=h==48?model.second_to_first:resize(argv[2],model.second_to_first,w,h);
   panostitchkit::FlowField flow;flow.width=w;flow.height=h;flow.row_stride=w*2;flow.values=native.fuse(a,b);flow.values=native.run(images.motion[0],images.motion[1],flow,frame==0);
   ai_edge_reference::Fixture final(flow);final.box(init);edge(final.host.data());
   auto actual=local.process(images,model,7680,768);require(actual.ok(),"Local pipeline failed");std::vector<float>expected(w*h*2);
   for(unsigned y=0;y<h;++y)for(unsigned x=0;x<w;++x)for(unsigned c=0;c<2;++c){auto i=(y*w+x)*2+c;expected[i]=final.rgba[y*final.stride+x*4+c];if(std::memcmp(&expected[i],&actual.value().flow.values[i],4)){std::cerr<<"shape="<<shape<<" fmt="<<fmt<<" frame="<<frame<<" cell="<<i<<'\n';throw std::runtime_error("Native combined flow differs");}}
   hashes[shape][fmt][frame]=ai_temporal_fixture::hash(expected);compared+=expected.size();
  }}
 }
 std::ofstream out(argv[3]);out<<"// 1.2.11 native resize/fusion/temporal/MPS/edge sequence.\n#pragma once\n#include <cstdint>\nnamespace ai_pipeline_fixture {\ninline constexpr unsigned widths[]={480,601,960},heights[]={48,60,96};\ninline constexpr std::uint64_t hashes[3][2][4]={\n";for(auto&shape:hashes){out<<"{";for(auto&fmt:shape){out<<"{";for(auto h:fmt)out<<"UINT64_C(0x"<<std::hex<<h<<"),";out<<"},";}out<<"},\n";}out<<"};\n}\n";out.close();require(bool(out),"Golden write failed");std::cout<<"combined_final_flow_floats="<<compared<<" mismatches=0\n";
}}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
