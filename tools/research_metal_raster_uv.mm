// Independent raster interpolation probes; no model or private image inputs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
int main(int argc,char** argv)try{@autoreleasepool{
 if((argc!=2 && argc!=3) || std::filesystem::exists(argv[1]))throw std::runtime_error("Pass a new output directory and optional probe mode");
 const std::string mode=argc==3?argv[2]:"default";
 unsigned viewportOffset=0;
 double eighthOffset=0;const bool eighth=mode.rfind("--viewport-eighth=",0)==0;
 if(eighth){auto digit=mode.substr(18);if(digit.size()!=1||std::string("1357").find(digit)==std::string::npos)throw std::runtime_error("Eighth numerator must be 1,3,5,7");eighthOffset=double(digit[0]-'0')/8.;}
 const bool customViewport=mode.rfind("--viewport-offset=",0)==0;
 if(customViewport){
  const auto digits=mode.substr(18);
  if(digits.empty() || digits.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Invalid viewport offset");
  auto value=std::stoul(digits);if(value>64)throw std::runtime_error("Viewport offset must be <=64");viewportOffset=unsigned(value);
 }
 if(mode!="--viewport-quarter" && mode!="--viewport-half" && mode!="--viewport-three-quarters" && mode!="--w3-u3" && mode!="--w10-u10" && mode!="--w2" && mode!="--w3" && mode!="--w10" && mode!="default" && mode!="--aspect" && mode!="--equal-area" && mode!="--reverse" && mode!="--cyclic" && mode!="--alternate-diagonal" && mode!="--flip-u" && mode!="--offset-u" && mode!="--half-u" && mode!="--double-u" && mode!="--negative-u" && mode!="--triple-u" && mode!="--barycentric" && mode!="--viewport-offset1" && mode!="--viewport-offset32" && !customViewport && !eighth)throw std::runtime_error("Unknown raster probe mode");
 std::filesystem::create_directories(argv[1]);
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
 auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
 auto library=[[device newLibraryWithSource:@R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Mesh{float4 position;float2 uv;float2 auxiliary;};
struct Raster{float4 position [[position]];float2 uv;float2 linear [[center_no_perspective]];float unity;};
vertex Raster vertex_main(uint i [[vertex_id]],constant Mesh* v [[buffer(0)]]){return {v[i].position,v[i].uv,v[i].auxiliary,1.0};}
struct Pair{float4 coords [[color(0)]];float4 control [[color(1)]];};
fragment Pair fragment_main(Raster in [[stage_in]]){return {float4(in.uv,in.linear),float4(in.unity,in.position.xyz)};}
)METAL" options:options error:&error]autorelease];
 if(!library)throw std::runtime_error(error.localizedDescription.UTF8String);
 auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];
 descriptor.vertexFunction=[[library newFunctionWithName:@"vertex_main"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"fragment_main"]autorelease];
 for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=MTLPixelFormatRGBA32Float;
 auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];
 if(!pipeline || !queue)throw std::runtime_error("Metal pipeline unavailable");
 constexpr float vertices[6][8]={{1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},{1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}};
 float drawVertices[6][8];std::memcpy(drawVertices,vertices,sizeof(vertices));
 // Uniform homogeneous scale preserves screen geometry and all UV attributes.
 if(mode=="--w2"||mode=="--w3"||mode=="--w10"||mode=="--w3-u3"||mode=="--w10-u10"){float scale=mode=="--w2"?2.f:(mode=="--w3"||mode=="--w3-u3")?3.f:10.f;for(auto& vertex:drawVertices)for(unsigned c=0;c<4;++c)vertex[c]*=scale;}
 if(mode=="--reverse")for(unsigned triangle=0;triangle<2;++triangle)for(unsigned k=0;k<8;++k)
  std::swap(drawVertices[triangle*3][k],drawVertices[triangle*3+1][k]);
 if(mode=="--cyclic")for(unsigned triangle=0;triangle<2;++triangle)for(unsigned vertex=0;vertex<3;++vertex)
  std::memcpy(drawVertices[triangle*3+vertex],vertices[triangle*3+(vertex+1)%3],sizeof(vertices[0]));
 if(mode=="--alternate-diagonal"){
  constexpr unsigned indices[]={0,1,5,1,2,5};
  for(unsigned i=0;i<6;++i)std::memcpy(drawVertices[i],vertices[indices[i]],sizeof(vertices[0]));
 }
 if(mode=="--flip-u")for(auto& vertex:drawVertices)vertex[4]=1.0f-vertex[4];
 if(mode=="--offset-u")for(auto& vertex:drawVertices)vertex[4]+=1.0f;
 if(mode=="--half-u")for(auto& vertex:drawVertices)vertex[4]*=0.5f;
 if(mode=="--double-u")for(auto& vertex:drawVertices)vertex[4]*=2.0f;
 if(mode=="--negative-u")for(auto& vertex:drawVertices)vertex[4]*=-1.0f;
 if(mode=="--triple-u")for(auto& vertex:drawVertices)vertex[4]*=3.0f;
 if(mode=="--w3-u3"||mode=="--w10-u10")for(auto& vertex:drawVertices)vertex[4]*=mode=="--w3-u3"?3.f:10.f;
 for(auto& vertex:drawVertices){vertex[6]=vertex[4];vertex[7]=vertex[5];}
 if(mode=="--barycentric")for(unsigned i=0;i<6;++i){
  drawVertices[i][4]=i%3==0?1.0f:0.0f;
  drawVertices[i][5]=i%3==1?1.0f:0.0f;
  drawVertices[i][6]=i%3==2?1.0f:0.0f;
  drawVertices[i][7]=float(i/3);
 }
 std::vector<std::array<unsigned,2>> sizes={{37,49},{960,96},{113,15},{96,960},{49,37},{15,113},{127,129},{128,128},{255,257},{480,48},{961,97},{959,95},{1920,192}};
 if(argc==3 && std::string(argv[2])=="--aspect"){
  sizes.clear();
  for(unsigned width:{15u,37u,255u,960u,961u})
   for(unsigned height:{1u,15u,37u,95u,96u,97u,255u,960u})sizes.push_back({width,height});
 }
 if(argc==3 && std::string(argv[2])=="--equal-area"){
  sizes={{960,96},{480,192},{320,288},{192,480},{96,960},
         {1440,64},{64,1440},{360,256},{256,360},
         {113,15},{339,5},{565,3},{1695,1},{1,1695},
         {37,49},{1813,1},{1,1813},
         {255,257},{85,771},{51,1285},{15,4369},{5,13107}};
 }
 for(auto size:sizes){@autoreleasepool{
  unsigned w=size[0],h=size[1];
  const double fractional=eighth?eighthOffset:mode=="--viewport-quarter"?.25:mode=="--viewport-half"?.5:mode=="--viewport-three-quarters"?.75:0.;
  const unsigned offset=mode=="--viewport-offset1"?1:mode=="--viewport-offset32"?32:viewportOffset;
  auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w+offset height:h+offset mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageRenderTarget;
  id<MTLTexture> targets[2]={[device newTextureWithDescriptor:td],[device newTextureWithDescriptor:td]};
  if(!targets[0] || !targets[1])throw std::runtime_error("Texture allocation failed");
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<2;++i){pass.colorAttachments[i].texture=targets[i];pass.colorAttachments[i].loadAction=MTLLoadActionClear;pass.colorAttachments[i].storeAction=MTLStoreActionStore;}
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];
  [encoder setViewport:MTLViewport{double(offset)+fractional,double(offset)+fractional,double(w),double(h),0.0,1.0}];[encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:drawVertices length:sizeof(drawVertices) atIndex:0];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];
  if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Render failed");
  for(unsigned i=0;i<2;++i){
   std::vector<float> data(w*h*4);[targets[i] getBytes:data.data() bytesPerRow:w*16 fromRegion:MTLRegionMake2D(offset,offset,w,h) mipmapLevel:0];
   auto path=std::filesystem::path(argv[1])/(std::to_string(w)+"x"+std::to_string(h)+"-"+std::to_string(i)+".f32le");
   std::ofstream file(path,std::ios::binary);if(!file.write(reinterpret_cast<const char*>(data.data()),data.size()*4))throw std::runtime_error("Write failed");[targets[i] release];
  }
  std::cout<<"render="<<w<<'x'<<h<<'\n';
 }}
 [queue release];[device release];return 0;
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
