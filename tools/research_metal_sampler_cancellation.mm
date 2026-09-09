// Independent synthetic float32 filtering probes; no image/model references.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cstdint>
struct Case {float a,b,c,d,fx,fy;int exponent,gap,pattern;};
int main(int argc,char** argv)try{@autoreleasepool{
 if((argc<2 || argc>4) || std::filesystem::exists(argv[1]))throw std::runtime_error("Pass a new output CSV");
 std::vector<Case> cases;
 for(int exponent:{-8,0,8})for(int gap=0;gap<=70;++gap)for(float mantissa:{1.f,std::nextafter(1.f,2.f),1.25f,1.5f,1.75f})for(int pattern=0;pattern<4;++pattern){
  float large=std::ldexp(1.f,exponent),small=std::ldexp(mantissa,exponent-gap);
  float sign=pattern&1?-1.f:1.f;Case v={large,small,-small,-large,.75f,.25f,exponent,gap,pattern};
  if(pattern&2){v.b=-small;v.c=small;}
  v.a*=sign;v.b*=sign;v.c*=sign;v.d*=sign;cases.push_back(v);
 }
 cases.push_back({8.f,1.e-8f,-1.e-8f,-8.f,.75f,.25f,3,30,10});
 cases.push_back({1.e-8f,-7.4930005073547363f,-8.f,9.2980003356933594f,.5546875f,.72265625f,3,30,11});
 if(argc>=3 && (std::string(argv[2])=="--wide" || std::string(argv[2])=="--wide-large")){
  const bool wideLarge=std::string(argv[2])=="--wide-large";
  // Deterministic independent inputs; do not select values from residuals.
  std::uint32_t state=wideLarge?0x9173da41u:0x873b91u;
  auto random=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
  auto value=[&](){const float mantissa=1.f+float(random()&0x7fffffu)*0x1p-23f;const int exponent=wideLarge?int(random()%161)-90:int(random()%81)-50;return std::ldexp(random()&1?mantissa:-mantissa,exponent);};
  for(int i=0;i<(wideLarge?262144:32768);++i){
   const float a=value(),b=value(),c=value(),d=value();
   const float fx=float(random()%257)/256.f,fy=float(random()%257)/256.f;
   Case v={a,b,c,d,fx,fy,0,i,20};
   if(i%4==1){v.c=-b;v.d=-a;v.fx=.75f;v.fy=.25f;v.pattern=21;}
   if(i%4==2){v.b=std::nextafter(-a,0.f);v.d=std::nextafter(-c,0.f);v.fx=.5f;v.pattern=22;}
   if(i%4==3){v.a=std::ldexp(a,20);v.b=-v.a;v.c=c;v.d=-c;v.fy=.5f;v.pattern=23;}
   cases.push_back(v);
  }
 }
 else if(argc>=3){
  std::ifstream file(argv[2]);if(!file)throw std::runtime_error("Cannot read residual CSV");std::string line;std::getline(file,line);unsigned row=0;
  while(std::getline(file,line)){std::replace(line.begin(),line.end(),',',' ');std::istringstream stream(line);double fields[12];for(auto& v:fields)if(!(stream>>v))throw std::runtime_error("Invalid residual row");
   for(float fx:{.125f,.25f,.5f,.75f,.875f})for(float fy:{.125f,.25f,.5f,.75f,.875f})
    cases.push_back({float(fields[4]),float(fields[5]),float(fields[6]),float(fields[7]),fx,fy,int(row)+100,0,12});
   auto scan=[&](float small,int step,int pattern){
    float values[4];for(unsigned k=0;k<4;++k){values[k]=float(fields[4+k]);if(values[k]!=0 && std::abs(values[k])<1.e-7f)values[k]=std::copysign(small,values[k]);}
    cases.push_back({values[0],values[1],values[2],values[3],float(fields[8]),float(fields[9]),int(row)+100,step,pattern});
   };
   for(int step=0;step<=256;++step)scan(2.e-8f*float(step)/256.f,step,13);
   for(int step=0;step<=256;++step)scan(1.e-8f+(2.e-8f/256.f)*(float(step)/256.f),step,15);
   for(int exponent=-45;exponent<=-16;++exponent)scan(std::ldexp(1.f,exponent),exponent,14);
   ++row;
  }
 }
 const std::string isolation=argc==4?argv[3]:"none";
 if(isolation!="none" && isolation!="isolated" && isolation!="neighbors" && isolation!="channels")throw std::runtime_error("Invalid isolation mode");
 const unsigned cell=isolation=="none"?2:4,margin=cell==2?0:1;
 const float control=isolation=="channels"?std::ldexp(1.f,40):1.f;
 const unsigned width=64*cell,height=unsigned((cases.size()+63)/64)*cell;
 std::vector<float> pixels(width*height*4,0),coordinates(cases.size()*2);
 for(unsigned i=0;i<width*height;++i){pixels[i*4]=isolation=="neighbors"?std::ldexp(1.f,40):0;pixels[i*4+1]=control;pixels[i*4+2]=control*2;pixels[i*4+3]=control;}
 for(unsigned i=0;i<cases.size();++i){const unsigned x=(i%64)*cell+margin,y=(i/64)*cell+margin;const auto& v=cases[i];const float values[]={v.a,v.b,v.c,v.d};
  for(unsigned k=0;k<4;++k){const auto at=((y+k/2)*width+x+k%2)*4;pixels[at]=values[k];pixels[at+1]=control;pixels[at+2]=control*2;pixels[at+3]=control;}
  coordinates[i*2]=float(x)+.5f+v.fx;coordinates[i*2+1]=float(y)+.5f+v.fy;
 }
 auto device=MTLCreateSystemDefaultDevice();auto queue=[device newCommandQueue];NSError* error=nil;
 auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
 auto library=[[device newLibraryWithSource:@R"METAL(
#include <metal_stdlib>
using namespace metal;
kernel void probe(texture2d<float> input [[texture(0)]],device const float2* coordinates [[buffer(0)]],device float4* output [[buffer(1)]],uint i [[thread_position_in_grid]]){
 constexpr sampler pixel(coord::pixel,address::clamp_to_edge,filter::linear);
 constexpr sampler normalized(coord::normalized,address::clamp_to_edge,filter::linear);
 output[i*2]=input.sample(pixel,coordinates[i]);
 output[i*2+1]=input.sample(normalized,coordinates[i]/float2(input.get_width(),input.get_height()));
}
)METAL" options:options error:&error]autorelease];
 if(!library)throw std::runtime_error(error.localizedDescription.UTF8String);
 auto function=[[library newFunctionWithName:@"probe"]autorelease];auto pipeline=[[device newComputePipelineStateWithFunction:function error:&error]autorelease];
 auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:width height:height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;
 auto texture=[[device newTextureWithDescriptor:td]autorelease];
 auto input=[[device newBufferWithBytes:coordinates.data() length:coordinates.size()*4 options:MTLResourceStorageModeShared]autorelease];
 auto output=[[device newBufferWithLength:cases.size()*8*4 options:MTLResourceStorageModeShared]autorelease];
 if(!pipeline || !queue || !texture || !input || !output)throw std::runtime_error("Metal allocation failed");
 [texture replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:width*16];
 auto command=[queue commandBuffer];auto encoder=[command computeCommandEncoder];[encoder setComputePipelineState:pipeline];[encoder setTexture:texture atIndex:0];[encoder setBuffer:input offset:0 atIndex:0];[encoder setBuffer:output offset:0 atIndex:1];
 [encoder dispatchThreads:MTLSizeMake(cases.size(),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];[encoder endEncoding];[command commit];[command waitUntilCompleted];
 if(command.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Sampler probe failed");
 const auto* result=static_cast<const float*>(output.contents);
 for(unsigned i=0;i<cases.size()*2;++i)if(result[i*4+1]!=control || result[i*4+2]!=control*2 || result[i*4+3]!=control)throw std::runtime_error("Sampler control channels changed");
 std::ofstream file(argv[1]);file<<std::setprecision(17)<<"exponent,gap,pattern,a,b,c,d,fx,fy,pixel,normalized\n";
 unsigned differences=0;for(unsigned i=0;i<cases.size();++i){auto v=cases[i];differences+=result[i*8]!=result[i*8+4];file<<v.exponent<<','<<v.gap<<','<<v.pattern<<','<<v.a<<','<<v.b<<','<<v.c<<','<<v.d<<','<<v.fx<<','<<v.fy<<','<<result[i*8]<<','<<result[i*8+4]<<'\n';}
 if(!file)throw std::runtime_error("Write failed");
 std::cout<<"samples="<<cases.size()<<" pixel_vs_normalized_differences="<<differences<<" controls=passed\n";
 [queue release];[device release];return 0;
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
