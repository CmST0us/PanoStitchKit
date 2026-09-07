// Pinned 1.2.11 half Cylinder Metal reflection. Research only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <vector>
#include <sstream>
#include <iomanip>
#include <iostream>
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=2)return 2;
 std::ifstream file(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(file),{}};
 unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;
 for(auto b:digest)sha<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(b);
 if(sha.str()!="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f"){std::cerr<<"Wrong 1.2.11 pano fingerprint\n";return 1;}
 auto device=[MTLCreateSystemDefaultDevice()autorelease];NSError* error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error]autorelease];
 if(!lib){std::cerr<<error.localizedDescription.UTF8String;return 1;}
 for(NSString* name in @[@"rectEisCpuCylinderSamplingShader",@"rectEisCpuCylinderSamplingShader2"]){
 auto desc=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];desc.vertexFunction=[[lib newFunctionWithName:@"rectEisCpuCylinderVertexShader"]autorelease];desc.fragmentFunction=[[lib newFunctionWithName:name]autorelease];desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;
 MTLRenderPipelineReflection* reflection=nil;
 auto pipeline=[[device newRenderPipelineStateWithDescriptor:desc options:MTLPipelineOptionArgumentInfo|MTLPipelineOptionBufferTypeInfo reflection:&reflection error:&error]autorelease];
 if(!pipeline){std::cerr<<error.localizedDescription.UTF8String;return 1;}
 std::cout<<name.UTF8String<<'\n';
 for(MTLArgument* arg in reflection.fragmentArguments){std::cout<<"index="<<arg.index<<" type="<<arg.type<<" active="<<arg.active<<" name="<<arg.name.UTF8String;
 if(arg.type==MTLArgumentTypeBuffer){std::cout<<" bytes="<<arg.bufferDataSize<<" dataType="<<arg.bufferDataType;for(MTLStructMember* member in arg.bufferStructType.members)std::cout<<" member="<<member.name.UTF8String<<":"<<member.offset<<":"<<member.dataType;}
 if(arg.type==MTLArgumentTypeTexture)std::cout<<" textureType="<<arg.textureType<<" dataType="<<arg.textureDataType;
 std::cout<<'\n';}
 }
 return 0;
}}
