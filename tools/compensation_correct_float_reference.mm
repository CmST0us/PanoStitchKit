// Local system Metal diagnostic, using project shader source and mathematical inputs.
#include "../src/internal/compensation_correct_portable.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdexcept>
#include <string>
namespace panostitchkit::internal {
std::array<std::vector<float>,2> correctionFloatReference(ConstImageView a,ConstImageView b,const DjiAiCompensation& c,int mode){
 @autoreleasepool {
 const char* source=
#include "../src/pis_flow_ai_warp_metal.inc"
 ;
 std::string shader(source);if(mode==1){auto at=shader.find(" auto ha=ga[p.x]");shader.insert(at," return Pair{ca,cb};\n");}
 if(mode==2){for(auto eye:{"a","b"}){std::string from=std::string("out.")+eye+"=float4(red,green,blue,c"+eye+".a);";auto at=shader.find(from);shader.replace(at,from.size(),std::string("out.")+eye+"=float4(mixed,weight);");}}
 auto d=MTLCreateSystemDefaultDevice();auto q=[d newCommandQueue];NSError* error=nil;
 auto lib=[d newLibraryWithSource:[NSString stringWithUTF8String:shader.c_str()] options:nil error:&error];
 if(!lib)throw std::runtime_error(error.localizedDescription.UTF8String);
 auto desc=[[MTLRenderPipelineDescriptor alloc]init];desc.vertexFunction=[lib newFunctionWithName:@"pano_ai_vertex"];desc.fragmentFunction=[lib newFunctionWithName:@"pano_ai_compensate_separate"];
 for(unsigned i=0;i<2;++i)desc.colorAttachments[i].pixelFormat=MTLPixelFormatRGBA32Float;
 auto pipeline=[d newRenderPipelineStateWithDescriptor:desc error:&error];if(!pipeline)throw std::runtime_error(error.localizedDescription.UTF8String);
 auto pass=[MTLRenderPassDescriptor renderPassDescriptor];id<MTLTexture> textures[4];ConstImageView inputs[]={a,b};
 for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i<2?(a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm):MTLPixelFormatRGBA32Float width:a.width height:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[d newTextureWithDescriptor:td];
 if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
 else{pass.colorAttachments[i-2].texture=textures[i];pass.colorAttachments[i-2].loadAction=MTLLoadActionClear;pass.colorAttachments[i-2].storeAction=MTLStoreActionStore;}}
 constexpr float vertices[6][8]={{1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},{1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}};
 auto cmd=[q commandBuffer];auto enc=[cmd renderCommandEncoderWithDescriptor:pass];[enc setRenderPipelineState:pipeline];[enc setVertexBytes:vertices length:sizeof(vertices) atIndex:0];
 for(unsigned eye=0;eye<2;++eye)[enc setFragmentTexture:textures[eye] atIndex:eye];
 const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
 id<MTLBuffer> buffers[6];for(unsigned i=0;i<6;++i){buffers[i]=[d newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared];[enc setFragmentBuffer:buffers[i] offset:0 atIndex:i];}
 int device=1;[enc setFragmentBytes:&device length:4 atIndex:6];[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("Float diagnostic failed");
 std::array<std::vector<float>,2> out;for(unsigned eye=0;eye<2;++eye){out[eye].resize(a.width*a.height*4);[textures[eye+2] getBytes:out[eye].data() bytesPerRow:a.width*16 fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];}
 for(auto buffer:buffers)[buffer release];for(auto texture:textures)[texture release];[desc.vertexFunction release];[desc.fragmentFunction release];[desc release];[pipeline release];[lib release];[q release];[d release];return out;
 }
}
}
