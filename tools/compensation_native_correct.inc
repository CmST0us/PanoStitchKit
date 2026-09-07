// Original 1.2.11 two-output render shader; reference_path and fail supplied externally.
namespace panostitchkit {namespace {
constexpr float nativeRenderVertices[6][8]={
 {1,-1,0,1,1,1,0,0},{-1,-1,0,1,0,1,0,0},{-1,1,0,1,0,0,0,0},
 {1,-1,0,1,1,1,0,0},{-1,1,0,1,0,0,0,0},{1,1,0,1,1,0,0,0}
};
}
Result<std::array<Image,2>> nativeCorrect(ConstImageView first,ConstImageView second,const DjiAiCompensation& c,std::int32_t device_type){
 if(!first.validate()||!second.validate()||first.width!=second.width||first.height!=second.height||first.format!=second.format||!hasAlpha(first.format)||first.width>16384||first.height>16384||(device_type!=1&&device_type!=2))return Status::error(ErrorCode::invalid_argument,"Invalid compensation image inputs");
 const auto w=first.width,h=first.height;unsigned effective=h;if(float(w)*.038f<float(h))effective=unsigned(float(h)*.5f+float(unsigned(float(w)*.019f)));if(!effective)return Status::error(ErrorCode::invalid_argument,"Zero effective compensation height");
 const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
 for(unsigned i=0;i<6;++i){if(gains[i]->size()!=(i<2?h:w*(i<4?4:3)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");for(float v:*gains[i])if(!std::isfinite(v)||(i<2&&(v<0||v>1)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer value");}
 @autoreleasepool{
  auto device=[MTLCreateSystemDefaultDevice()autorelease];if(!device)return fail("Metal unavailable");auto queue=[[device newCommandQueue]autorelease];NSError*error=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto library=[[device newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&error]autorelease];if(!library)return fail("AI warp compilation failed");
  auto descriptor=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];descriptor.vertexFunction=[[library newFunctionWithName:@"MeshVertexShader"]autorelease];descriptor.fragmentFunction=[[library newFunctionWithName:@"AiCompensateSeamsWithEdgeRenderShader"]autorelease];
  auto format=first.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<2;++i)descriptor.colorAttachments[i].pixelFormat=format;
  auto pipeline=[[device newRenderPipelineStateWithDescriptor:descriptor error:&error]autorelease];if(!queue||!pipeline)return fail("AI warp pipeline failed");
  id<MTLTexture> textures[4];ConstImageView inputs[]={first,second};std::array<Image,2> outputs;
  auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?first.width:w height:i<2?first.height:h mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;textures[i]=[[device newTextureWithDescriptor:td]autorelease];if(!textures[i])return fail("AI warp texture allocation failed");
   if(i<2)[textures[i] replaceRegion:MTLRegionMake2D(0,0,first.width,first.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
   else {auto attachment=pass.colorAttachments[i-2];attachment.texture=textures[i];attachment.loadAction=MTLLoadActionClear;attachment.storeAction=MTLStoreActionStore;attachment.clearColor=MTLClearColorMake(0,0,1,1);}
  }
  auto command=[queue commandBuffer];auto encoder=[command renderCommandEncoderWithDescriptor:pass];if(!command||!encoder)return fail("Compensation command failed");
  [encoder setRenderPipelineState:pipeline];[encoder setVertexBytes:nativeRenderVertices length:sizeof(nativeRenderVertices) atIndex:0];for(unsigned eye=0;eye<2;++eye)[encoder setFragmentTexture:textures[eye] atIndex:eye];
  for(unsigned i=0;i<6;++i){auto buffer=[[device newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!buffer)return fail("Compensation buffer allocation failed");[encoder setFragmentBuffer:buffer offset:0 atIndex:i];}[encoder setFragmentBytes:&device_type length:4 atIndex:6];[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];[encoder endEncoding];[command commit];[command waitUntilCompleted];if(command.status!=MTLCommandBufferStatusCompleted)return fail("Compensation render failed");
  for(unsigned i=0;i<2;++i){auto& out=outputs[i];out.width=w;out.height=h;out.format=first.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[textures[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}return outputs;
 }
}

}
