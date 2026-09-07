// Research-only original crop host method followed by system MPS blur.
// Requires panostitchkit reference_path/reference_base/fail research helpers.
namespace panostitchkit {
Result<DjiCompensationPreparedImages> nativePreparation(
 ConstImageView a,ConstImageView b,std::uint32_t top,std::uint32_t roi,
 std::size_t w,std::size_t h){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||
    a.width>16384||a.height>16384||!w||!h||w>16384||h>16384||!roi||top>=a.height||roi>a.height-top)
  return Status::error(ErrorCode::invalid_argument,"Invalid compensation crop inputs");
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");
  auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Compensation crop compilation failed");
  auto f=[[lib newFunctionWithName:@"CropResizeBilinearShader"]autorelease];
  auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];
  auto blur=[[[MPSImageGaussianBlur alloc]initWithDevice:d sigma:1.5f]autorelease];blur.edgeMode=MPSImageEdgeModeClamp;
  if(!q||!pipeline||!blur)return fail("Compensation preparation pipeline failed");
  auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  id<MTLTexture> t[6];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<6;++i){
   auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:i<2?a.width:w height:i<2?a.height:h mipmapped:NO];
   td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
   t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Compensation preparation texture allocation failed");
   if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];
  }
  auto cmd=[q commandBuffer];
  alignas(16) std::array<unsigned char,0x6800> host{};
  alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,std::size_t offset,auto value){std::memcpy(bytes.data()+offset,&value,sizeof(value));};
  put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x1e8,context.data());put(host,0x28,t[2]);put(host,0x30,t[3]);put(host,0x6678,pipeline);
  auto crop=reinterpret_cast<void(*)(void*,id,id,std::uint32_t,std::uint32_t)>(reference_base+0x361cc);
  crop(host.data(),t[0],t[1],top,roi);require(host[0x6688]==1,"Native crop did not set prefilled flag");
  for(unsigned eye=0;eye<2;++eye)[blur encodeToCommandBuffer:cmd sourceTexture:t[eye+2] destinationTexture:t[eye+4]];
  [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Compensation preparation execution failed");
  DjiCompensationPreparedImages result;
  for(unsigned i=0;i<4;++i){auto& out=i<2?result.cropped[i]:result.statistics[i-2];out.width=w;out.height=h;out.format=a.format;out.row_stride=w*4;out.pixels.resize(w*h*4);[t[i+2] getBytes:out.pixels.data() bytesPerRow:out.row_stride fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];}
  return result;
 }
}

}
