// Pinned original mask method and light kernel; research only.
namespace panostitchkit {namespace {bool native_dispatch=false;const char* reference_path;std::uintptr_t reference_base;Status fail(const char* m){return Status::error(ErrorCode::unsupported,m);}}
Result<DjiEdgeCompensationMaskStatistics> nativeMask(ConstImageView a,ConstImageView b,float threshold){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||!std::isfinite(threshold)||threshold<0||threshold>1)return Status::error(ErrorCode::invalid_argument,"Invalid edge mask images");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Edge mask compilation failed");
  auto f=[[lib newFunctionWithName:@"CmpValidTexture_GenerateDstAndMarks"]autorelease],g=[[lib newFunctionWithName:@"TextureFloatToBufferScatter"]autorelease];
  auto maskPipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease],scatterPipeline=[[d newComputePipelineStateWithFunction:g error:&e]autorelease];
  auto reduce=[[[MPSImageReduceColumnSum alloc]initWithDevice:d]autorelease];if(!q||!maskPipeline||!scatterPipeline||!reduce)return fail("Edge mask pipeline failed");
  id<MTLTexture> t[4];ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm;
  for(unsigned i=0;i<4;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i<2?format:i==2?MTLPixelFormatRGBA8Unorm:MTLPixelFormatRGBA32Float width:a.width height:i==3?1:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge texture allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  id<MTLBuffer> buffers[3];for(unsigned c=0;c<3;++c){buffers[c]=[[d newBufferWithLength:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!buffers[c])return fail("Edge buffer allocation failed");}
  auto cmd=[q commandBuffer];alignas(16) std::array<unsigned char,0x9500> host{};alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,unsigned off,auto value){std::memcpy(bytes.data()+off,&value,sizeof(value));};put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x130,context.data());put(host,0x110,int(a.width));put(host,0x114,int(a.height));put(host,0x9400,threshold);put(host,0x9408,maskPipeline);put(host,0x9420,scatterPipeline);put(host,0x9438,reduce);
  put(host,0x140,t[0]);put(host,0x148,t[1]);put(host,0x150,t[2]);put(host,0x168,t[3]);for(unsigned c=0;c<3;++c)put(host,0x1c8+c*8,buffers[c]);
  reinterpret_cast<void(*)(void*)>(reference_base+0xc8b18)(host.data());[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Native edge command failed");
  DjiEdgeCompensationMaskStatistics out;out.mask.width=a.width;out.mask.height=a.height;out.mask.format=PixelFormat::rgba8;out.mask.row_stride=a.width*4;out.mask.pixels.resize(a.width*a.height*4);[t[2] getBytes:out.mask.pixels.data() bytesPerRow:out.mask.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];for(unsigned c=0;c<3;++c){out.columns[c].resize(a.width);std::memcpy(out.columns[c].data(),buffers[c].contents,a.width*4);}return out;
 }
}
Result<DjiEdgeCompensationLightStatistics> nativeLight(ConstImageView a,ConstImageView mask,const std::vector<std::int32_t>& left,const std::vector<std::int32_t>& right,std::int32_t eye){
 if(!a.validate()||!mask.validate()||!hasAlpha(a.format)||mask.format!=PixelFormat::rgba8||a.width!=mask.width||a.height!=mask.height||a.width>1920||a.height>16384||left.size()!=a.width||right.size()!=a.width||(eye!=0&&eye!=1))return Status::error(ErrorCode::invalid_argument,"Invalid edge light inputs");
 for(std::size_t i=0;i<a.width;++i)if(left[i]<0||right[i]<0||left[i]>int(a.height)||right[i]>int(a.height))return Status::error(ErrorCode::invalid_argument,"Invalid edge column count");
 @autoreleasepool {
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Edge light compilation failed");
  auto f=[[lib newFunctionWithName:@"EdgeStatLightInfoShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!q||!pipeline)return fail("Edge light pipeline failed");
  id<MTLTexture> t[2];ConstImageView inputs[]={a,mask};for(unsigned i=0;i<2;++i){auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:inputs[i].format==PixelFormat::bgra8?MTLPixelFormatBGRA8Unorm:MTLPixelFormatRGBA8Unorm width:a.width height:a.height mipmapped:NO];td.storageMode=MTLStorageModeShared;td.usage=MTLTextureUsageShaderRead;t[i]=[[d newTextureWithDescriptor:td]autorelease];if(!t[i])return fail("Edge light texture allocation failed");[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  std::size_t sizes[]={a.width*4,a.width*4,a.width*4,a.width*4,1024*4,32*1920*4};id<MTLBuffer> b[6];for(unsigned i=0;i<6;++i){b[i]=[[d newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared]autorelease];if(!b[i])return fail("Edge light buffer allocation failed");std::memset(b[i].contents,0,sizes[i]);}std::memcpy(b[0].contents,left.data(),sizes[0]);std::memcpy(b[1].contents,right.data(),sizes[1]);
  auto cmd=[q commandBuffer];alignas(16) std::array<unsigned char,0x9500> host{};alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[](auto& bytes,unsigned off,auto value){std::memcpy(bytes.data()+off,&value,sizeof(value));};put(context,0,d);put(context,0x20,q);put(context,0x30,cmd);
  put(host,0x130,context.data());put(host,0x110,int(a.width));put(host,0x9410,pipeline);put(host,0x150,t[1]);put(host,0x1c8,b[0]);put(host,0x1d0,b[1]);
  if(native_dispatch){reinterpret_cast<void(*)(void*,id,id,id,id,id,int)>(reference_base+0xc8d48)(host.data(),t[0],b[2],b[3],b[4],b[5],eye);}
  else {auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:pipeline];for(unsigned i=0;i<2;++i)[enc setTexture:t[i] atIndex:i];for(unsigned i=0;i<6;++i)[enc setBuffer:b[i] offset:0 atIndex:i];[enc setBytes:&eye length:4 atIndex:6];[enc dispatchThreads:MTLSizeMake(a.width,1,1) threadsPerThreadgroup:MTLSizeMake(std::min<std::size_t>(a.width,pipeline.threadExecutionWidth),1,1)];[enc endEncoding];}
  [cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Edge light execution failed");
  DjiEdgeCompensationLightStatistics out;for(unsigned i=0;i<2;++i){out.curves[i].resize(a.width);std::memcpy(out.curves[i].data(),b[i+2].contents,sizes[i+2]);}out.histogram.resize(1024);std::memcpy(out.histogram.data(),b[4].contents,sizes[4]);out.infos.resize(32*1920);std::memcpy(out.infos.data(),b[5].contents,sizes[5]);return out;
 }
}

}
