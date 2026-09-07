// Research-only original 1.2.11 fused shader. Requires reference_path and fail.
namespace panostitchkit {
Result<Image> nativeCompensatedBlend(ConstImageView a,ConstImageView b,
 const DjiWarpedMaskBoundaries& bounds,const std::vector<std::int32_t>& seam,const DjiAiCompensation& c,std::int32_t device_type){
 if(!a.validate()||!b.validate()||a.width!=b.width||a.height!=b.height||a.format!=b.format||!hasAlpha(a.format)||a.width>16384||a.height>16384||bounds.imageL_last_valid_row.size()!=a.width||bounds.imageR_first_valid_row.size()!=a.width||seam.size()!=a.width)
  return Status::error(ErrorCode::invalid_argument,"Invalid seam blend images or column buffers");
 const std::vector<std::int32_t>* data[]={&bounds.imageL_last_valid_row,&bounds.imageR_first_valid_row,&seam};
 // The right boundary may equal height when its bottom pixel is invalid.
 for(unsigned i=0;i<3;++i)for(auto y:*data[i])if(y<0||y>static_cast<int>(a.height)-(i==1?0:1))return Status::error(ErrorCode::out_of_bounds,"Seam blend row outside image");
 if(device_type!=1&&device_type!=2)return Status::error(ErrorCode::invalid_argument,"Invalid compensation device type");
 if(static_cast<unsigned>(float(a.height)*0.5f+float(a.width)*0.019f)==0)return Status::error(ErrorCode::invalid_argument,"Zero compensation height");
 const std::vector<float>* gains[]={&c.vertical_alpha[0],&c.vertical_alpha[1],&c.horizontal_factors[0],&c.horizontal_factors[1],&c.edge_gains[0],&c.edge_gains[1]};
 for(unsigned i=0;i<6;++i){if(gains[i]->size()!=(i<2?a.height:a.width*(i<4?4:3)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation buffer size");for(float v:*gains[i])if(!std::isfinite(v)||(i<2&&(v<0||v>1)))return Status::error(ErrorCode::invalid_argument,"Invalid compensation value");}
 @autoreleasepool{
  auto d=[MTLCreateSystemDefaultDevice()autorelease];if(!d)return fail("Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError*e=nil;
  auto options=[[[MTLCompileOptions alloc]init]autorelease];options.languageVersion=MTLLanguageVersion2_2;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:reference_path]] error:&e]autorelease];if(!lib)return fail("Blend compilation failed");auto f=[[lib newFunctionWithName:@"AiCompensateAndSeamBlendShader"]autorelease];auto pipeline=[[d newComputePipelineStateWithFunction:f error:&e]autorelease];if(!pipeline||!q)return fail("Blend pipeline failed");
  auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;id<MTLTexture> t[3];id<MTLBuffer> buffers[3];ConstImageView inputs[]={a,b};
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;t[i]=[[d newTextureWithDescriptor:desc]autorelease];buffers[i]=[[d newBufferWithBytes:data[i]->data() length:a.width*4 options:MTLResourceStorageModeShared]autorelease];if(!t[i]||!buffers[i])return fail("Blend allocation failed");if(i<2)[t[i] replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];}
  auto cmd=[q commandBuffer];auto enc=[cmd computeCommandEncoder];if(!enc)return fail("Blend command failed");[enc setComputePipelineState:pipeline];for(unsigned i=0;i<3;++i){[enc setTexture:t[i] atIndex:i];[enc setBuffer:buffers[i] offset:0 atIndex:i+7];}[enc setBytes:&device_type length:4 atIndex:6];for(unsigned i=0;i<6;++i){auto gain=[[d newBufferWithBytes:gains[i]->data() length:gains[i]->size()*4 options:MTLResourceStorageModeShared]autorelease];if(!gain)return fail("Compensation allocation failed");[enc setBuffer:gain offset:0 atIndex:i];}[enc dispatchThreads:MTLSizeMake(a.width,a.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];[enc endEncoding];[cmd commit];[cmd waitUntilCompleted];if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("Blend execution failed");Image result;result.width=a.width;result.height=a.height;result.row_stride=a.width*4;result.format=a.format;result.pixels.resize(a.width*a.height*4);[t[2] getBytes:result.pixels.data() bytesPerRow:result.row_stride fromRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0];return result;
 }
}

}
