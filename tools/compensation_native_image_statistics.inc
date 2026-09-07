// Research-only reference path. All statistical arithmetic is performed by the
// pinned native functions/kernels, in their original order on one host object.
compensation_frame_fixture::Input nativeImageStatistics(
 const compensation_images_fixture::Input& images,std::uintptr_t base,const char* metallib){
 using namespace panostitchkit;
 @autoreleasepool{
  compensation_frame_fixture::Input in;auto a=images.first.view(),b=images.second.view();const auto& options=images.options;
  const int w=int(a.width),n=int(images.state.centers.size());
  in.blocks.centers=images.state.centers;in.blocks.ends.resize(n);in.blocks.column_blocks.resize(w);in.areas.mismatch.resize(n);in.areas.coverage.resize(n);
  in.gray.means=images.state.current_means;in.gray.similarity.resize(n);in.gray.spread.resize(n);in.gray.peak_mass.resize(n);
  auto d=[MTLCreateSystemDefaultDevice()autorelease];require(d,"Metal unavailable");auto q=[[d newCommandQueue]autorelease];NSError* error=nil;
  auto lib=[[d newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib]] error:&error]autorelease];require(lib&&q,"Native Metal library failed");
  auto histFunction=[[lib newFunctionWithName:@"StatisticsHistPreShader"]autorelease];auto colorFunction=[[lib newFunctionWithName:@"StatisticsYCrCbInfoShader"]autorelease];
  auto histPipeline=[[d newComputePipelineStateWithFunction:histFunction error:&error]autorelease];auto colorPipeline=[[d newComputePipelineStateWithFunction:colorFunction error:&error]autorelease];require(histPipeline&&colorPipeline,"Native pipelines failed");
  alignas(16) std::array<unsigned char,0x6800> host{};alignas(16) std::array<unsigned char,0x200> context{};
  auto put=[&](std::size_t offset,auto value){std::memcpy(host.data()+offset,&value,sizeof(value));};
  auto ctx=[&](std::size_t offset,auto value){std::memcpy(context.data()+offset,&value,sizeof(value));};
  auto command=[[q commandBuffer]retain];ctx(0,d);ctx(0x20,q);ctx(0x30,command);put(0x1e8,context.data());
  put(0x1cc,w);put(0x1c8,n);put(0x1d0,int(a.height));put(0x1e0,int(options.block_width));put(0x188,options.curve_alpha);put(0xac,0.35f);
  put(0xb4,options.masked_threshold);put(0xb0,options.valid_threshold);put(0x6670,histPipeline);put(0x6660,colorPipeline);
  ConstImageView inputs[]={a,b};auto format=a.format==PixelFormat::rgba8?MTLPixelFormatRGBA8Unorm:MTLPixelFormatBGRA8Unorm;
  for(unsigned i=0;i<3;++i){auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:a.width height:a.height mipmapped:NO];desc.storageMode=MTLStorageModeShared;desc.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;auto texture=[[d newTextureWithDescriptor:desc]autorelease];require(texture,"Native texture allocation failed");if(i<2)[texture replaceRegion:MTLRegionMake2D(0,0,a.width,a.height) mipmapLevel:0 withBytes:inputs[i].data bytesPerRow:inputs[i].row_stride];put(0x10+i*8,texture);}
  const std::vector<unsigned> offsets{0x398,0x3a0,0x3a8,0x3b0,0x390,0x478,0x480,0x488,0x490,0x5b8,0x5c0,0x328,0x330,0x338,0x340,0x6630,0x5c8};
  const std::vector<std::size_t> sizes{a.width,a.width,a.width*4,a.width*48,a.width,a.width,a.width,a.width,a.width,64*24,64*24,a.width*4,a.width*4,a.width*4,a.width*4,448,a.width};
  std::vector<id<MTLBuffer>> buffers;for(unsigned i=0;i<offsets.size();++i){auto buffer=[[d newBufferWithLength:sizes[i]*4 options:MTLResourceStorageModeShared]autorelease];require(buffer,"Native buffer allocation failed");std::memset(buffer.contents,0,sizes[i]*4);buffers.push_back(buffer);put(offsets[i],buffer);}
  auto borrow=[&](unsigned offset,std::vector<std::int32_t>& v){put(offset,v.data());put(offset+8,v.data()+v.size());put(offset+16,v.data()+v.size());};
  borrow(0x348,in.blocks.ends);borrow(0x360,in.blocks.centers);put(0x400,in.areas.mismatch.data());put(0x418,in.areas.coverage.data());
  using Vector=std::vector<std::int32_t>;const unsigned slots[]={0x378,0x460,0x3b8,0x3d0,0x3e8};Vector* vectors[5];for(unsigned i=0;i<5;++i)vectors[i]=new(host.data()+slots[i])Vector;
  put(0x498,in.gray.means[0].data());put(0x4b0,in.gray.means[1].data());put(0x190,in.gray.similarity.data());put(0x65d0,in.gray.spread.data());put(0x65e8,in.gray.peak_mass.data());
  auto call=[&](std::uintptr_t offset){reinterpret_cast<void(*)(void*)>(base+offset)(host.data());};
  call(0x3127c);call(0x30bd4);call(0x30298);call(0x316bc);
  std::memcpy(&command,context.data()+0x30,8);[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native color command failed");[command release];
  in.blocks.peak_groups=*vectors[1];in.areas.overlap_valid=*vectors[2];in.gray.classes=*vectors[3];in.areas.initial_flags=*vectors[4];
  // searchValidArea's class buffer is subsequently modified by statGrayInfo.
  for(auto* v:vectors)v->~Vector();
  auto copy=[&](auto& dst,unsigned index){dst.resize(sizes[index]);std::memcpy(dst.data(),buffers[index].contents,sizes[index]*4);};
  for(unsigned eye=0;eye<2;++eye){copy(in.summary.gray[eye],5+eye*2);copy(in.summary.reversed_gray[eye],6+eye*2);copy(in.summary.histogram[eye],9+eye);in.gray.normalized_histogram[eye].resize(n*24);std::memcpy(in.gray.normalized_histogram[eye].data(),host.data()+0x5d0+eye*0x1800,n*24*4);}
  copy(in.color.counts,11);copy(in.color.y,12);copy(in.color.cr,13);copy(in.color.cb,14);std::memcpy(in.gray.metadata.data(),buffers[15].contents,448*4);copy(in.blocks.column_blocks,16);
  in.history=images.state.history;in.render_width=options.render_width;in.include_dsp=options.include_dsp;in.first_frame=images.state.first_frame;in.extent=options.extent;return in;
 }
}
