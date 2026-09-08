#import <MetalKit/MetalKit.h>
#include "research_temperature_fixture_1211.hpp"
// Pinned native PanoRect versus SDK: decoded P010, real rolling metadata.
// Mesh and mask inputs are shared; this does not prove native mesh generation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include "panostitchkit/video_metadata.hpp"
#include "panostitchkit/eis_rotation.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
namespace fs=std::filesystem;
using namespace panostitchkit;
void check(bool b,const std::string& m){if(!b)throw std::runtime_error(m);}
int main(int argc,char**argv)try{@autoreleasepool{
 check(argc==6||argc==7,"Usage: pano.metallib OSV resources decoded-p010-directory capture-directory [panorama-width]");
 std::ifstream file(argv[1],std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(file),{}};unsigned char digest[32];CC_SHA256(bytes.data(),CC_LONG(bytes.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);check(sha.str()=="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f","Wrong native version");
 auto metadata=readDjiVideoMetadata(argv[2]);check(metadata.ok()&&metadata.value().calibration.has_value()&&metadata.value().sensor_width&&metadata.value().sensor_height&&metadata.value().imu_frames.size()>=3,"Metadata missing");
 const char* nativeTemperatureMesh=std::getenv("PSK_TEMPERATURE_NATIVE_MESH");
 if(nativeTemperatureMesh)applyTemperatureFixture1211(metadata.value());
 DjiEisCpuTemperatureState temperatureState;
 const bool oq102=metadata.value().product_schema=="oq102";
 auto rollingOptions=oq102?makeDjiOq102PanoRollingOptions(*metadata.value().calibration):makeDjiOq101PanoRollingOptions(*metadata.value().calibration);check(rollingOptions.ok(),"Rolling post rotations failed");
 auto cameras=makeDjiEisDualCameraParameters(*metadata.value().calibration);check(cameras.ok(),"Cameras failed");
 auto masks=oq102?loadDjiStudio102PanoRectMasks1211(argv[3]):loadDjiStudio101PanoRectMasks1145(argv[3]);check(masks.ok(),"Masks failed: "+masks.status().message);
 auto device=[MTLCreateSystemDefaultDevice()autorelease];auto queue=[[device newCommandQueue]autorelease];NSError* error=nil;
 auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error]autorelease];check(lib,"Library failed");
 auto pd=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];pd.vertexFunction=[[lib newFunctionWithName:@"rectEisCpuSeamVertexShader"]autorelease];pd.fragmentFunction=[[lib newFunctionWithName:@"rectEisCpuMaskSamplingShader"]autorelease];for(unsigned i=0;i<2;++i)pd.colorAttachments[i].pixelFormat=MTLPixelFormatBGRA8Unorm;
 auto pipeline=[[device newRenderPipelineStateWithDescriptor:pd error:&error]autorelease];check(pipeline,"Native pipeline failed");
 auto tex=[&](MTLPixelFormat format,unsigned w,unsigned h,const void* data,unsigned stride){auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;auto t=[[device newTextureWithDescriptor:d]autorelease];check(t,"Texture allocation failed");if(data)[t replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:data bytesPerRow:stride];return t;};
 // Diagnostic for the full-host PNG fallback, whose loader disables sRGB.
 const bool linearMask=oq102||std::getenv("PSK_NATIVE_LINEAR_MASK")!=nullptr;
 std::cout<<"native_derived_mask_format="<<(linearMask?"BGRA8Unorm":"BGRA8Unorm_sRGB")<<"\n";
 auto masktex=[&](const DjiPanoRectSrgbMask& mask){std::vector<unsigned char> data(mask.width*mask.height*4);for(std::size_t i=0;i<mask.encoded_red.size();++i){for(unsigned c=0;c<3;++c)data[i*4+c]=mask.encoded_red[i];data[i*4+3]=255;}return tex(linearMask?MTLPixelFormatBGRA8Unorm:MTLPixelFormatBGRA8Unorm_sRGB,mask.width,mask.height,data.data(),mask.width*4);};
 id<MTLTexture> mask0=masktex(masks.value().camera_0_master),mask1=masktex(masks.value().camera_1_slave);
 if(std::getenv("PSK_NATIVE_PNG_MASK")){
  auto loader=[[[MTKTextureLoader alloc]initWithDevice:device]autorelease];
  auto loadMask=[&](unsigned eye){
   auto path=fs::path(argv[3])/"Stitcher-Mac.bundle/case_00/masks/default"/(eye?"mask_01.png":"mask_00.png");
   NSError* maskError=nil;
   auto texture=[[loader newTextureWithContentsOfURL:[NSURL fileURLWithPath:@(path.c_str())]
    options:@{MTKTextureLoaderOptionSRGB:@NO, MTKTextureLoaderOptionTextureUsage:@1,
              MTKTextureLoaderOptionTextureStorageMode:@0} error:&maskError]autorelease];
   check(texture,"Native PNG mask loading failed");return texture;
  };
  mask0=loadMask(0);mask1=loadMask(1);
  std::cout<<"native_mask_input=PNG native_mask_pixel_format="<<[mask0 pixelFormat]<<'\n';
 }
 if(std::getenv("PSK_NATIVE_SWAP_MASKS"))std::swap(mask0,mask1);
 DjiEisCpuMeshOptions mo;mo.grid_width=240;mo.grid_height=120;mo.sensor_width=*metadata.value().sensor_width;mo.sensor_height=*metadata.value().sensor_height;mo.camera_lens_type=DjiEisCameraLensType::ftheta_8;mo.pano_lens_type=0;
 DjiEisPanoRollingCpuMeshState state;MetalGpuSession source;check(source.initialize().ok(),"SDK Metal failed");fs::create_directories(argv[5]);
 const unsigned w=argc==7?std::stoul(argv[6]):3840;check(w==3840||w==6000||w==7680,"Unsupported research width");const unsigned h=w/2,rows=w/10,first=(h-rows)/2;
 std::size_t compared=0,mismatches=0;
 for(unsigned frame=0;frame<2;++frame){@autoreleasepool{
  auto rotations=buildDjiEisVideoPanoRollingRotations(metadata.value(),metadata.value().imu_frames[frame],rollingOptions.value(),frame?&metadata.value().imu_frames[frame-1]:nullptr,&metadata.value().imu_frames[frame+1]);check(rotations.ok(),"Rolling rotations failed");
  auto master=cameras.value().master,slave=cameras.value().slave;master.rotations=std::move(rotations.value().master);slave.rotations=std::move(rotations.value().slave);
  if(nativeTemperatureMesh){
   DjiEisCpuTemperatureFrame tf;tf.frame_index=frame;tf.direction_lock_last_frame_index=0;tf.both_temperature_compensation_enabled=true;
   auto slaveTimeline=VideoTemperatureTimeline::fromMetadata(metadata.value(),metadata.value().metadata_track_indices[0]);
   auto masterTimeline=VideoTemperatureTimeline::fromMetadata(metadata.value(),metadata.value().metadata_track_indices[1]);
   check(slaveTimeline&&masterTimeline,"Temperature timeline failed");
   tf.slave={slaveTimeline.value().valid(),slaveTimeline.value().atIndex(frame)};
   tf.master={masterTimeline.value().valid(),masterTimeline.value().atIndex(frame)};
   auto effective=updateDjiEisCpuTemperatures(temperatureState,master.intrinsic,slave.intrinsic,tf);
   master.effective_sensor_temperature=effective.master;slave.effective_sensor_temperature=effective.slave;
  }
  auto mesh=updateDjiEisPanoRollingCpuMesh(state,mo,master,slave,0,0);check(mesh.ok(),"Rolling mesh failed");
  // OSV video stream 0 is camera01/slave; stream 1 is camera00/master.
  std::array<Rgba16FloatImage,2> images;
  for(unsigned eye=0;eye<2;++eye){const std::size_t iw=mo.sensor_width,ih=mo.sensor_height,n=iw*ih;std::vector<std::uint16_t> p010(n*3/2);std::ifstream input(fs::path(argv[4])/("eye"+std::to_string(oq102?eye:1U-eye)+".p010"),std::ios::binary);input.seekg(frame*p010.size()*2);input.read(reinterpret_cast<char*>(p010.data()),p010.size()*2);check(std::size_t(input.gcount())==p010.size()*2,"P010 input truncated");auto allocated=Rgba16FloatImage::allocate(iw,ih);check(allocated.ok(),"Image allocation failed");images[eye]=std::move(allocated).value();ConstP010Bt709LimitedView view{iw,ih,{p010.data(),iw*2,n*2},{p010.data()+n,iw*2,n}};Rgba16FloatBufferView out{images[eye].half_bits.data(),iw,ih,iw*8,n*8};check(convertP010Bt709LimitedToRgba16Float(view,out).ok(),"P010 conversion failed");}
  auto sourceMasks=masks.value();
  if(std::getenv("PSK_SOURCE_HOST_MASK_CONTRACT")){
   auto loaded=loadDjiStudio101PanoRectMasks1211(argv[3]);check(loaded.ok(),"Source 1.2.11 masks failed");
   sourceMasks=std::move(loaded).value();
  }
  std::cout<<"source_mask_srgb="<<sourceMasks.camera_0_master.srgb_sampling<<" source_host_binding="<<(std::getenv("PSK_SOURCE_HOST_MASK_CONTRACT")!=nullptr)<<'\n';
  auto actual=source.renderDjiPanoRectBgra8Rows(mesh.value(),sourceMasks,w,h,first,rows,images[0].view(),images[1].view());check(actual.ok(),"SDK PanoRect failed");
  auto referenceMesh=mesh.value();
  if(nativeTemperatureMesh){
   for(unsigned eye=0;eye<2;++eye){auto& uv=eye?referenceMesh.master:referenceMesh.slave;
    std::ifstream native(fs::path(nativeTemperatureMesh)/(std::to_string(frame)+(eye?"-master.uv":"-slave.uv")),std::ios::binary);
    const auto size=uv.size()*sizeof(DjiPanoMeshTexCoord);std::vector<char> bytes{std::istreambuf_iterator<char>(native),{}};
    check(bytes.size()==size,"Native temperature mesh capture size mismatch");
    check(std::memcmp(bytes.data(),uv.data(),size)==0,"Native temperature mesh differs from source");
    std::memcpy(uv.data(),bytes.data(),size);
   }
  }
  auto grid=buildDjiPanoRectCpuGrid(mesh.value().width,mesh.value().height);check(grid.ok(),"Grid failed");
  auto buffer=[&](const void* p,std::size_t n){return [[device newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]autorelease];};
  auto vb=buffer(grid.value().vertices.data(),grid.value().vertices.size()*sizeof(DjiPanoMeshVertex));auto uv0=buffer(referenceMesh.master.data(),referenceMesh.master.size()*sizeof(DjiPanoMeshTexCoord));auto uv1=buffer(referenceMesh.slave.data(),referenceMesh.slave.size()*sizeof(DjiPanoMeshTexCoord));auto ib=buffer(grid.value().indices.data(),grid.value().indices.size()*4);
  id<MTLTexture> inputs[2],outputs[2];for(unsigned eye=0;eye<2;++eye){inputs[eye]=tex(MTLPixelFormatRGBA16Float,mo.sensor_width,mo.sensor_height,images[eye].half_bits.data(),mo.sensor_width*8);outputs[eye]=tex(MTLPixelFormatBGRA8Unorm,w,rows,nullptr,0);}
  auto command=[queue commandBuffer];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];for(unsigned eye=0;eye<2;++eye){pass.colorAttachments[eye].texture=outputs[eye];pass.colorAttachments[eye].loadAction=MTLLoadActionClear;pass.colorAttachments[eye].storeAction=MTLStoreActionStore;}
  auto encoder=[command renderCommandEncoderWithDescriptor:pass];[encoder setRenderPipelineState:pipeline];[encoder setViewport:MTLViewport{0,-double(first),double(w),double(h),0,1}];[encoder setVertexBuffer:vb offset:0 atIndex:0];[encoder setVertexBuffer:uv0 offset:0 atIndex:1];[encoder setVertexBuffer:uv1 offset:0 atIndex:2];float overlap=1;int control[]={int(mo.sensor_height),0},track=std::getenv("PSK_NATIVE_PRODUCT_TRACK")?1:0;[encoder setVertexBytes:&overlap length:4 atIndex:3];[encoder setFragmentBytes:control length:8 atIndex:0];[encoder setFragmentBytes:&track length:4 atIndex:1];[encoder setFragmentTexture:inputs[0] atIndex:0];[encoder setFragmentTexture:inputs[1] atIndex:1];[encoder setFragmentTexture:mask0 atIndex:2];[encoder setFragmentTexture:mask1 atIndex:3];[encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexCount:grid.value().indices.size() indexType:MTLIndexTypeUInt32 indexBuffer:ib indexBufferOffset:0];[encoder endEncoding];[command commit];[command waitUntilCompleted];check(command.status==MTLCommandBufferStatusCompleted,"Native render failed");
  // Native MRT 0 is master/lower; SDK pair order is slave/upper first.
  for(unsigned eye=0;eye<2;++eye){std::vector<unsigned char> expected(w*rows*4);[outputs[1-eye]getBytes:expected.data() bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,rows) mipmapLevel:0];const auto& got=eye?actual.value().lower.pixels:actual.value().upper.pixels;check(got.size()==expected.size(),"Output shape mismatch");std::size_t count=0;for(std::size_t i=0;i<got.size();++i)if(got[i]!=expected[i])++count;mismatches+=count;compared+=got.size();std::ofstream capture(fs::path(argv[5])/(std::to_string(frame)+"-eye"+std::to_string(eye)+".bgra"),std::ios::binary);capture.write(reinterpret_cast<char*>(expected.data()),expected.size());check(bool(capture),"Capture failed");std::cout<<"frame="<<frame<<" eye="<<eye<<" native/source PanoRect bytes="<<got.size()<<" mismatches="<<count<<'\n';}
 }}std::cout<<"total_bytes="<<compared<<" mismatches="<<mismatches<<'\n';return mismatches?1:0;
}}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
