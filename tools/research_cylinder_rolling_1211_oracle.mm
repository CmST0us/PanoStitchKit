#include "research_temperature_fixture_1211.hpp"
#ifdef PSK_TEMPERATURE_GOLDEN
#define hp_product_fixture hp_temperature_fixture
#include PSK_TEMPERATURE_GOLDEN
#undef hp_product_fixture
#endif
// Direct new-version half Cylinder, independent native vertex/fragment pipeline.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include "../tests/high_precision_product_golden.hpp"
#include "../tests/high_precision_projected_product_golden.hpp"
#include "../tests/high_precision_rolling_fixed_product_golden.hpp"
#include "../tests/high_precision_rolling_fixed_8k_product_golden.hpp"
#include "panostitchkit/p010_bt709.hpp"
#define main cpst_existing_test_main
#include "../tests/test_cylinder_cpst.cpp"
#undef main
#include "panostitchkit/metal_gpu.hpp"
#include "panostitchkit/video_metadata.hpp"
#include "panostitchkit/eis_rotation.hpp"
int main(int argc,char**argv){@autoreleasepool{
 require(argc>=3&&argc<=6,"pano.metallib, OSV and optional native HP capture directory, real P010 directory and output capture directory required");std::ifstream f(argv[1],std::ios::binary);std::vector<char> data{std::istreambuf_iterator<char>(f),{}};unsigned char digest[32];CC_SHA256(data.data(),CC_LONG(data.size()),digest);std::ostringstream sha;for(auto b:digest)sha<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);require(sha.str()=="910f58b8b9c1c207125c2cefd1e845d3f0460eee8f7203647eb7adba1988d25f","Wrong new-version pano");
 auto device=[MTLCreateSystemDefaultDevice()autorelease];auto queue=[[device newCommandQueue]autorelease];NSError* error=nil;auto lib=[[device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error]autorelease];require(lib,"Native library failed");
 auto pd=[[[MTLRenderPipelineDescriptor alloc]init]autorelease];pd.vertexFunction=[[lib newFunctionWithName:@"rectEisCpuCylinderVertexShader"]autorelease];pd.fragmentFunction=[[lib newFunctionWithName:@"rectEisCpuCylinderSamplingShader"]autorelease];pd.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA16Float;auto pipeline=[[device newRenderPipelineStateWithDescriptor:pd error:&error]autorelease];require(pipeline,"Native pipeline failed");
 auto texture=[&](MTLPixelFormat format,unsigned w,unsigned h,const void* bytes,unsigned stride){auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];d.storageMode=MTLStorageModeShared;d.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;auto t=[[device newTextureWithDescriptor:d]autorelease];require(t,"Texture failed");if(bytes)[t replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:bytes bytesPerRow:stride];return t;};
 auto pack=[&](unsigned channels,std::initializer_list<const std::vector<float>*> arrays){auto count=(*arrays.begin())->size();auto n=std::max<std::size_t>(1,count);std::vector<float> values(n*channels);unsigned c=0;for(auto a:arrays){require(a->size()==count,"CPST sizes differ");for(unsigned x=0;x<count;++x)values[x*channels+c]=(*a)[x];++c;}return texture(channels==4?MTLPixelFormatRGBA32Float:MTLPixelFormatRG32Float,n,1,values.data(),n*channels*4);};
 panostitchkit::MetalGpuSession source;require(source.initialize().ok(),"Source Metal failed");std::size_t compared=0,totalMismatches=0;
 auto metadata=panostitchkit::readDjiVideoMetadata(argv[2]);require(metadata.ok()&&metadata.value().calibration&&metadata.value().imu_frames.size()>2,"Missing metadata");
 const bool temperatureFixture=std::getenv("PSK_ORACLE_TEMPERATURE")!=nullptr;
 if(temperatureFixture){
#ifndef PSK_TEMPERATURE_GOLDEN
  throw std::runtime_error("Temperature oracle requires pinned golden header at compile time");
#else
  applyTemperatureFixture1211(metadata.value());
#endif
 }
 panostitchkit::DjiEisCpuTemperatureState temperatureState;
 auto rollingOptions=panostitchkit::makeDjiOq101PanoRollingOptions(*metadata.value().calibration);require(rollingOptions.ok(),"Rolling post rotations failed");
 auto cameras=panostitchkit::makeDjiEisDualCameraParameters(*metadata.value().calibration);require(cameras.ok(),"Calibration failed");
 std::vector<panostitchkit::DjiEisDualCameraCpuMesh> meshes;panostitchkit::DjiEisPanoRollingCpuMeshState state;
 panostitchkit::DjiEisCpuMeshOptions mo;mo.grid_width=240;mo.grid_height=120;mo.sensor_width=*metadata.value().sensor_width;mo.sensor_height=*metadata.value().sensor_height;mo.camera_lens_type=panostitchkit::DjiEisCameraLensType::ftheta_8;mo.pano_lens_type=0;
 for(unsigned frame=0;frame<2;++frame){auto rotations=panostitchkit::buildDjiEisVideoPanoRollingRotations(metadata.value(),metadata.value().imu_frames[frame],rollingOptions.value(),frame?&metadata.value().imu_frames[frame-1]:nullptr,&metadata.value().imu_frames[frame+1]);require(rotations.ok(),"Rotation preparation failed");auto master=cameras.value().master,slave=cameras.value().slave;master.rotations=std::move(rotations.value().master);slave.rotations=std::move(rotations.value().slave);
 if(temperatureFixture){panostitchkit::DjiEisCpuTemperatureFrame tf;tf.frame_index=frame;tf.direction_lock_last_frame_index=0;tf.both_temperature_compensation_enabled=true;tf.master={true,float(40+frame%7)};tf.slave={true,float(35+frame%11)};
 auto effective=panostitchkit::updateDjiEisCpuTemperatures(temperatureState,master.intrinsic,slave.intrinsic,tf);master.effective_sensor_temperature=effective.master;slave.effective_sensor_temperature=effective.slave;}
 auto mesh=panostitchkit::updateDjiEisPanoRollingCpuMesh(state,mo,master,slave,0,0);require(mesh.ok(),"Rolling mesh failed");meshes.push_back(std::move(mesh).value());}
 unsigned captureWidth=3840;
 if(argc>=4){const auto bytes=std::filesystem::file_size(std::filesystem::path(argv[3])/"0-seam.bgra");captureWidth=0;for(unsigned candidate:{3840U,6000U,7680U})if(bytes==std::size_t(candidate)*(candidate/10)*4)captureWidth=candidate;require(captureWidth!=0,"Unsupported native capture geometry");}
 auto sizes=argc>=4?std::vector<std::array<unsigned,2>>{{captureWidth,captureWidth/2}}:std::vector<std::array<unsigned,2>>{{3840,1920},{7680,3840}};
 for(unsigned frame=0;frame<2;++frame)for(auto size:sizes){@autoreleasepool{unsigned w=size[0],h=size[1];unsigned seamH=w>=3840?h/5:h/4;float seamRatio=float(seamH)/h;unsigned iw=mo.sensor_width,ih=mo.sensor_height;const auto& mesh=meshes[frame];auto raw=makeUniformHalf(iw,ih,{0x3266,0x3666,0x38cd,0x3c00});auto master=raw;for(unsigned eye=0;eye<2;++eye){auto& image=eye?master:raw;for(unsigned y=0;y<ih;++y)for(unsigned x=0;x<iw;++x)for(unsigned c=0;c<3;++c)image.half_bits[(y*iw+x)*4+c]=panostitchkit::encodeIeee754Binary16(float((x/7+y/3+c*31+eye*79)%256)/255.f);}
 if(argc>=5){
  for(unsigned eye=0;eye<2;++eye){auto& image=eye?master:raw;const std::size_t n=std::size_t(iw)*ih;std::vector<std::uint16_t> p010(n*3/2);std::ifstream f(std::filesystem::path(argv[4])/("eye"+std::to_string(eye)+".p010"),std::ios::binary);f.seekg(frame*p010.size()*2);f.read(reinterpret_cast<char*>(p010.data()),p010.size()*2);require(std::size_t(f.gcount())==p010.size()*2,"Real P010 input truncated");panostitchkit::ConstP010Bt709LimitedView view{iw,ih,{p010.data(),iw*2,n*2},{p010.data()+n,iw*2,n}};panostitchkit::Rgba16FloatBufferView out{image.half_bits.data(),iw,ih,iw*8,n*8};require(panostitchkit::convertP010Bt709LimitedToRgba16Float(view,out).ok(),"Real P010 conversion failed");}
 }
 auto seam=makeSeam(w,seamH);auto cpst=makeCpstFixture(w);
 for(auto* v:{&cpst.y00,&cpst.cr00,&cpst.cb00,&cpst.y01,&cpst.cr01,&cpst.cb01,&cpst.mean_gray00,&cpst.mean_gray01,&cpst.edge_y_00,&cpst.edge_cr_00,&cpst.edge_cb_00,&cpst.edge_y_01,&cpst.edge_cr_01,&cpst.edge_cb_01})for(unsigned x=8;x<w;++x)(*v)[x]=(*v)[x%8];
 if(argc>=4){
  auto read=[&](const std::string& name,void* target,std::size_t size){std::ifstream f(std::filesystem::path(argv[3])/(std::to_string(frame)+"-"+name),std::ios::binary);std::vector<char> bytes{std::istreambuf_iterator<char>(f),{}};require(bytes.size()==size,"Native HP capture size mismatch: "+name);std::memcpy(target,bytes.data(),size);std::uint64_t hash=14695981039346656037ULL;for(unsigned char b:bytes)hash=(hash^b)*1099511628211ULL;return hash;};
  auto fixtureHash=[&](std::uint64_t baseline,unsigned slot,bool cpst){
#ifdef PSK_TEMPERATURE_GOLDEN
   if(temperatureFixture){require(w==7680,"Temperature fixture width mismatch");return cpst?hp_temperature_fixture::cpst_hashes[slot]:hp_temperature_fixture::hashes[slot];}
#endif
   return baseline;
  };
  require(read("seam.bgra",seam.pixels.data(),seam.pixels.size())==fixtureHash((argc>=5?(std::getenv("PSK_ROLLING_FIXED_HP_CAPTURE")?(w==7680?hp_rolling_fixed_8k_product_fixture::hashes[frame]:hp_rolling_fixed_product_fixture::hashes[frame]):hp_projected_product_fixture::hashes[frame]):hp_product_fixture::hashes[frame]),frame,false),"Native HP seam hash mismatch");
  std::int32_t extents[2];read("extents.i32",extents,sizeof(extents));require(extents[0]>0&&unsigned(extents[0])<=seamH&&extents[1]==0,"Native HP extents invalid");cpst.ext_alpha_h=extents[0];cpst.edge_ext_alpha_h=extents[1];cpst.alpha00.resize(extents[0]);cpst.alpha01.resize(extents[0]);
  const char* keys[]={"y00","cr00","cb00","y01","cr01","cb01","alpha00","alpha01","mean_gray00","mean_gray01"};std::vector<float>* values[]={&cpst.y00,&cpst.cr00,&cpst.cb00,&cpst.y01,&cpst.cr01,&cpst.cb01,&cpst.alpha00,&cpst.alpha01,&cpst.mean_gray00,&cpst.mean_gray01};
  for(unsigned k=0;k<10;++k)require(read(std::string(keys[k])+".f32",values[k]->data(),values[k]->size()*4)==fixtureHash((argc>=5?(std::getenv("PSK_ROLLING_FIXED_HP_CAPTURE")?(w==7680?hp_rolling_fixed_8k_product_fixture::cpst_hashes[frame*10+k]:hp_rolling_fixed_product_fixture::cpst_hashes[frame*10+k]):hp_projected_product_fixture::cpst_hashes[frame*10+k]):hp_product_fixture::cpst_hashes[frame*10+k]),frame*10+k,true),"Native HP CPST hash mismatch");
  // Inactive edge slots still need valid textures; the native HP dictionary has none.
  cpst.edge_y_00.clear();cpst.edge_cr_00.clear();cpst.edge_cb_00.clear();cpst.edge_y_01.clear();cpst.edge_cr_01.clear();cpst.edge_cb_01.clear();cpst.edge_alpha_00.clear();cpst.edge_alpha_01.clear();
 }
 auto t0=texture(MTLPixelFormatRGBA16Float,iw,ih,raw.half_bits.data(),iw*8);auto tm=texture(MTLPixelFormatRGBA16Float,iw,ih,master.half_bits.data(),iw*8);auto ts=texture(MTLPixelFormatBGRA8Unorm,w,seamH,seam.pixels.data(),w*4);auto out=texture(MTLPixelFormatRGBA16Float,w,h,nullptr,0);
 id<MTLTexture> factors[]={pack(4,{&cpst.y00,&cpst.cr00,&cpst.cb00}),pack(4,{&cpst.y01,&cpst.cr01,&cpst.cb01}),pack(2,{&cpst.alpha00,&cpst.alpha01}),pack(2,{&cpst.mean_gray00,&cpst.mean_gray01}),pack(4,{&cpst.edge_y_00,&cpst.edge_cr_00,&cpst.edge_cb_00}),pack(4,{&cpst.edge_y_01,&cpst.edge_cr_01,&cpst.edge_cb_01}),pack(2,{&cpst.edge_alpha_00,&cpst.edge_alpha_01})};
 auto grid=panostitchkit::buildDjiPanoRectCpuGrid(mesh.width,mesh.height);require(grid.ok(),"Grid failed");std::vector<panostitchkit::DjiPanoMeshTexCoord> uv(mesh.width*mesh.height);for(unsigned y=0;y<mesh.height;++y)for(unsigned x=0;x<mesh.width;++x)uv[y*mesh.width+x]={float(double(x)/(mesh.width-1)),float(double(y)/(mesh.height-1))};
 auto makeBuffer=[&](const void* bytes,std::size_t n){return [[device newBufferWithBytes:bytes length:n options:MTLResourceStorageModeShared]autorelease];};auto vb=makeBuffer(grid.value().vertices.data(),grid.value().vertices.size()*sizeof(panostitchkit::DjiPanoMeshVertex));auto masterUv=makeBuffer(mesh.master.data(),mesh.master.size()*sizeof(panostitchkit::DjiPanoMeshTexCoord));auto slaveUv=makeBuffer(mesh.slave.data(),mesh.slave.size()*sizeof(panostitchkit::DjiPanoMeshTexCoord));auto modelUv=makeBuffer(uv.data(),uv.size()*sizeof(panostitchkit::DjiPanoMeshTexCoord));auto ib=makeBuffer(grid.value().indices.data(),grid.value().indices.size()*4);
 auto command=[queue commandBuffer];auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.colorAttachments[0].texture=out;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;auto e=[command renderCommandEncoderWithDescriptor:pass];[e setRenderPipelineState:pipeline];[e setVertexBuffer:vb offset:0 atIndex:0];[e setVertexBuffer:masterUv offset:0 atIndex:1];[e setVertexBuffer:slaveUv offset:0 atIndex:2];[e setVertexBuffer:modelUv offset:0 atIndex:3];[e setFragmentTexture:t0 atIndex:0];[e setFragmentTexture:tm atIndex:1];[e setFragmentTexture:ts atIndex:2];[e setFragmentTexture:factors[0] atIndex:3];for(unsigned k=0;k<7;++k)[e setFragmentTexture:factors[k] atIndex:4+k];
 int control[]={int(ih),0},yes=1,no=0;float ratio=seamRatio,ext=float(cpst.ext_alpha_h)/ih,edge=float(cpst.edge_ext_alpha_h)/ih;[e setFragmentBytes:control length:8 atIndex:0];[e setFragmentBytes:&ratio length:4 atIndex:1];[e setFragmentBytes:&yes length:4 atIndex:2];[e setFragmentBytes:&ext length:4 atIndex:3];[e setFragmentBytes:&edge length:4 atIndex:4];[e setFragmentBytes:&no length:4 atIndex:5];[e setFragmentBytes:&no length:4 atIndex:6];[e drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexCount:grid.value().indices.size() indexType:MTLIndexTypeUInt32 indexBuffer:ib indexBufferOffset:0];[e endEncoding];[command commit];[command waitUntilCompleted];require(command.status==MTLCommandBufferStatusCompleted,"Native render failed");
 std::vector<std::uint16_t> expected(w*h*4);[out getBytes:expected.data() bytesPerRow:w*8 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];panostitchkit::DjiEisCpuCylinderOptions options;options.stitch_width=seamRatio;options.effect_control={int(ih),0};auto actual=source.renderDjiEisCpstCylinderRgba16Float(mesh,raw.view(),master.view(),seam.view(),w,h,cpst,options);require(actual.ok(),"Source cylinder failed");
 if(argc==6){std::filesystem::create_directories(argv[5]);std::ofstream f(std::filesystem::path(argv[5])/(std::to_string(frame)+"-cylinder.rgba16f"),std::ios::binary);f.write(reinterpret_cast<const char*>(expected.data()),expected.size()*2);require(bool(f),"Cylinder capture failed");}
 std::size_t mismatches=0;unsigned minY=h,maxY=0,maxDiff=0;
 for(std::size_t i=0;i<expected.size();++i)if(expected[i]!=actual.value().half_bits[i]){if(mismatches<8)std::cerr<<"frame="<<frame<<" w="<<w<<" x="<<(i/4%w)<<" y="<<(i/4/w)<<" c="<<(i%4)<<" native="<<expected[i]<<" source="<<actual.value().half_bits[i]<<'\n';++mismatches;minY=std::min(minY,unsigned(i/4/w));maxY=std::max(maxY,unsigned(i/4/w));maxDiff=std::max(maxDiff,unsigned(std::abs(int(expected[i])-int(actual.value().half_bits[i]))));}
 totalMismatches+=mismatches;compared+=expected.size();std::cout<<"Rolling frame="<<frame<<" native/source Cylinder "<<w<<'x'<<h<<" mismatches="<<mismatches<<" y_range="<<minY<<":"<<maxY<<" max_word_delta="<<maxDiff<<'\n';
 }}std::cout<<"Native half words="<<compared<<" mismatches="<<totalMismatches<<"\n";return totalMismatches?1:0;
}}
