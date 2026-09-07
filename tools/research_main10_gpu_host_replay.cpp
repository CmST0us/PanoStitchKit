// Compare real P010 GPU SDK routes with complete native renderer captures.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"
#include <CoreVideo/CoreVideo.h>
#include <mach-o/dyld.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <cstring>
#include <stdexcept>
using namespace panostitchkit;
namespace fs=std::filesystem;
void check(bool v,const std::string& m){if(!v)throw std::runtime_error(m);}
void audit(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto n:{"DJI Studio.app","DualStitcher","PanoPreview","libdInfer","libMNN","ml_fis.framework","MltTonalEnhance"})check(p.find(n)==std::string::npos,"Private runtime: "+p);}}
int main(int argc,char**argv)try{
 check(argc==8||argc==9,"Usage: OSV resources P010-root native-capture-prefix frames hp|nn gpu|p010|gpu-prefetch|p010-prefetch [output-width]");
 const unsigned frames=std::stoul(argv[5]);check(frames>=1&&frames<=512,"Invalid frame count");
 const std::string mode=argv[6],route=argv[7];check(mode=="hp"||mode=="nn","Invalid mode");check(route=="gpu"||route=="p010"||route=="gpu-prefetch"||route=="p010-prefetch","Invalid route");const bool prefetch=route.find("prefetch")!=std::string::npos,gpu_route=route.rfind("gpu",0)==0;check(!prefetch||mode=="nn","Prefetch requires ordinary NN");audit();
 auto metadata=readDjiVideoMetadata(argv[1]);check(metadata.ok(),metadata.status().message);
 check(metadata.value().sensor_width&&metadata.value().sensor_height,"Missing dimensions");
 DjiOq101Main10StitcherOptions options;options.input_width=*metadata.value().sensor_width;options.input_height=*metadata.value().sensor_height;options.output_width=argc==9?std::stoul(argv[8]):7680;check(options.output_width==3840||options.output_width==6000||options.output_width==7680,"Invalid output width");options.output_height=options.output_width/2;options.high_precision=mode=="hp";options.ai_backend=DjiOq101Main10AiBackend::source;options.resource_root=fs::absolute(argv[2]).string();options.dji_studio_application="/nonexistent/DJI Studio.app";
 const std::size_t iw=options.input_width,ih=options.input_height,n=iw*ih;
 for(unsigned eye=0;eye<2;++eye)check(fs::file_size(fs::path(argv[3])/("eye"+std::to_string(eye)+".p010"))>=n*3*frames,"Insufficient decoded frames");
 for(unsigned f=0;f<frames;++f)check(fs::file_size(std::string(argv[4])+(f?".frame"+std::to_string(f):""))==options.output_width*options.output_height*8,"Invalid native capture");
 MetalP010Session conversion;check(conversion.initialize().ok(),"P010 session failed");
 VideoToolboxEncoderConfig inputConfig;inputConfig.width=iw;inputConfig.height=ih;inputConfig.average_bitrate=20000000;
 auto inputPool=VideoToolboxHevcEncoder::create(inputConfig);check(inputPool.ok(),"Input pool failed");
 VideoToolboxEncoderConfig outputConfig;outputConfig.width=options.output_width;outputConfig.height=options.output_height;outputConfig.average_bitrate=20000000;
 auto outputPool=VideoToolboxHevcEncoder::create(outputConfig);check(outputPool.ok(),"Output pool failed");
 DjiOq101Main10Stitcher sdk;auto status=sdk.initialize(metadata.value(),options);check(status.ok(),status.message);
 auto load_input=[&](unsigned f){
  auto input=std::make_shared<DjiOq101Main10GpuInput>();input->frame_index=f;
  for(unsigned eye=0;eye<2;++eye){
   std::vector<std::uint16_t> raw(n*3/2);std::ifstream file(fs::path(argv[3])/("eye"+std::to_string(eye)+".p010"),std::ios::binary);file.seekg(f*n*3);file.read(reinterpret_cast<char*>(raw.data()),n*3);check(std::size_t(file.gcount())==n*3,"Truncated input");
   auto buffer=inputPool.value()->allocateInputPixelBuffer();check(buffer.ok(),"Input allocation failed");auto cv=static_cast<CVPixelBufferRef>(buffer.value().nativeHandle());
   check(CVPixelBufferLockBaseAddress(cv,0)==kCVReturnSuccess,"Input lock failed");
   for(unsigned plane=0;plane<2;++plane){auto* dest=static_cast<unsigned char*>(CVPixelBufferGetBaseAddressOfPlane(cv,plane));const auto stride=CVPixelBufferGetBytesPerRowOfPlane(cv,plane);const auto* source=raw.data()+(plane?n:0);for(std::size_t row=0;row<(plane?ih/2:ih);++row)std::memcpy(dest+row*stride,source+row*iw,iw*2);}
   CVPixelBufferUnlockBaseAddress(cv,0);
   auto gpu=conversion.convertP010Bt709LimitedToGpuRgba16Float(buffer.value());check(gpu.ok(),gpu.status().message);(eye?input->master:input->slave)=std::move(gpu).value();
  }
  return input;
 };
 if(prefetch&&frames>=2){
  // Close an in-flight lookahead through a rejected frame and then reset. The
  // already returned output must remain valid independently of SDK lifetime.
  auto first=load_input(0),next=load_input(1);
  auto output=sdk.processGpuFrame(0,first->slave,first->master,next);check(output.ok(),output.status().message);
  auto rejected=sdk.processGpuFrame(2,next->slave,next->master);check(!rejected&&sdk.state()==DjiOq101Main10StitcherState::execution_failed,"Out-of-order lookahead was accepted");
  sdk.reset();auto retained=output.value().panorama.copyToCpu();check(retained.ok(),"Reset invalidated returned GPU output");
  std::vector<std::uint16_t> reference(retained.value().half_bits.size());std::ifstream file(argv[4],std::ios::binary);file.read(reinterpret_cast<char*>(reference.data()),reference.size()*2);check(reference==retained.value().half_bits,"Reset/lookahead changed first output");
  status=sdk.initialize(metadata.value(),options);check(status.ok(),status.message);
 }
 std::size_t total=0,differences=0;
 auto current=load_input(0);
 for(unsigned f=0;f<frames;++f){
  auto next=prefetch&&f+1<frames?load_input(f+1):std::shared_ptr<DjiOq101Main10GpuInput>{};
  auto native=Rgba16FloatImage::allocate(options.output_width,options.output_height);check(native.ok(),"Reference allocation failed");std::ifstream file(std::string(argv[4])+(f?".frame"+std::to_string(f):""),std::ios::binary);file.read(reinterpret_cast<char*>(native.value().half_bits.data()),native.value().half_bits.size()*2);check(std::size_t(file.gcount())==native.value().half_bits.size()*2,"Reference truncated");
  std::size_t words=0,mismatches=0;
  auto compare=[&](const auto& actual,const auto& expected){check(actual.size()==expected.size(),"Output size mismatch");words+=actual.size();for(std::size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i])++mismatches;};
  if(gpu_route){
   auto result=sdk.processGpuFrame(f,current->slave,current->master,next);check(result.ok(),result.status().message);auto cpu=result.value().panorama.copyToCpu();check(cpu.ok(),cpu.status().message);compare(cpu.value().half_bits,native.value().half_bits);
  }else{
   auto result=sdk.processGpuFrameToEncoderP010(f,current->slave,current->master,conversion,*outputPool.value(),next);check(result.ok(),result.status().message);
   auto reference=conversion.convertRgba16FloatToEncoderP010(native.value().view(),*outputPool.value());check(reference.ok(),reference.status().message);
   auto actual=result.value().panorama.copyToP010(),expected=reference.value().copyToP010();check(actual.ok()&&expected.ok(),"P010 readback failed");compare(actual.value().y_plane,expected.value().y_plane);compare(actual.value().uv_plane,expected.value().uv_plane);
  }
  current.reset();current=prefetch?std::move(next):(f+1<frames?load_input(f+1):nullptr);
  total+=words;differences+=mismatches;audit();std::cout<<"frame="<<f<<" mode="<<mode<<" route="<<route<<" words="<<words<<" mismatches="<<mismatches<<" private_libraries=0\n"<<std::flush;
 }
 std::cout<<"total_words="<<total<<" mismatches="<<differences<<" reference="<<(gpu_route?"native-RGBA16Float":"native-RGBA16Float-converted-by-source-P010")<<'\n';return differences?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
