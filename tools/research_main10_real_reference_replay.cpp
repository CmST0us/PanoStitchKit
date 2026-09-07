// Replay decoded P010 through the public source SDK against supplied captures.
// References may come from the complete native host or composed native stages;
// capture provenance must be recorded separately. Capture-only is not parity.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include "panostitchkit/p010_bt709.hpp"
#include "research_temperature_fixture_1211.hpp"
#include <mach-o/dyld.h>
#include "research_sequence_digest.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace panostitchkit;
namespace fs=std::filesystem;
void check(bool b,const std::string& m){if(!b)throw std::runtime_error(m);}
void audit(){for(unsigned i=0;i<_dyld_image_count();++i){std::string path=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","DualStitcher","PanoPreview","libdInfer","libMNN","ml_fis.framework","MltTonalEnhance"})check(path.find(name)==std::string::npos,"Private runtime: "+path);}}
int main(int argc,char**argv)try{
 check(argc==5||argc==6,"Usage: OSV resource-root P010-directory reference-directory [panorama-width]");audit();
 auto metadata=readDjiVideoMetadata(argv[1]);check(metadata.ok(),metadata.status().message);check(metadata.value().sensor_width&&metadata.value().sensor_height,"Sensor dimensions missing");
 if(std::getenv("PSK_ORACLE_TEMPERATURE"))applyTemperatureFixture1211(metadata.value());
 const bool capture_only=std::getenv("PSK_SDK_CAPTURE_ONLY")!=nullptr;check(!capture_only||std::getenv("PSK_SDK_CAPTURE")||std::getenv("PSK_SEQUENCE_DIGEST"),"Capture-only mode requires destination");
 const unsigned frame_count=std::getenv("PSK_REFERENCE_FRAME_COUNT")?std::stoul(std::getenv("PSK_REFERENCE_FRAME_COUNT")):2;check(frame_count>=1&&frame_count<=100000,"Expected 1..100000 frames");
 DjiOq101Main10StitcherOptions options;options.input_width=*metadata.value().sensor_width;options.input_height=*metadata.value().sensor_height;options.output_width=argc==6?std::stoul(argv[5]):3840;check(options.output_width==3840||options.output_width==6000||options.output_width==7680,"Unsupported panorama width");options.output_height=options.output_width/2;options.high_precision=std::getenv("PSK_ORDINARY_AI")==nullptr;options.ai_backend=DjiOq101Main10AiBackend::source;options.resource_root=fs::absolute(argv[2]).string();options.dji_studio_application="/nonexistent/DJI Studio.app";
 // Validate all file boundaries before the expensive model initialization.
 for(unsigned index=0;index<2;++index){
  if(!std::getenv("PSK_STREAM_INPUT"))check(fs::file_size(fs::path(argv[3])/("eye"+std::to_string(index)+".p010"))>=options.input_width*options.input_height*3*frame_count,"Insufficient P010 frames");

 }
 if(!capture_only)for(unsigned index=0;index<frame_count;++index)check(fs::file_size(fs::path(argv[4])/(std::to_string(index)+"-final.rgba16f"))==options.output_width*options.output_height*8,"Reference file size mismatch");
 DjiOq101Main10Stitcher sdk;auto status=sdk.initialize(metadata.value(),options);check(status.ok(),status.message);std::size_t compared=0,total=0;
 std::ofstream digests;if(const char* path=std::getenv("PSK_SEQUENCE_DIGEST")){digests.open(path);check(bool(digests),"Cannot open digest manifest");}
 std::array<std::ifstream,2> streams;for(unsigned eye=0;eye<2;++eye){streams[eye].open(fs::path(argv[3])/("eye"+std::to_string(eye)+".p010"),std::ios::binary);check(bool(streams[eye]),"Cannot open P010 stream");}
 for(unsigned frame=0;frame<frame_count;++frame){
  std::array<Rgba16FloatImage,2> inputs;
  for(unsigned eye=0;eye<2;++eye){const std::size_t iw=options.input_width,ih=options.input_height,n=iw*ih;std::vector<std::uint16_t> p010(n*3/2);auto& file=streams[eye];file.read(reinterpret_cast<char*>(p010.data()),p010.size()*2);check(std::size_t(file.gcount())==p010.size()*2,"P010 truncated");sequenceDigest(digests,"input",frame,eye,p010.data(),p010.size()*2);auto allocated=Rgba16FloatImage::allocate(iw,ih);check(allocated.ok(),"Input allocation failed");inputs[eye]=std::move(allocated).value();ConstP010Bt709LimitedView view{iw,ih,{p010.data(),iw*2,n*2},{p010.data()+n,iw*2,n}};Rgba16FloatBufferView out{inputs[eye].half_bits.data(),iw,ih,iw*8,n*8};check(convertP010Bt709LimitedToRgba16Float(view,out).ok(),"P010 conversion failed");}
  auto result=sdk.processFrame(frame,inputs[0].view(),inputs[1].view());check(result.ok(),result.status().message);
  const auto& actual=result.value().panorama.half_bits;
  sequenceDigest(digests,"output",frame,-1,actual.data(),actual.size()*2);
  if(const char* destination=std::getenv("PSK_SDK_CAPTURE");destination&&sequenceCaptureFrame(frame)){
   fs::create_directories(destination);std::ofstream capture(fs::path(destination)/(std::to_string(frame)+"-final.rgba16f"),std::ios::binary);
   capture.write(reinterpret_cast<const char*>(actual.data()),actual.size()*2);check(bool(capture),"SDK capture failed");
  }
  if(capture_only){audit();std::cout<<"frame="<<frame<<" captured_half_words="<<actual.size()<<" reference=not_compared private_libraries=0\n"<<std::flush;continue;}
  std::vector<std::uint16_t> expected(actual.size());std::ifstream file(fs::path(argv[4])/(std::to_string(frame)+"-final.rgba16f"),std::ios::binary);file.read(reinterpret_cast<char*>(expected.data()),expected.size()*2);check(std::size_t(file.gcount())==expected.size()*2&&file.peek()==EOF,"Reference size mismatch");
  std::size_t mismatch=0;for(std::size_t i=0;i<actual.size();++i)if(actual[i]!=expected[i]){if(mismatch<8)std::cerr<<"frame="<<frame<<" index="<<i<<" native="<<expected[i]<<" sdk="<<actual[i]<<'\n';++mismatch;}
  compared+=actual.size();total+=mismatch;audit();std::cout<<"frame="<<frame<<" half_words="<<actual.size()<<" mismatches="<<mismatch<<" private_libraries=0\n"<<std::flush;
 }
 if(std::getenv("PSK_STREAM_INPUT"))for(auto& file:streams)check(file.peek()==EOF,"Unexpected extra streamed frames");
 if(capture_only){std::cout<<"capture_completed frames="<<frame_count<<" parity=not_checked\n";return 0;}
 std::cout<<"total_half_words="<<compared<<" mismatches="<<total<<" private_libraries=0\n";return total?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
