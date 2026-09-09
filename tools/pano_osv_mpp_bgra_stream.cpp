// Basic-preview bridge: MPP Main10 decode -> GLES P010 conversion/linear
// resize -> CPU BGRA hstack. Not the calibrated/AI panorama render itself.
#include "panostitchkit/mpp_video_decoder.hpp"
#include "panostitchkit/osv_frame_scheduler.hpp"
#include "panostitchkit/gpu_compute.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace panostitchkit;
static void check(Status s){if(!s)throw std::runtime_error(s.message);}
static std::size_t positive(const char* text){std::size_t used=0;std::string s=text;if(s.empty() || s[0]=='-')throw std::runtime_error("Expected positive integer");auto n=std::stoull(s,&used);if(!n || used!=s.size() || n>std::numeric_limits<std::size_t>::max())throw std::runtime_error("Expected positive size_t integer");return n;}
int main(int argc,char** argv)try{
 if(argc!=4)throw std::runtime_error("Usage: pano_osv_mpp_bgra_stream input.OSV eye-size frames (BGRA hstack stdout)");
 const auto eye=positive(argv[2]),limit=positive(argv[3]);if(eye<2 || eye>3840 || eye%2)throw std::runtime_error("Eye size must be even, 2..3840");
 auto opened=OsvDemuxer::open(argv[1]);if(!opened)throw std::runtime_error(opened.status().message);auto demux=std::move(opened).value();
 std::array<std::unique_ptr<MppHevcDecoder>,2> decoders;
 for(unsigned i=0;i<2;++i){const auto& info=demux->info().camera_streams[i];
  if(info.width!=3840 || info.height!=3840 || info.pixel_format!=VideoToolboxPixelFormat::p010_video_range ||
     info.color.primaries!=VideoColorPrimaries::bt709 || info.color.transfer!=VideoTransferFunction::bt709 || info.color.matrix!=VideoYCbCrMatrix::bt709)
   throw std::runtime_error("Basic MPP bridge requires 3840-square BT.709 limited Main10 eyes");
  auto result=MppHevcDecoder::create({info.parameter_sets,info.color,info.pixel_format});if(!result)throw std::runtime_error(result.status().message);decoders[i]=std::move(result).value();
 }
 GpuComputeSession gpu;check(gpu.initialize(GpuComputeBackend::opengl_es));if(gpu.deviceInfo().software_rasterizer)throw std::runtime_error("Software GLES renderer rejected");
 std::cerr<<"decoder=mpp conversion=gles resize=linear output=bgra8 cpu_readback=1 gpu="<<gpu.deviceInfo().device_name<<'\n';
 DjiEisDualCameraCpuMesh mesh;mesh.width=2;mesh.height=2;mesh.master={{0,0},{1,0},{0,1},{1,1}};mesh.slave=mesh.master;
 DjiPanoRectMaskPair masks{{2,2,{255,255,255,255},false},{2,2,{255,255,255,255},false}};
 OsvDualCameraFrameScheduler scheduler;std::array<std::size_t,2> submitted{};std::vector<std::uint8_t> output(eye*eye*8);
 auto consume=[&](){while(true){auto result=scheduler.popReady();if(!result)throw std::runtime_error(result.status().message);if(!result.value())break;
  const auto& pair=*result.value();const DecodedVideoFrame* frames[]={&pair.camera01_slave,&pair.camera00_master};std::array<ConstP010Bt709LimitedView,2> views;
  for(unsigned i=0;i<2;++i){if(!frames[i]->p010_frame)throw std::runtime_error("MPP did not return CPU P010");const auto& f=*frames[i]->p010_frame;
   views[i]={f.width,f.height,{f.y_plane.data(),std::size_t(f.width)*2,f.y_plane.size()*2},{f.uv_plane.data(),std::size_t(f.width)*2,f.uv_plane.size()*2}};
  }
  // Identity UVs, all-opaque masks: upper is original video 0, lower video 1.
  // Full-resolution half textures remain on GPU until this resized readback.
  auto rendered=gpu.renderPanoRectP010Bt709LimitedRows(mesh,masks,eye,eye,0,eye,views[1],views[0]);
  if(!rendered)throw std::runtime_error(rendered.status().message);
  const auto& a=rendered.value().upper;const auto& b=rendered.value().lower;
  if(a.width!=eye || b.width!=eye || a.height!=eye || b.height!=eye || a.format!=PixelFormat::bgra8 || b.format!=PixelFormat::bgra8)throw std::runtime_error("GLES returned unexpected BGRA layout");
  for(std::size_t y=0;y<eye;++y){std::memcpy(output.data()+y*eye*8,a.pixels.data()+y*a.row_stride,eye*4);std::memcpy(output.data()+y*eye*8+eye*4,b.pixels.data()+y*b.row_stride,eye*4);}
  std::cout.write(reinterpret_cast<const char*>(output.data()),output.size());if(!std::cout)throw std::runtime_error("Output pipe closed");
 }};
 auto push=[&](unsigned i,std::vector<DecodedVideoFrame>& frames){for(auto& frame:frames)check(scheduler.pushDecodedFrame(demux->info().camera_streams[i].camera,std::move(frame)));consume();if(scheduler.pendingDecodedFrameCount()>48)throw std::runtime_error("Frame queue limit exceeded");};
 while(submitted[0]<limit || submitted[1]<limit){auto read=demux->readPacket();if(!read)throw std::runtime_error(read.status().message);if(!read.value())throw std::runtime_error("Input ended before requested frame count");
  const auto* packet=std::get_if<OsvCameraVideoPacket>(&*read.value());if(!packet)continue;unsigned i=packet->camera==OsvCamera::camera01_slave?0:1;if(submitted[i]==limit)continue;
  check(scheduler.registerSubmittedFrame(packet->camera,packet->sample.pts));++submitted[i];std::vector<DecodedVideoFrame> frames;check(decoders[i]->decode(packet->sample,frames));push(i,frames);
 }
 for(unsigned i=0;i<2;++i)check(scheduler.endInput(demux->info().camera_streams[i].camera));
 for(unsigned i=0;i<2;++i){std::vector<DecodedVideoFrame> frames;check(decoders[i]->finish(frames));push(i,frames);}
 check(scheduler.finish());if(scheduler.emittedPairCount()!=limit)throw std::runtime_error("Decoded pair count mismatch");
 std::cout.flush();if(!std::cout)throw std::runtime_error("Output flush failed");
 std::cerr<<"decoded_pairs="<<limit<<" eos=both\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
