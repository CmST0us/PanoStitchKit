// Source-only integration probe: real OQ101 metadata, synthetic raw half images.
#include "panostitchkit/oq101_main10_stitcher.hpp"
#include <mach-o/dyld.h>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include "panostitchkit/metal_p010.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"
void require(bool b,const char* m){if(!b)throw std::runtime_error(m);}
void noPrivate(){for(unsigned i=0;i<_dyld_image_count();++i){std::string p=_dyld_get_image_name(i);for(auto name:{"DJI Studio.app","DualStitcher.framework","PanoPreview","libdInfer","libMNN","ml_fis.framework","openmcv2.framework"})require(p.find(name)==std::string::npos,"Private runtime loaded");}}
int main(int argc,char** argv)try{using namespace panostitchkit;require(argc==3||argc==4,"OSV and absolute 1.2.11 resource root required; optional output width");noPrivate();auto metadata=readDjiVideoMetadata(argv[1]);if(!metadata)throw std::runtime_error(metadata.status().message);
 DjiOq101Main10StitcherOptions options;options.input_width=*metadata.value().sensor_width;options.input_height=*metadata.value().sensor_height;options.output_width=argc==4?std::stoul(argv[3]):960;options.output_height=options.output_width/2;options.ai_backend=DjiOq101Main10AiBackend::source;options.resource_root=argv[2];options.dji_studio_application="/nonexistent/DJI Studio.app";
 DjiOq101Main10Stitcher stitcher;auto status=stitcher.initialize(metadata.value(),options);if(!status)throw std::runtime_error(status.message);
 auto a=Rgba16FloatImage::allocate(options.input_width,options.input_height),b=Rgba16FloatImage::allocate(options.input_width,options.input_height);require(a.ok()&&b.ok(),"Raw allocation failed");
 for(unsigned eye=0;eye<2;++eye){auto& im=eye?b.value():a.value();for(std::size_t y=0;y<im.height;++y)for(std::size_t x=0;x<im.width;++x)for(unsigned c=0;c<4;++c)im.half_bits[(y*im.width+x)*4+c]=encodeIeee754Binary16(c==3?1.f:float(32+(x/17+y/31+c*23+eye*7)%180)/255.f);}

 MetalP010Session conversion;require(conversion.initialize().ok(),"P010 initialization failed");
 VideoToolboxEncoderConfig inConfig;inConfig.width=options.input_width;inConfig.height=options.input_height;inConfig.average_bitrate=20000000;
 auto inputEncoder=VideoToolboxHevcEncoder::create(inConfig);require(inputEncoder.ok(),"Input pool initialization failed");
 auto inputA=conversion.convertRgba16FloatToEncoderP010(a.value().view(),*inputEncoder.value()),inputB=conversion.convertRgba16FloatToEncoderP010(b.value().view(),*inputEncoder.value());require(inputA.ok()&&inputB.ok(),"Input P010 allocation failed");
 auto gpuA=conversion.convertP010Bt709LimitedToGpuRgba16Float(inputA.value()),gpuB=conversion.convertP010Bt709LimitedToGpuRgba16Float(inputB.value());require(gpuA.ok()&&gpuB.ok(),"P010 GPU decode failed");
 a=gpuA.value().copyToCpu();b=gpuB.value().copyToCpu();require(a.ok()&&b.ok(),"Reference input capture failed");
 DjiOq101Main10Stitcher gpuStitcher,encoderStitcher;require(gpuStitcher.initialize(metadata.value(),options).ok()&&encoderStitcher.initialize(metadata.value(),options).ok(),"GPU stitcher initialization failed");
 VideoToolboxEncoderConfig config;config.width=options.output_width;config.height=options.output_height;config.average_bitrate=20000000;
 auto encoder=VideoToolboxHevcEncoder::create(config);require(encoder.ok(),"Output pool initialization failed");
 for(unsigned frame=0;frame<2;++frame){
  auto cpu=stitcher.processFrame(frame,a.value().view(),b.value().view());if(!cpu)throw std::runtime_error(cpu.status().message);
  auto gpu=gpuStitcher.processGpuFrame(frame,gpuA.value(),gpuB.value());if(!gpu)throw std::runtime_error(gpu.status().message);
  auto captured=gpu.value().panorama.copyToCpu();require(captured.ok()&&captured.value().half_bits==cpu.value().panorama.half_bits,"GPU input/output differs from source CPU-image route");
  auto encoded=encoderStitcher.processGpuFrameToEncoderP010(frame,gpuA.value(),gpuB.value(),conversion,*encoder.value());if(!encoded)throw std::runtime_error(encoded.status().message);
  auto reference=conversion.convertRgba16FloatToEncoderP010(cpu.value().panorama.view(),*encoder.value());require(reference.ok(),"Reference P010 conversion failed");
  auto actualPixels=encoded.value().panorama.copyToP010(),expectedPixels=reference.value().copyToP010();require(actualPixels.ok()&&expectedPixels.ok()&&actualPixels.value().y_plane==expectedPixels.value().y_plane&&actualPixels.value().uv_plane==expectedPixels.value().uv_plane,"Fused P010 route differs from source reference");
  for(auto* d:{&gpu.value().diagnostics,&encoded.value().diagnostics})require(d->original_rgba16float_upload_count==0&&d->final_rgba16float_readback_count==0&&d->pano_bgra8_readback_count==2&&d->cylinder_seam_bgra8_upload_count==1,"Unexpected GPU bridge transfer counts");
  noPrivate();std::cout<<"frame="<<frame<<" half_words="<<captured.value().half_bits.size()<<" p010_words="<<actualPixels.value().y_plane.size()+actualPixels.value().uv_plane.size()<<" mismatches=0 bridge=2-read/1-upload\n";
 }
 noPrivate();std::cout<<"Source GPU and P010 pipeline passed\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
