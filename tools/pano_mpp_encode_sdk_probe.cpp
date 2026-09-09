#include "panostitchkit/mpp_video_encoder.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"
#include <cstdio>
#include <algorithm>
#include <stdexcept>
#include <iostream>
using namespace panostitchkit;
int main(int argc,char** argv)try{
 const bool mp4=argc==3 && std::string(argv[2])=="--mp4";
 if(argc!=2 && !mp4)throw std::runtime_error("Pass new output.hevc or new output.mp4 --mp4");
 MppHevc8EncoderConfig config;config.width=128;config.height=128;config.frame_rate_numerator=30000;config.frame_rate_denominator=1001;config.keyframe_interval=10;
 auto created=MppHevc8Encoder::create(config);if(!created)throw std::runtime_error(created.status().message);
 auto encoder=std::move(created).value();
 std::unique_ptr<HevcMp4Muxer> muxer;
 if(mp4){HevcMp4MuxerConfig muxConfig;muxConfig.output_path=argv[1];muxConfig.width=128;muxConfig.height=128;muxConfig.stream_format=HevcMp4StreamFormat::main_420_8bit;
  auto result=HevcMp4Muxer::create(muxConfig);if(!result)throw std::runtime_error(result.status().message);muxer=std::move(result).value();}
 FILE* output=mp4?nullptr:fopen(argv[1],"wbx");if(!mp4 && !output)throw std::runtime_error("Output exists or cannot open");
 struct Guard{FILE* f;~Guard(){if(f)fclose(f);}} guard{output};
 auto write=[&](const std::uint8_t* p,std::size_t n){if(output && fwrite(p,1,n,output)!=n)throw std::runtime_error("Write failed");};
 const std::uint8_t start[]={0,0,0,1};
 std::vector<std::uint8_t> y(144*128,255),uv(160*64,255);
 Nv12VideoFrameView frame;frame.width=128;frame.height=128;frame.y_plane=y.data();frame.uv_plane=uv.data();frame.y_stride_bytes=144;frame.uv_stride_bytes=160;frame.duration={1001,30000};frame.pts={0,30000};
 auto invalid=frame;invalid.y_stride_bytes=127;if(encoder->encode(invalid))throw std::runtime_error("Invalid stride accepted");
 unsigned keyframes=0;
 for(unsigned i=0;i<30;++i){
  for(unsigned row=0;row<128;++row)for(unsigned x=0;x<128;++x)y[row*144+x]=16+(x+i*7)%220;
  for(unsigned row=0;row<64;++row)std::fill(uv.begin()+row*160,uv.begin()+row*160+128,128);
  frame.pts={std::int64_t(i)*1001,30000};
  auto result=encoder->encode(frame,i==29);if(!result)throw std::runtime_error(result.status().message);auto& sample=result.value();
  if(sample.pts.value!=frame.pts.value || sample.pts.timescale!=30000 || sample.dts.value!=frame.pts.value || sample.dts.timescale!=30000 || sample.duration.value!=1001 || sample.duration.timescale!=30000)throw std::runtime_error("Rational timestamps changed");
  if(muxer){auto status=muxer->writeSample(sample);if(!status)throw std::runtime_error(status.message);}
  if(sample.keyframe){++keyframes;if(!sample.parameter_sets || !sample.decoder_configuration_record)throw std::runtime_error("Missing keyframe configuration");for(const auto* nal:{&sample.parameter_sets->vps,&sample.parameter_sets->sps,&sample.parameter_sets->pps}){write(start,4);write(nal->data(),nal->size());}}
  for(std::size_t at=0;at<sample.data.size();){if(sample.data.size()-at<4)throw std::runtime_error("Truncated NAL prefix");std::size_t n=0;for(unsigned b=0;b<4;++b)n=(n<<8)|sample.data[at++];if(n<2 || n>sample.data.size()-at)throw std::runtime_error("Invalid NAL length");write(start,4);write(sample.data.data()+at,n);at+=n;}
  if(i<29 && encoder->encode(frame))throw std::runtime_error("Duplicate timestamp accepted");
 }
 if(!encoder->finished() || encoder->encode(frame))throw std::runtime_error("EOS state failed");
 if(muxer){auto status=muxer->finish();if(!status)throw std::runtime_error(status.message);if(muxer->sampleCount()!=30 || !muxer->finished())throw std::runtime_error("MP4 completion failed");}
 if(output && fclose(output)){guard.f=nullptr;throw std::runtime_error("Close failed");}guard.f=nullptr;
 std::cout<<"encoded=30 keyframes="<<keyframes<<" rational_timestamps=passed padding=exercised invalid_stride=passed duplicate_pts=passed eos=passed\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
