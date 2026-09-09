// Explicit NV12 limited-range BT.709 stdin -> MPP Main/8-bit -> atomic MP4.
#include "panostitchkit/mpp_video_encoder.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
using namespace panostitchkit;
static std::uint64_t positive(const char* value){
    const std::string text=value;std::size_t used=0;
    if(text.empty() || text[0]=='-')throw std::runtime_error("Expected positive integer");
    const auto result=std::stoull(text,&used);
    if(!result || used!=text.size())throw std::runtime_error("Expected positive integer");
    return result;
}
int main(int argc,char** argv)try{
    if(argc!=7)throw std::runtime_error("Usage: pano_mpp_encode_nv12 width height fps-num fps-den frames NEW.mp4 (NV12 stdin)");
    const auto width=positive(argv[1]),height=positive(argv[2]),num=positive(argv[3]),den=positive(argv[4]),count=positive(argv[5]);
    if(width>8192 || height>8192 || width%2 || height%2 || num>1000000 || den>1000000 ||
       std::gcd(num,den)!=1 || count>std::uint64_t(std::numeric_limits<std::int64_t>::max())/den)
        throw std::runtime_error("Unsupported dimensions/frame rate/frame count");
    MppHevc8EncoderConfig config;config.width=width;config.height=height;config.frame_rate_numerator=num;config.frame_rate_denominator=den;
    auto result=MppHevc8Encoder::create(config);if(!result)throw std::runtime_error(result.status().message);auto encoder=std::move(result).value();
    HevcMp4MuxerConfig output;output.output_path=argv[6];output.width=width;output.height=height;
    // MP4 raises very small track timescales. Choose an exact multiple up
    // front so the muxer's strict no-rewriting contract remains satisfied.
    std::uint64_t trackScale=num;while(trackScale<10000)trackScale*=2;
    output.time_base={1,int(trackScale)};output.frame_rate={int(num),int(den)};output.stream_format=HevcMp4StreamFormat::main_420_8bit;
    auto created=HevcMp4Muxer::create(output);if(!created)throw std::runtime_error(created.status().message);auto muxer=std::move(created).value();
    const std::size_t luma=width*height;std::vector<std::uint8_t> bytes(luma*3/2);
    Nv12VideoFrameView frame;frame.width=width;frame.height=height;frame.y_plane=bytes.data();frame.uv_plane=bytes.data()+luma;
    frame.y_stride_bytes=width;frame.uv_stride_bytes=width;frame.duration={std::int64_t(den),int(num)};
    std::cerr<<"encoder=mpp input=nv12 output=hevc-main-8bit range=limited color=bt709\n";
    for(std::uint64_t i=0;i<count;++i){
        std::cin.read(reinterpret_cast<char*>(bytes.data()),bytes.size());
        if(std::size_t(std::cin.gcount())!=bytes.size())throw std::runtime_error("Truncated NV12 input frame");
        frame.pts={std::int64_t(i*den),int(num)};
        auto encoded=encoder->encode(frame,i+1==count);if(!encoded)throw std::runtime_error(encoded.status().message);
        auto status=muxer->writeSample(encoded.value());if(!status)throw std::runtime_error(status.message);
        std::cerr<<"encoded="<<i+1<<'/'<<count<<'\n';
    }
    if(std::cin.peek()!=std::char_traits<char>::eof() || std::cin.bad())throw std::runtime_error("Unexpected trailing data or input error");
    if(!encoder->finished())throw std::runtime_error("MPP EOS not received");
    auto status=muxer->finish();if(!status)throw std::runtime_error(status.message);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
