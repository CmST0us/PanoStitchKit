#include "panostitchkit/mpp_video_encoder.hpp"
#include "panostitchkit/hevc_mp4_muxer.hpp"
#include "panostitchkit/rga_video.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
using namespace panostitchkit;
namespace {
template<class T> T take(Result<T> result) {
    if(!result)throw std::runtime_error(result.status().message);
    return std::move(result).value();
}
void check(Status status) {if(!status)throw std::runtime_error(status.message);}
void require(bool value,const char* text) {if(!value)throw std::runtime_error(text);}
struct Mapping {
    DmaBufImage image;void* data=MAP_FAILED;
    ~Mapping(){if(data!=MAP_FAILED)munmap(data,image.size_bytes);}
};
}
int main(int argc,char** argv)try {
    require(argc==2 || (argc==3 && std::string(argv[2])=="--rga"),"output.mp4 [--rga]");
    const bool rga=argc==3;
    constexpr unsigned width=258,height=130,frames=12;
    MppHevc8EncoderConfig config;config.width=width;config.height=height;
    config.quantizer=0;config.keyframe_interval=1;
    auto rejected=MppHevc8Encoder::create(config,DmaBufPixelFormat::nv15);
    require(!rejected && rejected.status().code==ErrorCode::invalid_argument,"10-bit encoder input accepted");
    auto encoder=take(MppHevc8Encoder::create(config,rga?DmaBufPixelFormat::nv12:DmaBufPixelFormat::rgba8));
    Mapping mapping{take(allocateDmaBufImage(width,height,DmaBufPixelFormat::rgba8))};
    mapping.data=mmap(nullptr,mapping.image.size_bytes,PROT_READ|PROT_WRITE,MAP_SHARED,mapping.image.fd,0);
    require(mapping.data!=MAP_FAILED,"DMA mapping failed");
    DmaBufImage converted;if(rga)converted=take(allocateDmaBufImage(width,height,DmaBufPixelFormat::nv12));
    HevcMp4MuxerConfig mc;mc.output_path=argv[1];mc.width=width;mc.height=height;
    mc.frame_rate={30,1};mc.stream_format=HevcMp4StreamFormat::main_420_8bit;
    auto mux=take(HevcMp4Muxer::create(mc));
    constexpr std::array<std::array<unsigned char,3>,8> colors{{
        {{0,0,0}},{{255,255,255}},{{255,0,0}},{{0,255,0}},
        {{0,0,255}},{{255,255,0}},{{0,255,255}},{{255,0,255}}}};
    if(!rga){
        require(!encoder->encode({}),"RGBA encoder accepted CPU NV12");
        auto bad=mapping.image;bad.format=DmaBufPixelFormat::nv12;
        require(!encoder->encodeDmaBuf(bad,{0,30},{1,30}),"Wrong format accepted");
        bad=mapping.image;++bad.storage_height;bad.size_bytes+=bad.stride_bytes;
        require(!encoder->encodeDmaBuf(bad,{0,30},{1,30}),"Wrong storage rows accepted");
        bad=mapping.image;bad.size_bytes=1;
        require(!encoder->encodeDmaBuf(bad,{0,30},{1,30}),"Truncated input accepted");
    }
    for(unsigned frame=0;frame<frames;++frame){
        dma_buf_sync sync{DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE};
        require(ioctl(mapping.image.fd,DMA_BUF_IOCTL_SYNC,&sync)==0,"DMA sync begin failed");
        std::memset(mapping.data,0xa5,mapping.image.size_bytes);
        for(unsigned y=0;y<height;++y)for(unsigned x=0;x<width;++x){
            auto* p=static_cast<unsigned char*>(mapping.data)+y*mapping.image.stride_bytes+x*4;
            const auto& color=colors[(x/32)%8];std::memcpy(p,color.data(),3);
            p[3]=static_cast<unsigned char>(frame*23);
        }
        sync.flags=DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE;
        require(ioctl(mapping.image.fd,DMA_BUF_IOCTL_SYNC,&sync)==0,"DMA sync end failed");
        if(rga)check(convertRgaDmaBuf(mapping.image,converted));
        const auto& input=rga?converted:mapping.image;
        auto sample=take(encoder->encodeDmaBuf(input,{frame,30},{1,30},frame+1==frames));
        require(sample.pts.value==frame && sample.pts.timescale==30 && sample.dts.value==frame &&
                sample.dts.timescale==30 && sample.duration.value==1 && sample.duration.timescale==30,"Timestamps changed");
        check(mux->writeSample(sample));
        require(!encoder->encodeDmaBuf(input,{frame,30},{1,30}),"Duplicate PTS or post-EOS input accepted");
    }
    require(encoder->finished(),"Missing EOS");check(mux->finish());
    std::cout<<"encoded=12 pattern=RGBA_color_bars alpha_variation=12 padded_size=258x130 input="<<(rga?"rga_nv12":"mpp_rgba")
        <<" timestamps_invalid_input_eos=passed decode_validation_required=1\n";
    return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
