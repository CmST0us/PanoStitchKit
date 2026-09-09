// Direct MPP HEVC decode probe. FFmpeg is used only for demux / Annex-B conversion.
#include <rk_mpi.h>
#include <mpp_buffer.h>
#include <mpp_packet.h>
#include <mpp_frame.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/bsf.h>
}
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
namespace {
void check(bool ok,const char* text){if(!ok)throw std::runtime_error(text);}
struct Resources {
    AVFormatContext* input=nullptr;AVBSFContext* bsf=nullptr;AVPacket* packet=av_packet_alloc();
    MppCtx ctx=nullptr;MppApi* api=nullptr;MppBufferGroup group=nullptr;FILE* output=nullptr;
    ~Resources(){if(ctx)mpp_destroy(ctx);if(group)mpp_buffer_group_put(group);if(output)std::fclose(output);av_packet_free(&packet);av_bsf_free(&bsf);avformat_close_input(&input);}
};
}
int main(int argc,char** argv)try {
    check(argc==4 || argc==5,"Usage: pano_mpp_decode_probe input.OSV camera-order frames(0=all) [output.p010]");
    const int camera=std::stoi(argv[2]),limit=std::stoi(argv[3]);check(camera>=0 && camera<=1 && limit>=0,"Invalid camera or frame count");
    Resources r;check(r.packet,"Packet allocation failed");
    check(avformat_open_input(&r.input,argv[1],nullptr,nullptr)>=0,"Open input failed");
    check(avformat_find_stream_info(r.input,nullptr)>=0,"Stream discovery failed");
    int stream=-1,order=0;
    for(unsigned i=0;i<r.input->nb_streams;++i)if(r.input->streams[i]->codecpar->codec_id==AV_CODEC_ID_HEVC && order++==camera){stream=int(i);break;}
    check(stream>=0,"HEVC camera stream missing");
    check(av_bsf_alloc(av_bsf_get_by_name("hevc_mp4toannexb"),&r.bsf)>=0,"Annex-B filter unavailable");
    check(avcodec_parameters_copy(r.bsf->par_in,r.input->streams[stream]->codecpar)>=0,"Copy codec parameters failed");
    r.bsf->time_base_in=r.input->streams[stream]->time_base;
    check(av_bsf_init(r.bsf)>=0,"Annex-B initialization failed");
    check(mpp_create(&r.ctx,&r.api)==MPP_OK,"MPP create failed");
    RK_U32 split=0;check(r.api->control(r.ctx,MPP_DEC_SET_PARSER_SPLIT_MODE,&split)==MPP_OK,"MPP parser configuration failed");
    check(mpp_init(r.ctx,MPP_CTX_DEC,MPP_VIDEO_CodingHEVC)==MPP_OK,"MPP HEVC initialization failed");
    if(argc==5){r.output=std::fopen(argv[4],"wbx");check(r.output,"Output creation failed (must not exist)");}
    unsigned decoded=0;bool eos=false;auto started=std::chrono::steady_clock::now();
    auto receive=[&]() {
        MppFrame f=nullptr;auto ret=r.api->decode_get_frame(r.ctx,&f);
        check(ret==MPP_OK || ret==MPP_ERR_TIMEOUT,"MPP get frame failed");
        if(!f)return false;
        struct FrameGuard{MppFrame& frame;~FrameGuard(){mpp_frame_deinit(&frame);}} guard{f};
        if(mpp_frame_get_info_change(f)) {
            check(!r.group,"Midstream geometry change not supported by probe");
            check(mpp_buffer_group_get_internal(&r.group,MPP_BUFFER_TYPE_DRM)==MPP_OK,"MPP buffer group failed");
            check(mpp_buffer_group_limit_config(r.group,mpp_frame_get_buf_size(f),24)==MPP_OK,"MPP buffer limit failed");
            check(r.api->control(r.ctx,MPP_DEC_SET_EXT_BUF_GROUP,r.group)==MPP_OK,"MPP buffer binding failed");
            check(r.api->control(r.ctx,MPP_DEC_SET_INFO_CHANGE_READY,nullptr)==MPP_OK,"MPP info change acknowledgement failed");
            std::fprintf(stderr,"MPP frame info %ux%u stride=%ux%u format=0x%x\n",mpp_frame_get_width(f),mpp_frame_get_height(f),mpp_frame_get_hor_stride(f),mpp_frame_get_ver_stride(f),mpp_frame_get_fmt(f));
        } else {
            eos=mpp_frame_get_eos(f)!=0;
            if(!mpp_frame_get_buffer(f)){check(eos,"MPP returned empty frame without EOS");return true;}
            check(!mpp_frame_get_errinfo(f) && !mpp_frame_get_discard(f),"MPP reports corrupt/discarded frame");
            const auto format=mpp_frame_get_fmt(f);
            const auto w=mpp_frame_get_width(f),h=mpp_frame_get_height(f);
            const auto stride=mpp_frame_get_hor_stride(f),vs=mpp_frame_get_ver_stride(f);
            check(format==MPP_FMT_YUV420SP_10BIT,"Expected linear packed 10-bit MPP output");
            check(w && h && !(w%2) && !(h%2) && stride>=(w*10+7)/8 && vs>=h,"Invalid packed 10-bit strides");
            auto buffer=mpp_frame_get_buffer(f);const auto* base=static_cast<const std::uint8_t*>(mpp_buffer_get_ptr(buffer));
            check(base && mpp_buffer_get_size(buffer)>=std::size_t(stride)*vs*3/2,"MPP buffer too small");
            if(r.output && (!limit || decoded<unsigned(limit))) {
                std::vector<std::uint16_t> row(w);
                for(unsigned plane=0;plane<2;++plane)for(unsigned y=0;y<(plane?h/2:h);++y){
                    const auto* src=base+(plane?std::size_t(stride)*vs:0)+std::size_t(y)*stride;
                    for(unsigned x=0;x<w;++x){unsigned bit=x*10,offset=bit/8,shift=bit%8;unsigned value=unsigned(src[offset]) | (unsigned(src[offset+1])<<8);row[x]=std::uint16_t(((value>>shift)&1023)<<6);}
                    check(std::fwrite(row.data(),2,w,r.output)==w,"P010 output write failed");
                }
            }
            ++decoded;
        }
        return true;
    };
    auto send=[&](const std::uint8_t* bytes,std::size_t size,std::int64_t pts,bool last) {
        MppPacket p=nullptr;check(mpp_packet_init(&p,const_cast<std::uint8_t*>(bytes),size)==MPP_OK,"MPP packet init failed");
        struct PacketGuard{MppPacket& packet;~PacketGuard(){mpp_packet_deinit(&packet);}} guard{p};
        mpp_packet_set_pts(p,pts);if(last)mpp_packet_set_eos(p);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        while(r.api->decode_put_packet(r.ctx,p)!=MPP_OK){while(receive()){}check(std::chrono::steady_clock::now()<deadline,"MPP packet submission timeout");std::this_thread::sleep_for(std::chrono::milliseconds(1));}
        while(receive()){}
    };
    int read_status=0;
    while((!limit || decoded<unsigned(limit)) && (read_status=av_read_frame(r.input,r.packet))>=0) {
        if(r.packet->stream_index==stream){check(av_bsf_send_packet(r.bsf,r.packet)>=0,"Annex-B send failed");int status;
            while((status=av_bsf_receive_packet(r.bsf,r.packet))>=0){send(r.packet->data,r.packet->size,r.packet->pts,false);av_packet_unref(r.packet);}
            check(status==AVERROR(EAGAIN) || status==AVERROR_EOF,"Annex-B receive failed");
        }
        av_packet_unref(r.packet);
    }
    if(!limit || decoded<unsigned(limit)) {
        check(read_status==AVERROR_EOF,"Input read failed");send(nullptr,0,0,true);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        while(!eos && (!limit || decoded<unsigned(limit))){if(!receive())std::this_thread::sleep_for(std::chrono::milliseconds(1));check(std::chrono::steady_clock::now()<deadline,"MPP EOS timeout");}
    }
    check((limit?decoded>=unsigned(limit):eos && decoded>0),"Input ended before requested frame count");
    if(r.output)check(std::fflush(r.output)==0,"P010 output flush failed");
    std::printf("hardware=mpp decoded=%u requested=%d eos=%d seconds=%.3f\n",decoded,limit,int(eos),std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
    return 0;
}catch(const std::exception& error){std::fprintf(stderr,"%s\n",error.what());return 1;}
