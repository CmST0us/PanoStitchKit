#include "panostitchkit/mpp_video_decoder.hpp"
#include "hevc_annexb.hpp"
#include "parallel_for_rows.hpp"
#include "internal/mpp_p010.hpp"
#include "internal/mpp_p010_pool.hpp"
#include <chrono>
#include <thread>
#include <map>
#include <limits>
#include <utility>
#ifdef PANOSTITCHKIT_HAS_MPP
#include <rk_mpi.h>
#include <mpp_buffer.h>
#include <mpp_frame.h>
#include <mpp_packet.h>
#endif
namespace panostitchkit {
namespace {
Status error(const char* message){return Status::error(ErrorCode::io_error,message);}
Status validate(const MppHevcDecoderConfig& c){
    if(c.afbc && !c.native_dma_buf)
        return Status::error(ErrorCode::invalid_argument,"MPP AFBC requires native DMA-BUF output");
    if(c.parameter_sets.nal_length_size!=4 || c.parameter_sets.vps.empty() || c.parameter_sets.sps.empty() || c.parameter_sets.pps.empty())
        return Status::error(ErrorCode::invalid_argument,"MPP decoder requires complete 4-byte hvcC parameter sets");
    auto sps=internal::parseHevcSpsConfigurationFields(c.parameter_sets.sps);
    if(!sps)return sps.status();
    if(sps.value().chroma_format_idc!=1 || sps.value().bit_depth_luma_minus8!=2 || sps.value().bit_depth_chroma_minus8!=2)
        return Status::error(ErrorCode::unsupported,"MPP decoder requires 4:2:0 Main10 input");
    return Status::success();
}
}
struct MppHevcDecoder::Impl {
    MppHevcDecoderConfig config;
#ifdef PANOSTITCHKIT_HAS_MPP
    internal::MppP010Pool p010_pool;
    MppCtx ctx=nullptr;MppApi* api=nullptr;MppBufferGroup group=nullptr;
    struct Timing{VideoCodecTime pts,duration;};
    std::map<std::int64_t,Timing> pending;
    std::int64_t next_id=1;bool eos=false,finished=false;
    Status failure=Status::success();
    ~Impl(){if(ctx)mpp_destroy(ctx);if(group)mpp_buffer_group_put(group);}
    Status fail(Status s){if(failure)failure=std::move(s);return failure;}
    Status receive(std::vector<DecodedVideoFrame>& completed,bool& received){
        received=false;MppFrame f=nullptr;auto ret=api->decode_get_frame(ctx,&f);
        if(ret!=MPP_OK && ret!=MPP_ERR_TIMEOUT)return fail(error("MPP get frame failed"));
        if(!f)return Status::success();
        struct Guard{MppFrame& f;~Guard(){mpp_frame_deinit(&f);}} guard{f};received=true;
        if(mpp_frame_get_info_change(f)){
            if(group)return fail(error("MPP midstream geometry change unsupported"));
            if(mpp_buffer_group_get_internal(&group,static_cast<MppBufferType>(MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE))!=MPP_OK ||
               mpp_buffer_group_limit_config(group,mpp_frame_get_buf_size(f),24)!=MPP_OK ||
               api->control(ctx,MPP_DEC_SET_EXT_BUF_GROUP,group)!=MPP_OK ||
               api->control(ctx,MPP_DEC_SET_INFO_CHANGE_READY,nullptr)!=MPP_OK)
                return fail(error("MPP output buffer negotiation failed"));
            return Status::success();
        }
        eos=mpp_frame_get_eos(f)!=0;
        auto buffer=mpp_frame_get_buffer(f);
        if(!buffer)return eos?Status::success():fail(error("MPP empty non-EOS frame"));
        if(mpp_frame_get_errinfo(f) || mpp_frame_get_discard(f))return fail(error("MPP corrupt/discarded frame"));
        auto timing=pending.find(mpp_frame_get_pts(f));
        if(timing==pending.end())return fail(error("MPP returned unknown or duplicate frame timestamp"));
        const auto w=mpp_frame_get_width(f),h=mpp_frame_get_height(f);
        const auto stride=mpp_frame_get_hor_stride(f),vs=mpp_frame_get_ver_stride(f);
        const auto expected=MPP_FMT_YUV420SP_10BIT | (config.afbc?MPP_FRAME_FBC_AFBC_V2:0);
        if(mpp_frame_get_fmt(f)!=expected || !w || !h || w>16384 || h>16384 || w%2 || h%2 ||
           stride<(w*10+7)/8 || vs<h)return fail(error("Unsupported MPP Main10 layout"));
        if(!config.afbc && (mpp_frame_get_offset_x(f) || mpp_frame_get_offset_y(f)))
            return fail(error("Unexpected linear MPP crop"));
        if(config.native_dma_buf){
            auto image=std::make_shared<DmaBufImage>();
            image->fd=mpp_buffer_get_fd(buffer);image->width=w;image->height=h;
            image->stride_bytes=stride;image->storage_height=vs;image->size_bytes=mpp_buffer_get_size(buffer);
            image->format=config.afbc?DmaBufPixelFormat::afbc_yuv420_10bit:DmaBufPixelFormat::nv15;
            if(config.afbc){
                image->storage_width=mpp_frame_get_fbc_hdr_stride(f);
                image->crop_left=mpp_frame_get_offset_x(f);image->crop_top=mpp_frame_get_offset_y(f);
                if(image->storage_width!=mpp_frame_get_hor_stride_pixel(f))
                    return fail(error("MPP AFBC header and pixel strides differ"));
            }
            if(mpp_buffer_inc_ref(buffer)!=MPP_OK)return fail(error("MPP DMA-BUF retain failed"));
            image->lease=std::shared_ptr<void>(buffer,[](void* p){mpp_buffer_put(p);});
            auto status=image->validate();if(!status)return fail(status);
            DecodedVideoFrame out;out.pts=timing->second.pts;out.duration=timing->second.duration;
            out.color=config.color;out.dma_buf_frame=std::move(image);
            pending.erase(timing);completed.push_back(std::move(out));return Status::success();
        }
        const auto* base=static_cast<const std::uint8_t*>(mpp_buffer_get_ptr(buffer));
        if(!base || mpp_buffer_get_size(buffer)<std::size_t(stride)*vs*3/2)return fail(error("MPP output buffer is truncated"));
        if(mpp_buffer_sync_ro_begin(buffer)!=MPP_OK)return fail(error("MPP CPU read synchronization failed"));
        struct ReadSync{MppBuffer buffer;~ReadSync(){if(buffer)mpp_buffer_sync_ro_end(buffer);}} sync{buffer};
        auto image=p010_pool.acquire(w,h);
        image->pts=timing->second.pts;image->duration=timing->second.duration;image->color=config.color;image->pixel_format=config.output_format;
        for(unsigned plane=0;plane<2;++plane) internal::parallelForRows(plane?h/2:h,[&](std::size_t begin,std::size_t end){
            for(std::size_t y=begin;y<end;++y){
                const auto* src=base+(plane?std::size_t(stride)*vs:0)+y*stride;
                auto* dst=(plane?image->uv_plane.data():image->y_plane.data())+y*w;
                internal::unpackMpp10BitRow(src,dst,w);
            }
        });
        const auto sync_result=mpp_buffer_sync_ro_end(buffer);sync.buffer=nullptr;
        if(sync_result!=MPP_OK)return fail(error("MPP CPU read synchronization end failed"));
        DecodedVideoFrame out;out.pts=image->pts;out.duration=image->duration;out.color=image->color;out.p010_frame=std::move(image);
        pending.erase(timing);completed.push_back(std::move(out));return Status::success();
    }
    Status drain(std::vector<DecodedVideoFrame>& completed){
        if(!failure)return failure;
        bool received=true;while(received){auto s=receive(completed,received);if(!s)return s;}return Status::success();
    }
    Status send(const std::vector<std::uint8_t>& bytes,std::int64_t id,bool last,std::vector<DecodedVideoFrame>& completed){
        MppPacket packet=nullptr;
        if(mpp_packet_init(&packet,const_cast<std::uint8_t*>(bytes.data()),bytes.size())!=MPP_OK)return fail(error("MPP packet allocation failed"));
        struct Guard{MppPacket& p;~Guard(){mpp_packet_deinit(&p);}} guard{packet};
        mpp_packet_set_pts(packet,id);if(last)mpp_packet_set_eos(packet);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        while(api->decode_put_packet(ctx,packet)!=MPP_OK){auto s=drain(completed);if(!s)return s;
            if(std::chrono::steady_clock::now()>=deadline)return fail(error("MPP packet submission timed out"));
            std::this_thread::sleep_for(std::chrono::milliseconds(1));}
        return drain(completed);
    }
#endif
};
MppHevcDecoder::MppHevcDecoder(std::unique_ptr<Impl> p):impl_(std::move(p)){}
MppHevcDecoder::~MppHevcDecoder()=default;
Result<std::unique_ptr<MppHevcDecoder>> MppHevcDecoder::create(const MppHevcDecoderConfig& config){
    auto s=validate(config);if(!s)return s;
#ifdef PANOSTITCHKIT_HAS_MPP
    auto p=std::make_unique<Impl>();p->config=config;
    if(mpp_create(&p->ctx,&p->api)!=MPP_OK)return error("MPP create failed");
    RK_U32 split=0;
    if(p->api->control(p->ctx,MPP_DEC_SET_PARSER_SPLIT_MODE,&split)!=MPP_OK || mpp_init(p->ctx,MPP_CTX_DEC,MPP_VIDEO_CodingHEVC)!=MPP_OK)
        return error("MPP HEVC initialization failed");
    if(config.afbc){
        auto format=static_cast<MppFrameFormat>(MPP_FRAME_FBC_AFBC_V2);
        if(p->api->control(p->ctx,MPP_DEC_SET_OUTPUT_FORMAT,&format)!=MPP_OK)
            return error("MPP AFBC output request failed");
    }
    return std::unique_ptr<MppHevcDecoder>(new MppHevcDecoder(std::move(p)));
#else
    return Status::error(ErrorCode::unsupported,"MPP support was not compiled");
#endif
}
Status MppHevcDecoder::decode(const EncodedVideoSample& sample,std::vector<DecodedVideoFrame>& completed){
#ifdef PANOSTITCHKIT_HAS_MPP
    auto& p=*impl_;if(!p.failure)return p.failure;
    if(p.finished || p.eos)return p.fail(error("MPP decoder already finished"));
    if(!sample.pts.valid() || sample.data.empty())return p.fail(Status::error(ErrorCode::invalid_argument,"MPP sample requires valid PTS and data"));
    std::vector<std::uint8_t> bytes;
    auto nal=[&](const std::vector<std::uint8_t>& data){bytes.insert(bytes.end(),{0,0,0,1});bytes.insert(bytes.end(),data.begin(),data.end());};
    if(p.next_id==1 || sample.keyframe){nal(p.config.parameter_sets.vps);nal(p.config.parameter_sets.sps);nal(p.config.parameter_sets.pps);}
    for(std::size_t at=0;at<sample.data.size();){
        if(sample.data.size()-at<4)return p.fail(error("Truncated HEVC NAL length"));
        std::uint32_t n=0;for(unsigned i=0;i<4;++i)n=(n<<8)|sample.data[at++];
        if(n<2 || n>sample.data.size()-at)return p.fail(error("Invalid HEVC NAL payload length"));
        bytes.insert(bytes.end(),{0,0,0,1});bytes.insert(bytes.end(),sample.data.begin()+at,sample.data.begin()+at+n);at+=n;
    }
    if(p.next_id==std::numeric_limits<std::int64_t>::max())return p.fail(error("MPP timestamp identifier exhausted"));
    const auto id=p.next_id++;p.pending.emplace(id,Impl::Timing{sample.pts,sample.duration});
    return p.send(bytes,id,false,completed);
#else
    (void)sample;(void)completed;return Status::error(ErrorCode::unsupported,"MPP support was not compiled");
#endif
}
Status MppHevcDecoder::drain(std::vector<DecodedVideoFrame>& completed){
#ifdef PANOSTITCHKIT_HAS_MPP
    return impl_->drain(completed);
#else
    (void)completed;return Status::error(ErrorCode::unsupported,"MPP support was not compiled");
#endif
}
Status MppHevcDecoder::finish(std::vector<DecodedVideoFrame>& completed){
#ifdef PANOSTITCHKIT_HAS_MPP
    auto& p=*impl_;if(!p.failure)return p.failure;if(p.finished)return Status::success();
    auto s=p.send({},0,true,completed);if(!s)return s;
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!p.eos){bool received=false;s=p.receive(completed,received);if(!s)return s;
        if(std::chrono::steady_clock::now()>=deadline)return p.fail(error("MPP EOS timed out"));
        if(!received)std::this_thread::sleep_for(std::chrono::milliseconds(1));}
    if(!p.pending.empty())return p.fail(error("MPP EOS with missing decoded frames"));
    p.finished=true;return Status::success();
#else
    (void)completed;return Status::error(ErrorCode::unsupported,"MPP support was not compiled");
#endif
}
}
