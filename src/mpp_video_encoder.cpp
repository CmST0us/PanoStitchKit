#include "panostitchkit/mpp_video_encoder.hpp"
#include "hevc_annexb.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef PANOSTITCHKIT_HAS_MPP
#include <rk_mpi.h>
#include <rk_venc_cfg.h>
#include <mpp_buffer.h>
#include <mpp_meta.h>
#endif
namespace panostitchkit {
namespace {
Status invalid(const char* text){return Status::error(ErrorCode::invalid_argument,text);}
bool timeAfter(VideoCodecTime a,VideoCodecTime b){
    auto parts=[](VideoCodecTime t){
        auto quotient=t.value/t.timescale,remainder=t.value%t.timescale;
        if(remainder<0){--quotient;remainder+=t.timescale;}
        return std::pair<std::int64_t,std::int64_t>{quotient,remainder};
    };
    const auto x=parts(a),y=parts(b);
    // Remainders are below positive int32 timescales, so products fit int64.
    return x.first!=y.first?x.first>y.first:x.second*b.timescale>y.second*a.timescale;
}
#ifdef PANOSTITCHKIT_HAS_MPP
void checked(MPP_RET result,const char* stage){if(result!=MPP_OK)throw std::runtime_error(std::string(stage)+": "+std::to_string(result));}
struct FramePacket {
    MppFrame frame=nullptr;MppPacket packet=nullptr;
    ~FramePacket(){if(frame)mpp_frame_deinit(&frame);if(packet)mpp_packet_deinit(&packet);}
};
#endif
}
struct MppHevc8Encoder::Impl {
    MppHevc8EncoderConfig config;
    DmaBufPixelFormat input_format=DmaBufPixelFormat::nv12;
    bool done=false;Status failure=Status::success();
    VideoCodecTime previous;std::int64_t next_id=1;
#ifdef PANOSTITCHKIT_HAS_MPP
    MppCtx ctx=nullptr;MppApi* api=nullptr;MppEncCfg cfg=nullptr;
    MppBufferGroup group=nullptr;MppBuffer input=nullptr,output=nullptr;
    unsigned stride=0,rows=0;
    MppFrameFormat format=MPP_FMT_YUV420SP;
    HevcParameterSets parameters;std::vector<std::uint8_t> configuration;
    ~Impl(){if(ctx)mpp_destroy(ctx);if(cfg)mpp_enc_cfg_deinit(cfg);if(input)mpp_buffer_put(input);if(output)mpp_buffer_put(output);if(group)mpp_buffer_group_put(group);}
#endif
};
MppHevc8Encoder::MppHevc8Encoder(std::unique_ptr<Impl> p):impl_(std::move(p)){}
MppHevc8Encoder::~MppHevc8Encoder()=default;
bool MppHevc8Encoder::finished()const noexcept{return impl_->done;}
Result<std::unique_ptr<MppHevc8Encoder>> MppHevc8Encoder::create(const MppHevc8EncoderConfig& c){
    return create(c,DmaBufPixelFormat::nv12);
}
Result<std::unique_ptr<MppHevc8Encoder>> MppHevc8Encoder::create(const MppHevc8EncoderConfig& c,DmaBufPixelFormat input_format){
    if(c.width<2 || c.height<2 || c.width>8192 || c.height>8192 || c.width%2 || c.height%2 ||
       !c.frame_rate_numerator || !c.frame_rate_denominator || c.frame_rate_numerator>1000000 ||
       c.frame_rate_denominator>1000000 || !c.keyframe_interval || c.keyframe_interval>1000000 || c.quantizer>51 ||
       (input_format!=DmaBufPixelFormat::nv12 && input_format!=DmaBufPixelFormat::rgba8))
        return invalid("Invalid MPP 8-bit encoder dimensions, frame rate, GOP, quantizer or input format");
#ifndef PANOSTITCHKIT_HAS_MPP
    return Status::error(ErrorCode::unsupported,"Rockchip MPP was not available at build time");
#else
    try{
        auto p=std::make_unique<Impl>();p->config=c;p->input_format=input_format;
        const bool rgba=input_format==DmaBufPixelFormat::rgba8;
        p->stride=(c.width*(rgba?4:1)+63)&~63u;p->rows=(c.height+15)&~15u;
        // MPP's default RGBA8888 mapping reads R,G,B,A bytes in memory; do not
        // substitute its little-endian ABGR name used by other graphics APIs.
        p->format=rgba?MPP_FMT_RGBA8888:MPP_FMT_YUV420SP;
        checked(mpp_create(&p->ctx,&p->api),"create");checked(mpp_init(p->ctx,MPP_CTX_ENC,MPP_VIDEO_CodingHEVC),"init");
        MppPollType timeout=static_cast<MppPollType>(2000);
        checked(p->api->control(p->ctx,MPP_SET_INPUT_TIMEOUT,&timeout),"input timeout");
        checked(p->api->control(p->ctx,MPP_SET_OUTPUT_TIMEOUT,&timeout),"output timeout");
        checked(mpp_enc_cfg_init(&p->cfg),"config init");checked(p->api->control(p->ctx,MPP_ENC_GET_CFG,p->cfg),"get config");
        auto set=[&](const char* key,int value){checked(mpp_enc_cfg_set_s32(p->cfg,key,value),key);};
        set("prep:width",c.width);set("prep:height",c.height);set("prep:hor_stride",p->stride);set("prep:ver_stride",p->rows);
        set("prep:format",p->format);set("prep:range",MPP_FRAME_RANGE_MPEG);
        set("prep:colorprim",MPP_FRAME_PRI_BT709);set("prep:colortrc",MPP_FRAME_TRC_BT709);set("prep:colorspace",MPP_FRAME_SPC_BT709);
        set("rc:mode",MPP_ENC_RC_MODE_FIXQP);set("rc:fps_in_num",c.frame_rate_numerator);set("rc:fps_in_denom",c.frame_rate_denominator);
        set("rc:fps_out_num",c.frame_rate_numerator);set("rc:fps_out_denom",c.frame_rate_denominator);
        set("rc:gop",c.keyframe_interval);set("rc:qp_init",c.quantizer);set("h265:profile",1);
        checked(p->api->control(p->ctx,MPP_ENC_SET_CFG,p->cfg),"set config");
        std::vector<std::uint8_t> header(65536);FramePacket headerPacket;
        checked(mpp_packet_init(&headerPacket.packet,header.data(),header.size()),"header packet");mpp_packet_set_length(headerPacket.packet,0);
        checked(p->api->control(p->ctx,MPP_ENC_GET_HDR_SYNC,headerPacket.packet),"header");
        auto nals=internal::splitAnnexBNalUnits(static_cast<const std::uint8_t*>(mpp_packet_get_pos(headerPacket.packet)),mpp_packet_get_length(headerPacket.packet));
        for(const auto& nal:nals){switch(internal::hevcNalUnitType(nal)){case 32:p->parameters.vps=nal;break;case 33:p->parameters.sps=nal;break;case 34:p->parameters.pps=nal;break;}}
        p->parameters.nal_length_size=4;
        auto record=internal::buildHevcConfigurationFromParameterSets(p->parameters.vps,p->parameters.sps,p->parameters.pps);
        if(!record)return record.status();
        if(record.value().profile_idc!=1 || record.value().chroma_format_idc!=1 || record.value().bit_depth_luma_minus8 || record.value().bit_depth_chroma_minus8)
            return Status::error(ErrorCode::unsupported,"MPP did not emit HEVC Main 8-bit 4:2:0");
        auto configuration=buildHevcDecoderConfigurationRecord(record.value());if(!configuration)return configuration.status();p->configuration=std::move(configuration).value();
        checked(mpp_buffer_group_get_internal(&p->group,static_cast<MppBufferType>(MPP_BUFFER_TYPE_DRM|MPP_BUFFER_FLAGS_CACHABLE)),"buffer group");
        const std::size_t size=std::size_t((c.width+63)&~63u)*p->rows*3/2;
        if(!rgba)checked(mpp_buffer_get(p->group,&p->input,size),"input buffer");
        checked(mpp_buffer_get(p->group,&p->output,size+65536),"output buffer");
        return std::unique_ptr<MppHevc8Encoder>(new MppHevc8Encoder(std::move(p)));
    }catch(const std::exception& e){return Status::error(ErrorCode::io_error,e.what());}
#endif
}
Result<EncodedVideoSample> MppHevc8Encoder::encode(const Nv12VideoFrameView& f,bool last){
    if(impl_->input_format!=DmaBufPixelFormat::nv12)return invalid("RGBA encoder requires DMA-BUF input");
    return encodeImpl(f,nullptr,last);
}
Result<EncodedVideoSample> MppHevc8Encoder::encodeDmaBuf(const DmaBufImage& image,VideoCodecTime pts,VideoCodecTime duration,bool last){
    auto status=image.validate();if(!status)return status;
    if(image.format!=impl_->input_format)return invalid("MPP DMA-BUF format differs from configured input");
    Nv12VideoFrameView f;f.width=image.width;f.height=image.height;f.pts=pts;f.duration=duration;
    f.y_stride_bytes=image.stride_bytes;f.uv_stride_bytes=image.stride_bytes;
    return encodeImpl(f,&image,last);
}
Result<EncodedVideoSample> MppHevc8Encoder::encodeImpl(const Nv12VideoFrameView& f,const DmaBufImage* dma,bool last){
    auto& p=*impl_;
    if(!p.failure)return p.failure;
    if(p.done)return invalid("MPP encoder already finished");
    if(f.width!=p.config.width || f.height!=p.config.height || (!dma && (!f.y_plane || !f.uv_plane)) ||
       f.y_stride_bytes<f.width || f.uv_stride_bytes<f.width ||
       f.y_stride_bytes>std::numeric_limits<std::size_t>::max()/f.height ||
       f.uv_stride_bytes>std::numeric_limits<std::size_t>::max()/(f.height/2) ||
       !f.pts.valid() || !f.duration.valid() || f.duration.value<=0)
        return invalid("Invalid encoder frame geometry, planes or timestamps");
    if(p.previous.valid() && !timeAfter(f.pts,p.previous))
        return invalid("MPP encoder PTS must strictly increase");
#ifndef PANOSTITCHKIT_HAS_MPP
    (void)last;return Status::error(ErrorCode::unsupported,"Rockchip MPP unavailable");
#else
    if(dma && (dma->stride_bytes!=p.stride || dma->storage_height!=p.rows))
        return invalid("MPP DMA-BUF strides must match the configured 64-byte/16-row alignment");
    try{
        if(p.next_id==std::numeric_limits<std::int64_t>::max())throw std::runtime_error("MPP frame identifier exhausted");
        struct Imported {MppBuffer buffer=nullptr;~Imported(){if(buffer)mpp_buffer_put(buffer);}} imported;
        MppBuffer input=p.input;
        if(dma){
            MppBufferInfo info{};info.type=MPP_BUFFER_TYPE_DRM;info.fd=dma->fd;info.size=dma->size_bytes;
            checked(mpp_buffer_import(&imported.buffer,&info),"DMA-BUF import");input=imported.buffer;
        }else{
        auto* bytes=static_cast<std::uint8_t*>(mpp_buffer_get_ptr(p.input));if(!bytes)throw std::runtime_error("MPP input mapping failed");
        checked(mpp_buffer_sync_begin(p.input),"input sync begin");
        const std::size_t luma=std::size_t(p.stride)*p.rows;
        std::memset(bytes,16,luma);std::memset(bytes+luma,128,luma/2);
        for(unsigned y=0;y<f.height;++y)std::memcpy(bytes+std::size_t(y)*p.stride,f.y_plane+std::size_t(y)*f.y_stride_bytes,f.width);
        for(unsigned y=0;y<f.height/2;++y)std::memcpy(bytes+luma+std::size_t(y)*p.stride,f.uv_plane+std::size_t(y)*f.uv_stride_bytes,f.width);
        checked(mpp_buffer_sync_end(p.input),"input sync end");
        }
        FramePacket frame;
        checked(mpp_frame_init(&frame.frame),"frame init");mpp_frame_set_width(frame.frame,f.width);mpp_frame_set_height(frame.frame,f.height);
        mpp_frame_set_hor_stride(frame.frame,p.stride);mpp_frame_set_ver_stride(frame.frame,p.rows);mpp_frame_set_fmt(frame.frame,p.format);
        mpp_frame_set_pts(frame.frame,p.next_id);mpp_frame_set_eos(frame.frame,last);mpp_frame_set_buffer(frame.frame,input);
        checked(mpp_packet_init_with_buffer(&frame.packet,p.output),"packet init");mpp_packet_set_length(frame.packet,0);
        checked(mpp_meta_set_packet(mpp_frame_get_meta(frame.frame),KEY_OUTPUT_PACKET,frame.packet),"packet meta");
        checked(p.api->encode_put_frame(p.ctx,frame.frame),"put frame");mpp_frame_deinit(&frame.frame);
        checked(p.api->encode_get_packet(p.ctx,&frame.packet),"get packet");
        if(!frame.packet || !mpp_packet_get_length(frame.packet) || (mpp_packet_is_partition(frame.packet) && !mpp_packet_is_eoi(frame.packet)))throw std::runtime_error("MPP did not emit a complete access unit");
        if(mpp_packet_get_pts(frame.packet)!=p.next_id || (mpp_packet_get_eos(frame.packet)!=0)!=last)throw std::runtime_error("MPP packet timestamp/EOS mismatch");
        auto nals=internal::splitAnnexBNalUnits(static_cast<const std::uint8_t*>(mpp_packet_get_pos(frame.packet)),mpp_packet_get_length(frame.packet));
        EncodedVideoSample sample;bool vcl=false;
        for(const auto& nal:nals){auto type=internal::hevcNalUnitType(nal);vcl|=type<=31;sample.keyframe|=internal::isHevcIrapNalType(type);}
        if(!vcl || (p.next_id==1 && !sample.keyframe))throw std::runtime_error("MPP missing video slice or initial keyframe");
        auto data=internal::buildLengthPrefixedAccessUnit(nals);if(!data){p.failure=data.status();return p.failure;}
        sample.data=std::move(data).value();sample.pts=f.pts;sample.dts=f.pts;sample.duration=f.duration;
        if(sample.keyframe){sample.parameter_sets=p.parameters;sample.decoder_configuration_record=p.configuration;}
        p.previous=f.pts;++p.next_id;p.done=last;return sample;
    }catch(const std::exception& e){p.failure=Status::error(ErrorCode::io_error,e.what());return p.failure;}
#endif
}
}
