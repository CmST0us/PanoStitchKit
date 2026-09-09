#pragma once
#include "panostitchkit/video_toolbox_codec.hpp"
namespace panostitchkit {
struct MppHevc8EncoderConfig {
    std::uint32_t width=0,height=0;
    std::uint32_t frame_rate_numerator=30,frame_rate_denominator=1;
    std::uint32_t keyframe_interval=30;
    unsigned quantizer=26;
};
// Explicit 8-bit NV12, limited-range BT.709 input; never accepts P010.
// Caller owns both planes, including their declared row strides, during encode.
struct Nv12VideoFrameView {
    std::uint32_t width=0,height=0;
    const std::uint8_t* y_plane=nullptr;
    const std::uint8_t* uv_plane=nullptr;
    std::size_t y_stride_bytes=0,uv_stride_bytes=0;
    VideoCodecTime pts,duration;
};
// Direct MPP HEVC Main/8-bit encoder, fixed QP, CPU upload or DMA-BUF. No fallback.
// Calls must be serial. encode is synchronous and returns one access unit;
// timestamps retain the supplied rational representation exactly (DTS=PTS).
// Set last=true on the final frame to submit EOS. No frames may follow EOS.
// Output is 4-byte length-prefixed HEVC; keyframes carry complete 8-bit hvcC.
// Existing Main10-only muxers must not accept these samples implicitly.
class MppHevc8Encoder {
public:
    static Result<std::unique_ptr<MppHevc8Encoder>> create(const MppHevc8EncoderConfig&);
    ~MppHevc8Encoder();
    MppHevc8Encoder(const MppHevc8Encoder&)=delete;
    MppHevc8Encoder& operator=(const MppHevc8Encoder&)=delete;
    Result<EncodedVideoSample> encode(const Nv12VideoFrameView&,bool last=false);
    // Blocking device-complete NV12 DMA-BUF input; no CPU mapping/upload.
    Result<EncodedVideoSample> encodeDmaBuf(const DmaBufImage&,VideoCodecTime pts,VideoCodecTime duration,bool last=false);
    bool finished() const noexcept;
private:
    Result<EncodedVideoSample> encodeImpl(const Nv12VideoFrameView&,const DmaBufImage*,bool last);
    struct Impl;
    explicit MppHevc8Encoder(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};
}
