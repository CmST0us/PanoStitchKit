#pragma once
#include "panostitchkit/video_toolbox_codec.hpp"
namespace panostitchkit {
struct MppHevcDecoderConfig {
    HevcParameterSets parameter_sets;
    VideoColorInfo color;
    VideoToolboxPixelFormat output_format=VideoToolboxPixelFormat::p010_video_range;
    bool native_dma_buf=false;
    // Explicit experimental GPU input; requires native_dma_buf, never unpacks
    // compressed data as CPU P010 or silently falls back to linear buffers.
    bool afbc=false;
};
// Direct Rockchip MPP HEVC Main10 decoder. No software fallback. CPU P010 or
// retained native NV15/AFBC DMA-BUF frames preserve submitted rational timestamps.
// Calls on an instance must be serial. finish drains to EOS and verifies that
// every submitted access unit produced exactly one frame.
class MppHevcDecoder {
public:
    static Result<std::unique_ptr<MppHevcDecoder>> create(const MppHevcDecoderConfig&);
    ~MppHevcDecoder();
    MppHevcDecoder(const MppHevcDecoder&)=delete;
    MppHevcDecoder& operator=(const MppHevcDecoder&)=delete;
    Status decode(const EncodedVideoSample&,std::vector<DecodedVideoFrame>& completed);
    Status drain(std::vector<DecodedVideoFrame>& completed);
    Status finish(std::vector<DecodedVideoFrame>& completed);
private:
    struct Impl;
    explicit MppHevcDecoder(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};
}
