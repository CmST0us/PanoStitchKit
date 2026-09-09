#pragma once
#include "panostitchkit/dma_buf_image.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "panostitchkit/status.hpp"

namespace panostitchkit {

// 本模块只负责已经解复用的视频访问单元与 P010 图像之间的硬件编解码。
// MP4/OSV 解复用与最终封装由 SDK 的 OsvDemuxer/HevcMp4Muxer 或调用方完成；
// hvcC/Annex-B 转换、音频处理和音视频交织不属于本编解码模块。音频时间戳
// 必须由调用方与这里的视频时间戳保持在同一时间轴上。

enum class VideoToolboxPixelFormat {
    p010_video_range,
    p010_full_range,
};

enum class VideoColorPrimaries {
    bt709,
    bt2020,
};

enum class VideoTransferFunction {
    bt709,
    pq,
    hlg,
};

enum class VideoYCbCrMatrix {
    bt709,
    bt2020,
};

struct VideoColorInfo {
    VideoColorPrimaries primaries = VideoColorPrimaries::bt709;
    VideoTransferFunction transfer = VideoTransferFunction::bt709;
    VideoYCbCrMatrix matrix = VideoYCbCrMatrix::bt709;
};

// timescale <= 0 表示无效时间。有效时间使用 value / timescale 秒表示；模块不会
// 把视频时间戳换算为音频 sample time，也不会重排调用方的音频包。
struct VideoCodecTime {
    std::int64_t value = 0;
    std::int32_t timescale = 0;

    bool valid() const noexcept { return timescale > 0; }
};

// P010 的 10 位有效值位于 uint16_t 的高 10 位，即码值必须左移 6 位。
// UV 平面为交错 CbCr，宽度个 uint16_t/行，高度为 luma 高度的一半。
// 该入口会把 CPU 平面拷贝到 VideoToolbox 的 CVPixelBuffer；追求零拷贝时应使用
// VideoToolboxPixelBuffer 与编码器的原生缓冲入口。
struct P010FrameView {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    const std::uint16_t* y_plane = nullptr;
    std::size_t y_stride_bytes = 0;
    const std::uint16_t* uv_plane = nullptr;
    std::size_t uv_stride_bytes = 0;
    VideoCodecTime pts;
    VideoCodecTime duration;
    VideoColorInfo color;
    VideoToolboxPixelFormat pixel_format =
        VideoToolboxPixelFormat::p010_video_range;
};

struct P010Frame {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint16_t> y_plane;
    std::vector<std::uint16_t> uv_plane;
    VideoCodecTime pts;
    VideoCodecTime duration;
    VideoColorInfo color;
    VideoToolboxPixelFormat pixel_format =
        VideoToolboxPixelFormat::p010_video_range;

    P010FrameView view() const noexcept {
        return P010FrameView{
            width,
            height,
            y_plane.data(),
            static_cast<std::size_t>(width) * sizeof(std::uint16_t),
            uv_plane.data(),
            static_cast<std::size_t>(width) * sizeof(std::uint16_t),
            pts,
            duration,
            color,
            pixel_format,
        };
    }
};

// HEVC 参数集不带 Annex-B 起始码。第一版只接受 VideoToolbox/MP4 常用的 4 字节
// NAL 长度前缀；调用方从 hvcC 取出的 VPS/SPS/PPS 可直接填入。
struct HevcParameterSets {
    std::vector<std::uint8_t> vps;
    std::vector<std::uint8_t> sps;
    std::vector<std::uint8_t> pps;
    std::uint8_t nal_length_size = 4;
};

struct EncodedVideoSample {
    // 数据是 HVCC/MP4 风格的 length-prefixed HEVC access unit，不是 Annex-B。
    std::vector<std::uint8_t> data;
    VideoCodecTime pts;
    VideoCodecTime dts;
    VideoCodecTime duration;
    bool keyframe = false;
    // 编码器在同步帧上提供 VPS/SPS/PPS，供容器写 hvcC 或创建解码器。
    std::optional<HevcParameterSets> parameter_sets;
    // VideoToolbox format description 中的完整 HEVCDecoderConfigurationRecord
    //（hvcC atom payload，不含 atom size/type）。同步帧必须同时带 parameter_sets
    // 与本字段；容器 muxer 应直接使用该 record，避免根据 VPS/SPS/PPS 猜测
    // profile compatibility、constraint、level 或 temporal-layer 字段。
    std::optional<std::vector<std::uint8_t>> decoder_configuration_record;
};

// 持有一个 CVPixelBufferRef 的跨平台不透明包装。Apple 实现会 retain 缓冲；
// nativeHandle() 返回借用指针，在本对象存活期间可转成 CVPixelBufferRef，并直接传给
// CVMetalTextureCacheCreateTextureFromImage。解码器创建的缓冲带 IOSurface 与 Metal
// compatibility 属性，因此不要求先转成 RGBA64LE。
class VideoToolboxPixelBuffer {
public:
    VideoToolboxPixelBuffer();
    ~VideoToolboxPixelBuffer();
    VideoToolboxPixelBuffer(const VideoToolboxPixelBuffer&);
    VideoToolboxPixelBuffer& operator=(const VideoToolboxPixelBuffer&);
    VideoToolboxPixelBuffer(VideoToolboxPixelBuffer&&) noexcept;
    VideoToolboxPixelBuffer& operator=(VideoToolboxPixelBuffer&&) noexcept;

    // Apple 上 native_cv_pixel_buffer 必须是有效 CVPixelBufferRef；函数会 retain。
    // 非 Apple 平台始终返回 unsupported。
    static Result<VideoToolboxPixelBuffer> retainApplePixelBuffer(
        void* native_cv_pixel_buffer);

    bool valid() const noexcept;
    void* nativeHandle() const noexcept;
    std::uint32_t width() const noexcept;
    std::uint32_t height() const noexcept;
    VideoToolboxPixelFormat pixelFormat() const noexcept;

    // 显式 CPU readback；零拷贝 Metal 路径不应调用此函数。
    Result<P010Frame> copyToP010() const;

private:
    struct Impl;
    explicit VideoToolboxPixelBuffer(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> impl_;

    friend class VideoToolboxHevcEncoder;
    friend class VideoToolboxHevcDecoder;
};

struct VideoToolboxEncoderConfig {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t average_bitrate = 0;
    std::uint32_t keyframe_interval = 60;
    std::uint32_t frame_rate_numerator = 30000;
    std::uint32_t frame_rate_denominator = 1001;
    VideoToolboxPixelFormat input_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    bool real_time = false;
    // 可选的 VideoToolbox 编码质量，范围为 0..1。未设置时完全沿用编码器
    // 在给定码率下的默认策略；调用方应在目标设备上同时校准质量、码率和吞吐。
    std::optional<double> quality;
    // HEVC 硬编在给定码率下优先吞吐而非额外搜索压缩质量。仅在调用方明确
    // 选择时设置 VideoToolbox hint；不支持该属性时创建失败，不静默忽略。
    bool prioritize_encoding_speed_over_quality = false;
    bool allow_frame_reordering = false;
    // true 时禁止 VideoToolbox 静默回退软件编码器。
    bool require_hardware = true;
};

struct VideoToolboxDecoderConfig {
    HevcParameterSets parameter_sets;
    VideoToolboxPixelFormat output_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    // true 时禁止 VideoToolbox 静默回退软件解码器。
    bool require_hardware = true;
};

struct DecodedVideoFrame {
    // 解码输出应作为只读纹理采样；若要作为 Metal 写入目标，请从编码器的
    // allocateInputPixelBuffer() 分配独立缓冲，避免覆盖解码器仍可能引用的表面。
    VideoToolboxPixelBuffer pixel_buffer;
    VideoCodecTime pts;
    VideoCodecTime duration;
    VideoColorInfo color;
    // Non-Apple decoders may supply owned CPU P010 instead of an Apple buffer.
    // Read-only shared ownership permits ordered scheduling without pixel copies.
    std::shared_ptr<const P010Frame> p010_frame;
    // Opt-in MPP native output. Contains a retained DMA-BUF, no CPU unpack.
    std::shared_ptr<const DmaBufImage> dma_buf_frame;
};

struct VideoToolboxCapabilities {
    bool hevc_hardware_decode = false;
    bool hevc_main10_hardware_encode = false;
    bool p010_video_range = false;
    std::string detail;
};

// 非 Apple 平台返回 ErrorCode::unsupported。解码能力是系统 HEVC 硬解能力的快速
// 查询；具体 Main10 SPS 是否可解仍由 VideoToolboxHevcDecoder::create fail closed。
Result<VideoToolboxCapabilities> queryVideoToolboxCapabilities();

class VideoToolboxHevcEncoder {
public:
    ~VideoToolboxHevcEncoder();
    VideoToolboxHevcEncoder(VideoToolboxHevcEncoder&&) noexcept;
    VideoToolboxHevcEncoder& operator=(VideoToolboxHevcEncoder&&) noexcept;
    VideoToolboxHevcEncoder(const VideoToolboxHevcEncoder&) = delete;
    VideoToolboxHevcEncoder& operator=(const VideoToolboxHevcEncoder&) = delete;

    // 固定创建 HEVC Main10 session。配置不完整、P010 不受支持或硬件不可用时
    // 返回错误，不会降成 8 位 HEVC。
    static Result<std::unique_ptr<VideoToolboxHevcEncoder>> create(
        const VideoToolboxEncoderConfig& config);

    // 同一实例的 encode/drain/finish 由调用方串行调用；finish 开始前，
    // allocateInputPixelBuffer 可与 encode 并发。实现只访问 prepare 后 retain 的
    // CoreVideo pool，不在分配线程读取 VT session。异步回调队列在内部加锁。
    // 输入 CVPixelBuffer 至少要存活到 encode 返回。

    bool hardwareAccelerated() const noexcept;

    // 从 VTCompressionSession 自己的 CVPixelBufferPool 分配 IOSurface-backed、
    // Metal-compatible P010 缓冲。调用方可把 nativeHandle() 转成 CVPixelBufferRef，
    // 再以 R16Unorm/RG16Unorm 两个 plane 创建 CVMetalTexture 并写入；随后调用原生
    // encode 重载即可保持 Metal -> P010 -> VideoToolbox 的零 CPU 拷贝链路。
    // 缓冲由返回对象独立 retain，编码器销毁后仍可安全释放；finish 后不再允许分配。
    Result<VideoToolboxPixelBuffer> allocateInputPixelBuffer() const;

    // completed 可为空；非空时追加当前已完成的压缩样本。编码回调可异步到达，
    // 因而提交一帧不保证立即产生一个样本，结束时必须调用 finish。
    Status encode(const P010FrameView& frame,
                  std::vector<EncodedVideoSample>* completed);

    // 直接编码包装内的 CVPixelBuffer，不做 CPU 拷贝，适用于
    // IOSurface/CVMetalTextureCache 渲染链。PTS/duration 由调用方显式传入。
    Status encode(const VideoToolboxPixelBuffer& frame,
                  VideoCodecTime pts,
                  VideoCodecTime duration,
                  std::vector<EncodedVideoSample>* completed);

    Status drain(std::vector<EncodedVideoSample>* completed);
    Status finish(std::vector<EncodedVideoSample>* completed);

private:
    struct Impl;
    explicit VideoToolboxHevcEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

class VideoToolboxHevcDecoder {
public:
    ~VideoToolboxHevcDecoder();
    VideoToolboxHevcDecoder(VideoToolboxHevcDecoder&&) noexcept;
    VideoToolboxHevcDecoder& operator=(VideoToolboxHevcDecoder&&) noexcept;
    VideoToolboxHevcDecoder(const VideoToolboxHevcDecoder&) = delete;
    VideoToolboxHevcDecoder& operator=(const VideoToolboxHevcDecoder&) = delete;

    static Result<std::unique_ptr<VideoToolboxHevcDecoder>> create(
        const VideoToolboxDecoderConfig& config);

    // 同一实例的 decode/drain/finish 由调用方串行调用；输出回调队列内部加锁。

    bool hardwareAccelerated() const noexcept;

    // sample.data 必须是与 parameter_sets.nal_length_size 一致的 length-prefixed
    // HEVC access unit；本模块不自动猜测或转换 Annex-B。
    Status decode(const EncodedVideoSample& sample,
                  std::vector<DecodedVideoFrame>* completed);
    Status drain(std::vector<DecodedVideoFrame>* completed);
    Status finish(std::vector<DecodedVideoFrame>* completed);

private:
    struct Impl;
    explicit VideoToolboxHevcDecoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
