#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "panostitchkit/osv_demuxer.hpp"
#include "panostitchkit/status.hpp"
#include "panostitchkit/video_toolbox_codec.hpp"

namespace panostitchkit {

enum class HevcMp4StreamFormat {
    main10_420,
    main_420_8bit,
};

struct HevcMp4Rational {
    std::int32_t numerator = 0;
    std::int32_t denominator = 0;

    bool valid() const noexcept {
        return numerator > 0 && denominator > 0;
    }
};

struct HevcMp4MuxerConfig {
    // 只写本地普通 MP4 文件；不接受 URL 或 fragmented MP4。
    // 数据始终先写入目标目录内的唯一临时文件，finish 成功后才原子提交；失败
    // 清理只删除该临时文件，不会删除或截断 output_path 当前指向的对象。
    std::string output_path;
    // false：原子提交时若目标已存在则失败，包含 create 后才出现的竞态目标。
    // true：finish 成功后以 rename 原子替换目标目录项；不会跟随目标符号链接。
    bool overwrite_existing = false;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    HevcMp4Rational time_base{1, 30000};
    HevcMp4Rational frame_rate{30000, 1001};
    // Legacy Main10 input-layout constraint; unused for explicit Main/8-bit.
    VideoToolboxPixelFormat pixel_format =
        VideoToolboxPixelFormat::p010_video_range;
    VideoColorInfo color;
    // No automatic bit-depth conversion. hvcC must match this selection.
    HevcMp4StreamFormat stream_format = HevcMp4StreamFormat::main10_420;
};

// 构建时检测到 libavformat/libavcodec/libavutil 才返回 true。该后端只调用
// libavformat 的 mux API 和 AVPacket/codec parameters 基础 ABI；绝不查找、
// 打开或调用 FFmpeg encoder/decoder。
bool ffmpegHevcMp4MuxAvailable() noexcept;

class HevcMp4Muxer {
public:
    ~HevcMp4Muxer();
    HevcMp4Muxer(HevcMp4Muxer&&) noexcept;
    HevcMp4Muxer& operator=(HevcMp4Muxer&&) noexcept;
    HevcMp4Muxer(const HevcMp4Muxer&) = delete;
    HevcMp4Muxer& operator=(const HevcMp4Muxer&) = delete;

    // 创建时只验证配置与目标存在性，不会提前创建文件。HEVC 默认 Main10；
    // 显式 main_420_8bit 接受 Main/8-bit。两者均为 hvc1、
    // limited-range、BT.709 和 progressive，不转换位深。最终“不覆盖”
    // 仍在 finish 原子提交时再次强制。
    static Result<std::unique_ptr<HevcMp4Muxer>> create(
        const HevcMp4MuxerConfig& config);

    // 可选直接复用至多 8 路 AAC-LC mono/stereo 音轨（2-byte AudioSpecificConfig，
    // 1024-sample frames）。原 create(config) 仍为仅视频。原 stream_index 唯一；
    // 不解码、转码或修改 payload。只支持 SKIP_SAMPLES packet side data。
    static Result<std::unique_ptr<HevcMp4Muxer>> create(
        const HevcMp4MuxerConfig& config,
        const std::vector<OsvOpaqueStreamInfo>& audio_streams);

    // 首个样本必须是同步帧，并携带完整 decoder_configuration_record（hvcC atom
    // payload，不含 atom header）。本方法严格校验 hvcC、4-byte length-prefixed
    // access unit、PTS/DTS/duration 精确换算和 DTS 单调性；不会做 Annex-B 转换、
    // 编码、解码或时间戳取整。后续样本若再次携带 hvcC，必须与首帧完全一致。
    Status writeSample(const EncodedVideoSample& sample);

    // 同一实例的所有方法由调用方串行调用。音频可先于首个视频样本到达：
    // 前缀缓存上限 4096 packets / 8 MiB，超限报错并中止输出。首个视频样本
    // 建立 hvcC 后写出缓存。PTS/DTS 必须相同、逐轨严格递增，duration > 0，
    // 可精确换算为 1/sample_rate；保留负时间戳以支持 AAC priming。
    Status writeAudioPacket(const OsvOpaquePacket& packet);

    // 写 trailer、关闭临时文件并原子提交 output_path。成功后可重复调用；未
    // finish、写入失败或析构中止时只删除 SDK 自己创建的临时文件。
    // 已声明的音轨必须至少有一个 packet；不复用其他 OSV stream。
    Status finish();

    std::size_t sampleCount() const noexcept;
    std::size_t audioSampleCount() const noexcept;
    bool finished() const noexcept;

private:
    struct Impl;
    explicit HevcMp4Muxer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace panostitchkit
