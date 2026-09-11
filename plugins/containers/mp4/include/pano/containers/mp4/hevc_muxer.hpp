#pragma once

// 把 HEVC 样本与可选的 AAC 音轨封装成普通 MP4。
//
// 只写**本地普通 MP4 文件**：不接受 URL，也不写 fragmented MP4。数据始终先写进
// 目标目录内的唯一临时文件，`finish()` 成功后才原子提交；失败清理只删除那个临时
// 文件，绝不删除或截断 `outputPath` 当前指向的对象。
//
// ## 这一层不做什么
//
// 不编码、不解码、不转码、不做 Annex-B 转换、不做位深转换、不给时间戳取整。
// 音频是**原样复用**——payload 一个字节都不碰。之所以写死这些：容器层一旦开始
// "顺手转换"，输出就不再是输入的封装，而排查时很难分清是编码器还是封装器改的。
//
// ## 严格性
//
// 首个样本必须是同步帧并携带完整 hvcC。后续样本若再带 hvcC，必须与首帧完全一致
// ——中途换参数集意味着上游换了编码器状态，静默接受会产出一个播放器解不开的文件。
// PTS/DTS/duration 必须能**精确**换算到轨道时基，DTS 必须单调。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pano/containers/hevc/configuration.hpp"
#include "pano/containers/osv/demuxer.hpp"
#include "pano/contracts/image.hpp"
#include "pano/core/result.hpp"
#include "pano/core/time.hpp"

namespace pano::containers::mp4 {

enum class StreamFormat : std::uint8_t {
    main10_420,
    main_420_8bit,
};

struct Rational {
    std::int32_t numerator = 0;
    std::int32_t denominator = 0;

    bool valid() const noexcept { return numerator > 0 && denominator > 0; }
};

struct MuxerConfig {
    std::string outputPath;
    // false：原子提交时若目标已存在则失败，**包括** create 之后才出现的竞态目标。
    // true：以 rename 原子替换目标目录项；不跟随目标符号链接。
    bool overwriteExisting = false;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Rational timeBase{1, 30000};
    Rational frameRate{30000, 1001};
    // 取值范围。旧实现把它写成 VideoToolbox 的像素格式，但封装器并不关心
    // 具体像素布局——它只把 range 写进容器。
    osv::PixelRange pixelRange = osv::PixelRange::videoRange;
    ColorSpec color;
    // 不做自动位深转换：hvcC 必须与这个选择相符。
    StreamFormat streamFormat = StreamFormat::main10_420;
};

// 一个待封装的 HEVC 样本。
struct VideoSample {
    // HVCC / MP4 风格的 length-prefixed access unit，不是 Annex-B。
    std::vector<std::uint8_t> data;
    MediaTime presentationTime;
    MediaTime decodeTime;
    MediaTime duration;
    bool keyframe = false;
    std::optional<hevc::ParameterSets> parameterSets;
    // hvcC atom 的 payload，不含 atom header。optional 而不是空 vector：
    // "没有"与"有一个空的"是不同的事。
    std::optional<std::vector<std::uint8_t>> decoderConfigurationRecord;
};

// 构建时检测到 libavformat/libavcodec/libavutil 才返回 true。
//
// 只调用 libavformat 的 mux API 与 AVPacket / codec parameters 的基础 ABI；
// **绝不**查找、打开或调用任何 encoder/decoder。
bool available() noexcept;

class HevcMuxer {
public:
    ~HevcMuxer();
    HevcMuxer(HevcMuxer&&) noexcept;
    HevcMuxer& operator=(HevcMuxer&&) noexcept;
    HevcMuxer(const HevcMuxer&) = delete;
    HevcMuxer& operator=(const HevcMuxer&) = delete;

    // 创建时只验证配置与目标存在性，**不提前创建文件**。"不覆盖"在 finish()
    // 原子提交时会再强制一次。
    static Result<std::unique_ptr<HevcMuxer>> create(const MuxerConfig& config);

    // 可选直接复用至多 8 路 AAC-LC mono/stereo 音轨（2 字节 AudioSpecificConfig、
    // 1024 sample 帧）。原 streamIndex 必须唯一。
    static Result<std::unique_ptr<HevcMuxer>> create(
        const MuxerConfig& config,
        const std::vector<osv::OpaqueStreamInfo>& audioStreams);

    Status writeSample(const VideoSample& sample);

    // 同一实例的所有方法由调用方串行调用。音频可以先于首个视频样本到达：前缀
    // 缓存上限 4096 packet / 8 MiB，超限报错并中止输出——无界缓存会在上游出错时
    // 把内存吃光，而那比早失败更难查。
    Status writeAudioPacket(const osv::OpaquePacket& packet);

    // 写 trailer、关闭临时文件并原子提交。成功后可重复调用。
    Status finish();

    std::size_t sampleCount() const noexcept;
    std::size_t audioSampleCount() const noexcept;
    bool finished() const noexcept;

private:
    struct Impl;
    explicit HevcMuxer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace pano::containers::mp4
