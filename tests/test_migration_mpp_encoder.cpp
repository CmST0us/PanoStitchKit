// 迁移等价性对照：新的 MPP `HevcEncoder` vs 被替换的 `MppHevc8Encoder`。
//
// 这是三步迁移法的第二步。被替换的是 `src/mpp_video_encoder.cpp`；新实现住在
// `platforms/providers/rockchip-mpp/src/hevc_encoder_mpp.cpp`。同一块硬件、同一套
// 配置、同一批帧，**逐字节相同**才算迁对——编码器的输出是码流，差一个字节就是
// 另一条流。
//
// 为什么这一条是必要的：新架构在 Linux 上此前**没有输出口**。解码侧早有
// `MppVideoDecoding`，编码侧只有 Apple 那一个工厂，于是板子上的 `PanoramaSession`
// 即使解得了码、拼得出画，`openEncoder()` 也开不出编码器。这是 P5 的必要条件。
//
// 需要板子（MPP）。没有 MPP 时返回 77。

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "panostitchkit/mpp_video_encoder.hpp"

#include "pano/platforms/rockchip/hevc_encoder.hpp"

namespace {

using namespace pano;
namespace rk = pano::platforms::rockchip;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kWidth = 320;
constexpr std::uint32_t kHeight = 192;
constexpr std::uint32_t kFrames = 6;
constexpr std::int32_t kTimescale = 90000;

// 逐帧变化的非周期图案。**常数画面编出来的码流对"帧数据接对了没有"毫无鉴别力**：
// 两个实现即使把行跨度算错也会得到同样的结果。
struct Nv12Frame {
    std::vector<std::uint8_t> luma;
    std::vector<std::uint8_t> chroma;
};

Nv12Frame makeFrame(std::uint32_t index) {
    Nv12Frame frame;
    frame.luma.resize(static_cast<std::size_t>(kWidth) * kHeight);
    frame.chroma.resize(static_cast<std::size_t>(kWidth) * (kHeight / 2U));
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const std::uint32_t value =
                16U + (x * 3U + y * 7U + index * 29U + (x / 17U) * 11U) % 220U;
            frame.luma[static_cast<std::size_t>(y) * kWidth + x] =
                static_cast<std::uint8_t>(value);
        }
    }
    for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
        for (std::uint32_t x = 0; x < kWidth; x += 2U) {
            const std::size_t at = static_cast<std::size_t>(y) * kWidth + x;
            frame.chroma[at] =
                static_cast<std::uint8_t>(64U + (y * 5U + index * 13U) % 128U);
            frame.chroma[at + 1U] =
                static_cast<std::uint8_t>(192U - (x / 4U + index * 7U) % 128U);
        }
    }
    return frame;
}

}  // namespace

int main() {
    std::printf("MPP 编码器的迁移等价性对照\n");

    if (!rk::mppEncoderAvailable()) {
        std::printf("  这台机器上没有 MPP，跳过\n");
        return 77;
    }

    rk::HevcEncoderConfig migratedConfig;
    migratedConfig.width = kWidth;
    migratedConfig.height = kHeight;
    migratedConfig.frameRateNumerator = 30;
    migratedConfig.frameRateDenominator = 1;
    migratedConfig.keyframeInterval = 4;
    migratedConfig.quantizer = 28;
    auto migrated = rk::HevcEncoder::create(migratedConfig);
    if (!migrated) {
        check(false, "新实现初始化失败：" + migrated.error().message());
        return 1;
    }

    panostitchkit::MppHevc8EncoderConfig legacyConfig;
    legacyConfig.width = kWidth;
    legacyConfig.height = kHeight;
    legacyConfig.frame_rate_numerator = 30;
    legacyConfig.frame_rate_denominator = 1;
    legacyConfig.keyframe_interval = 4;
    legacyConfig.quantizer = 28;
    auto legacy = panostitchkit::MppHevc8Encoder::create(legacyConfig);
    if (!legacy) {
        check(false, "遗留实现初始化失败：" + legacy.status().message);
        return 1;
    }

    // 两个实现要求的对齐必须一致——不一致的话下面的逐字节对照比的是两种排布。
    check(migrated.value()->requiredRowStride() == ((kWidth + 63U) & ~63U),
          "行跨度按 64 字节对齐");
    check(migrated.value()->requiredStorageHeight() == ((kHeight + 15U) & ~15U),
          "存储高度按 16 行对齐");

    std::size_t totalBytes = 0;
    std::size_t keyframes = 0;
    for (std::uint32_t index = 0; index < kFrames; ++index) {
        const Nv12Frame frame = makeFrame(index);
        const bool last = index + 1U == kFrames;
        const std::int64_t stamp = static_cast<std::int64_t>(index) * 3000;

        rk::HostNv12Frame host;
        host.width = kWidth;
        host.height = kHeight;
        host.luma = frame.luma.data();
        host.chroma = frame.chroma.data();
        host.lumaRowStride = kWidth;
        host.chromaRowStride = kWidth;
        auto produced = migrated.value()->encodeHost(
            host,
            MediaTime::makeUnchecked(stamp, kTimescale, clocks::presentation),
            MediaTime::makeUnchecked(3000, kTimescale, clocks::presentation),
            last);
        if (!produced) {
            check(false, "新实现第 " + std::to_string(index) + " 帧失败：" +
                             produced.error().message());
            return 1;
        }

        panostitchkit::Nv12VideoFrameView view;
        view.width = kWidth;
        view.height = kHeight;
        view.y_plane = frame.luma.data();
        view.uv_plane = frame.chroma.data();
        view.y_stride_bytes = kWidth;
        view.uv_stride_bytes = kWidth;
        view.pts = panostitchkit::VideoCodecTime{stamp, kTimescale};
        view.duration = panostitchkit::VideoCodecTime{3000, kTimescale};
        auto expected = legacy.value()->encode(view, last);
        if (!expected) {
            check(false, "遗留实现第 " + std::to_string(index) + " 帧失败：" +
                             expected.status().message);
            return 1;
        }

        const std::string tag = "第 " + std::to_string(index) + " 帧";
        check(produced.value().data.size() == expected.value().data.size(),
              tag + "：access unit 长度相同");
        check(produced.value().data == expected.value().data,
              tag + "：access unit 逐字节相同");
        check(produced.value().keyframe == expected.value().keyframe,
              tag + "：同步帧标记相同");
        check(produced.value().presentationTime.value() ==
                  expected.value().pts.value,
              tag + "：呈现时间相同");
        // 同步帧上两侧都要带 hvcC，而且要一样。**只比码流不比 hvcC 是不够的**：
        // 封装器写的是它，写错了解码端连不上，而码流本身看不出问题。
        check(produced.value().configuration.has_value() ==
                  expected.value().decoder_configuration_record.has_value(),
              tag + "：hvcC 的有无一致");
        if (produced.value().configuration &&
            expected.value().decoder_configuration_record) {
            check(*produced.value().configuration ==
                      *expected.value().decoder_configuration_record,
                  tag + "：hvcC 逐字节相同");
        }
        if (produced.value().keyframe) ++keyframes;
        totalBytes += produced.value().data.size();
    }

    std::printf("  %u 帧，%zu 字节，%zu 个同步帧\n", kFrames, totalBytes,
                keyframes);
    // 非空性守卫：编出来的不能是空的，而且 GOP=4 的 6 帧里至少要有两个同步帧。
    check(totalBytes != 0U, "编出了非空的码流");
    check(keyframes >= 2U, "GOP=4 的六帧里至少两个同步帧");
    check(migrated.value()->finished(), "最后一帧之后进入已完成");

    // EOS 之后不能再交帧。**这一条要验**：静默接收会让多出来的那一帧进不了码流
    // 而调用方以为进了。
    {
        const Nv12Frame extra = makeFrame(kFrames);
        rk::HostNv12Frame host;
        host.width = kWidth;
        host.height = kHeight;
        host.luma = extra.luma.data();
        host.chroma = extra.chroma.data();
        host.lumaRowStride = kWidth;
        host.chromaRowStride = kWidth;
        auto refused = migrated.value()->encodeHost(
            host,
            MediaTime::makeUnchecked(999000, kTimescale, clocks::presentation),
            MediaTime::makeUnchecked(3000, kTimescale, clocks::presentation),
            false);
        check(!refused, "EOS 之后再交帧被拒绝");
    }

    if (failures != 0) {
        std::printf("\n%d 处不满足\n", failures);
        return 1;
    }
    std::printf("\n全部一致\n");
    return 0;
}
