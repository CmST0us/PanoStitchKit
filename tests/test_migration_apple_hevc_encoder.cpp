// 迁移等价性对照：新的 Apple VideoToolbox HEVC 编码器与旧的
// `VideoToolboxHevcEncoder` 在同一输入、同一配置下产出**逐字节相同的码流**。
//
// 编码器是确定性的吗？**部分是。** 实测下来：同一进程里两个 VideoToolbox 压缩
// session，喂同样的帧、同样的配置——**第 0 个样本的字节不同**（大小相同），第 1 个
// 之后逐字节相同。这与新旧实现无关：用**旧实现跑两遍**也是这个结果。
//
// 所以这条用例把第 0 个样本的原始字节排除在逐字节比较之外，但**排除是有证据的**：
// 用例自己跑两遍旧实现，断言那两遍的第 0 个样本同样不同、第 1 个之后同样相同。
// 排除的是一条被证明了的 VideoToolbox 性质，不是一个用来掩盖差异的口子——哪天
// 第 0 个样本变得可复现了，那条守卫会失败，提醒把排除去掉。
//
// 第 0 个样本除字节之外的一切仍然比：大小、时间、同步帧标志、参数集、hvcC。
//
// 同步帧上的两样东西（参数集与完整 hvcC）单独比：它们不在码流字节里，而是从
// format description 取的，漏掉一个 optional 字段不报错，只是某一帧的 hvcC 不见了。
//
// 本文件在 P5 旧实现退出时一并删除。

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "panostitchkit/video_toolbox_codec.hpp"

#include "pano/platforms/apple/hevc_encoder.hpp"

namespace {

namespace apple = pano::platforms::apple;

int failures = 0;
int reported = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        if (reported < 20) std::printf("  [FAIL] %s\n", what.c_str());
        ++reported;
        ++failures;
    }
}

constexpr std::uint32_t kWidth = 320;
constexpr std::uint32_t kHeight = 192;
constexpr std::int32_t kTimescale = 30000;
constexpr std::int64_t kFrameDuration = 1001;
constexpr int kFrameCount = 8;

void fillFrame(std::vector<std::uint16_t>& luma, std::vector<std::uint16_t>& chroma,
               int index) {
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const unsigned value =
                64U + ((x * 3U + y * 5U + unsigned(index) * 17U) % 800U);
            luma[std::size_t(y) * kWidth + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6);
        }
    }
    for (std::uint32_t y = 0; y < kHeight / 2U; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const unsigned value =
                512U + ((x * 7U + y * 11U + unsigned(index) * 29U) % 400U) - 200U;
            chroma[std::size_t(y) * kWidth + x] =
                static_cast<std::uint16_t>((value & 0x3FFU) << 6);
        }
    }
}

}  // namespace

int main() {
    std::printf("Apple VideoToolbox HEVC 编码器的迁移对照\n");
    if (!apple::videoToolboxEncoderAvailable()) {
        std::printf("这个构建没有 VideoToolbox，跳过。\n");
        return 77;
    }

    panostitchkit::VideoColorInfo legacyColor;  // 默认 BT.709 三件套
    pano::ColorSpec color;
    color.primaries = pano::ColorSpec::Primaries::bt709;
    color.transfer = pano::ColorSpec::Transfer::bt709;
    color.matrix = pano::ColorSpec::Matrix::bt709;
    color.range = pano::ColorSpec::Range::limited;

    panostitchkit::VideoToolboxEncoderConfig legacyConfig;
    legacyConfig.width = kWidth;
    legacyConfig.height = kHeight;
    legacyConfig.average_bitrate = 4'000'000;
    legacyConfig.keyframe_interval = 4;
    legacyConfig.frame_rate_numerator = kTimescale;
    legacyConfig.frame_rate_denominator = kFrameDuration;
    legacyConfig.color = legacyColor;
    legacyConfig.allow_frame_reordering = false;
    legacyConfig.require_hardware = false;

    apple::HevcEncoderConfig config;
    config.width = kWidth;
    config.height = kHeight;
    config.averageBitrate = 4'000'000;
    config.keyframeInterval = 4;
    config.frameRateNumerator = kTimescale;
    config.frameRateDenominator = kFrameDuration;
    config.color = color;
    config.allowFrameReordering = false;
    config.requireHardware = false;

    bool legacyHardware = false;
    bool newHardware = false;

    std::vector<std::uint16_t> luma(std::size_t(kWidth) * kHeight);
    std::vector<std::uint16_t> chroma(std::size_t(kWidth) * (kHeight / 2U));
    const std::size_t rowStride = std::size_t(kWidth) * sizeof(std::uint16_t);

    // **两个编码器完全串行地跑，不交替提交。** 硬件编码 session 之间会互相影响
    // （码率控制与硬件资源是共享的），交替提交时两边看到的不是同一条件。第一版
    // 就是交替提交的，八个样本的码流全不相同，连同步帧的位置都不一样。
    std::vector<panostitchkit::EncodedVideoSample> legacySamples;
    {
        auto legacyEncoder =
            panostitchkit::VideoToolboxHevcEncoder::create(legacyConfig);
        if (!legacyEncoder) {
            std::printf("这台机器上建不出 HEVC 编码器（%s），跳过。\n",
                        legacyEncoder.status().message.c_str());
            return 77;
        }
        legacyHardware = legacyEncoder.value()->hardwareAccelerated();
        for (int index = 0; index < kFrameCount; ++index) {
            fillFrame(luma, chroma, index);
            panostitchkit::P010FrameView legacyFrame;
            legacyFrame.width = kWidth;
            legacyFrame.height = kHeight;
            legacyFrame.y_plane = luma.data();
            legacyFrame.y_stride_bytes = rowStride;
            legacyFrame.uv_plane = chroma.data();
            legacyFrame.uv_stride_bytes = rowStride;
            legacyFrame.pts = {std::int64_t(index) * kFrameDuration, kTimescale};
            legacyFrame.duration = {kFrameDuration, kTimescale};
            legacyFrame.color = legacyColor;
            if (auto status =
                    legacyEncoder.value()->encode(legacyFrame, &legacySamples);
                !status) {
                std::printf("旧编码器提交失败：%s\n", status.message.c_str());
                return 1;
            }
        }
        if (auto status = legacyEncoder.value()->finish(&legacySamples); !status) {
            std::printf("旧编码器收尾失败：%s\n", status.message.c_str());
            return 1;
        }
    }

    std::vector<pano::containers::hevc::Sample> samples;
    {
        auto encoder = apple::HevcEncoder::create(config);
        if (!encoder) {
            std::printf("新编码器创建失败：%s\n",
                        std::move(encoder).error().message().c_str());
            return 1;
        }
        newHardware = encoder.value()->hardwareAccelerated();
        for (int index = 0; index < kFrameCount; ++index) {
            fillFrame(luma, chroma, index);
            pano::ConstP010Image frame;
            frame.width = kWidth;
            frame.height = kHeight;
            frame.luma = {luma, rowStride};
            frame.chroma = {chroma, rowStride};
            const auto pts = pano::MediaTime::makeUnchecked(
                std::int64_t(index) * kFrameDuration, kTimescale,
                pano::clocks::presentation);
            const auto duration = pano::MediaTime::makeUnchecked(
                kFrameDuration, kTimescale, pano::clocks::presentation);
            if (auto status = encoder.value()->encode(frame, pts, duration, samples);
                !status) {
                std::printf("新编码器提交失败：%s\n",
                            std::move(status).error().message().c_str());
                return 1;
            }
        }
        if (auto status = encoder.value()->finish(samples); !status) {
            std::printf("新编码器收尾失败：%s\n",
                        std::move(status).error().message().c_str());
            return 1;
        }
    }
    check(legacyHardware == newHardware, "两边对是否硬件加速的判断一致");

    // —— 先用旧实现自己证明"第 0 个样本不可复现"这条性质 ——
    std::vector<panostitchkit::EncodedVideoSample> legacyAgain;
    {
        auto again = panostitchkit::VideoToolboxHevcEncoder::create(legacyConfig);
        if (!again) {
            std::printf("第二次建旧编码器失败：%s\n", again.status().message.c_str());
            return 1;
        }
        for (int index = 0; index < kFrameCount; ++index) {
            fillFrame(luma, chroma, index);
            panostitchkit::P010FrameView frame;
            frame.width = kWidth;
            frame.height = kHeight;
            frame.y_plane = luma.data();
            frame.y_stride_bytes = rowStride;
            frame.uv_plane = chroma.data();
            frame.uv_stride_bytes = rowStride;
            frame.pts = {std::int64_t(index) * kFrameDuration, kTimescale};
            frame.duration = {kFrameDuration, kTimescale};
            frame.color = legacyColor;
            if (auto status = again.value()->encode(frame, &legacyAgain); !status) {
                std::printf("第二次旧编码提交失败：%s\n", status.message.c_str());
                return 1;
            }
        }
        if (auto status = again.value()->finish(&legacyAgain); !status) {
            std::printf("第二次旧编码收尾失败：%s\n", status.message.c_str());
            return 1;
        }
    }
    check(legacyAgain.size() == legacySamples.size(), "旧实现两遍的样本数一致");
    if (legacyAgain.size() == legacySamples.size() && !legacySamples.empty()) {
        check(legacySamples[0].data != legacyAgain[0].data,
              "旧实现自己跑两遍，第 0 个样本的字节也不同——这条排除是它的性质");
        check(legacySamples[0].data.size() == legacyAgain[0].data.size(),
              "但第 0 个样本的大小相同");
        bool tailIdentical = true;
        for (std::size_t index = 1; index < legacySamples.size(); ++index) {
            if (legacySamples[index].data != legacyAgain[index].data) {
                tailIdentical = false;
            }
        }
        check(tailIdentical, "旧实现两遍的第 1 个之后逐字节相同");
    }

    check(legacySamples.size() == samples.size(), "编出的样本数一致");
    check(samples.size() == std::size_t(kFrameCount), "每帧恰好产出一个样本");

    const std::size_t count = std::min(legacySamples.size(), samples.size());
    std::size_t comparedBytes = 0;
    std::size_t keyframes = 0;
    std::size_t nonKeyframes = 0;
    std::size_t withParameterSets = 0;
    bool sizesVary = false;
    for (std::size_t index = 0; index < count; ++index) {
        const auto& want = legacySamples[index];
        const auto& got = samples[index];
        const std::string tag = "第 " + std::to_string(index) + " 个样本";

        if (index == 0U) {
            // 字节不比（见抬头）；大小仍然比——大小对不上就不是同一条 session
            // 初始化行为，而是真的差异。
            check(want.data.size() == got.data.size(), tag + "：码流大小相同");
        } else {
            check(want.data == got.data, tag + "：码流逐字节相同");
            comparedBytes += got.data.size();
        }
        if (index > 0 && samples[index].data.size() != samples[0].data.size()) {
            sizesVary = true;
        }
        check(want.pts.value == got.presentationTime.value() &&
                  want.pts.timescale == got.presentationTime.timescale(),
              tag + "：PTS 一致");
        check(want.dts.value == got.decodeTime.value() &&
                  want.dts.timescale == got.decodeTime.timescale(),
              tag + "：DTS 一致");
        check(want.duration.value == got.duration.value(), tag + "：时长一致");
        check(want.keyframe == got.keyframe, tag + "：同步帧标志一致");
        if (got.keyframe) {
            ++keyframes;
        } else {
            ++nonKeyframes;
        }

        check(want.parameter_sets.has_value() == got.parameterSets.has_value(),
              tag + "：参数集的有无一致");
        if (want.parameter_sets.has_value() && got.parameterSets.has_value()) {
            ++withParameterSets;
            check(want.parameter_sets->vps == got.parameterSets->vps &&
                      want.parameter_sets->sps == got.parameterSets->sps &&
                      want.parameter_sets->pps == got.parameterSets->pps &&
                      want.parameter_sets->nal_length_size ==
                          got.parameterSets->nalLengthSize,
                  tag + "：VPS/SPS/PPS 逐字节相同");
        }
        check(want.decoder_configuration_record.has_value() ==
                  got.decoderConfigurationRecord.has_value(),
              tag + "：hvcC 的有无一致");
        if (want.decoder_configuration_record.has_value() &&
            got.decoderConfigurationRecord.has_value()) {
            check(*want.decoder_configuration_record ==
                      *got.decoderConfigurationRecord,
                  tag + "：hvcC 逐字节相同");
        }
    }

    // 非空洞性：码流必须不是空的，同步帧与非同步帧都要出现，各帧大小要有变化。
    check(comparedBytes > 10000U, "逐字节比较覆盖了足够多的码流");
    check(keyframes > 0U && nonKeyframes > 0U, "同步帧与非同步帧都出现了");
    check(withParameterSets > 0U, "至少有一个样本带着参数集");
    check(sizesVary, "各帧的码流大小有变化");

    if (failures == 0) {
        std::printf("    %zu 个样本；第 1 个之后共 %zu 字节码流逐字节相同"
                    "（%zu 个同步帧）\n    第 0 个样本按 VideoToolbox 的性质只比"
                    "大小与元数据\n\n全部一致\n",
                    count, comparedBytes, keyframes);
        return 0;
    }
    std::printf("\n%d 处不一致\n", failures);
    return 1;
}
